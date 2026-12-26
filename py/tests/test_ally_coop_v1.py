"""Unit tests for AllyCoopV1Module (model.ally_coop_v1) and in-place checkpoint upgrades."""
from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from spire.ally_coop_v1 import (
    CANONICAL_PLAYABLE_CHARS,
    ALLY_COOP_V1_INIT_SEED,
    AllyCoopV1Module,
)
from spire.learner import Learner, _param_groups
from spire.model import OUTPUT_KEYS, ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import (
    CardSelectSub,
    CreatureKind,
    G,
    ItemZone,
    Kind,
    MsgType,
    OptionKind,
    Table,
    TreasurePhase,
    Verb,
    Zone,
)
from spire.synth import FrameBuilder
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.train import load_config
from spire.vocab import Catalog, Vocab

PY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PY_ROOT.parent
PROJECT_ROOT = REPO_ROOT.parent

TINY_BASE = ModelConfig(
    d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16,
    value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
    seat_symmetry=True, plan_slots=2,
    silent_shiv_v1=True, synergy_draft_v1=True,
)


def _load_live_vc() -> tuple[Vocab, Catalog]:
    vdir = REPO_ROOT / "host" / "vocab"
    if not ((vdir / "vocab.json").is_file() and (vdir / "catalog.json").is_file()):
        pytest.skip("live vocab/catalog not present")
    vocab = Vocab.load(vdir / "vocab.json")
    catalog = Catalog.load(vdir / "catalog.json", vocab)
    return vocab, catalog


def _mk_tok(vocab: Vocab) -> Tokenizer:
    return Tokenizer(vocab, TokenizerConfig(cycle_ban=True), native=False)


def _cid(vocab: Vocab, name: str) -> int:
    return int(vocab.id("card", name))


def _rid(vocab: Vocab, name: str) -> int:
    return int(vocab.id("relic", name))


def _pid(vocab: Vocab, name: str) -> int:
    entries = vocab["potion"].entries
    for i, nm in enumerate(entries):
        if i > 0 and not nm.startswith("<"):
            if nm == name:
                return i
    for i, nm in enumerate(entries):
        if i > 0 and not nm.startswith("<"):
            return i
    return 1


def _opt_key(vocab: Vocab, cat: str, name: str) -> int:
    if cat in vocab.categories and name in vocab[cat].index:
        return int(vocab[cat].index[name])
    return 1


def _mk_1p_combat(vocab: Vocab) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = 1
    fb.glob[G.KIND] = int(Kind.COMBAT)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 5
    fb.glob[G.IN_COMBAT] = 1
    fb.glob[G.COMBAT_ROUND] = 2
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70,
           energy=3, alive=1, deck_count=12, private_visible=1)
    fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, hp=60, max_hp=70, alive=1, block=5)
    fb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, hp=40, max_hp=40, alive=1, block=0)
    c0 = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1,
                card_id=_cid(vocab, "BLADE_DANCE"), energy_cost=1)
    c1 = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=1, count=1,
                card_id=_cid(vocab, "DEFEND_SILENT"), energy_cost=1)
    fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=0, relic_id=_rid(vocab, "KUNAI"))
    fb.add(Table.POTIONS, seat=0, zone=int(ItemZone.OWNED), slot=0, potion_id=_pid(vocab, "BLOCK_POTION"))
    fb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0)
    fb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c1)
    fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _mk_2p_combat(
    vocab: Vocab,
    *,
    ally_char: str = "DEFECT",
    ally_deck: tuple[str, ...] = ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD"),
    ally_relics: tuple[str, ...] = ("KUNAI",),
    ally_potions: tuple[str, ...] = ("BLOCK_POTION",),
    with_map_node: bool = False,
) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 2
    fb.step_id = 1
    fb.glob[G.KIND] = int(Kind.COMBAT)
    fb.glob[G.N_SEATS] = 2
    fb.glob[G.VIEW_MODE] = 1
    fb.glob[G.VIEW_SEAT] = 0
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 12
    fb.glob[G.IN_COMBAT] = 1
    fb.glob[G.COMBAT_ROUND] = 3
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=55, max_hp=70,
           energy=3, alive=1, block=4, gold=120, deck_count=14, private_visible=1)
    fb.add(Table.SEATS, seat=1, character_id=vocab.id("character", ally_char), hp=48, max_hp=75,
           energy=-1, alive=1, block=12, gold=180, deck_count=max(1, len(ally_deck)), private_visible=0)
    fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, hp=55, max_hp=70, alive=1, block=4)
    fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=1, hp=48, max_hp=75, alive=1, block=12)
    fb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, hp=60, max_hp=60, alive=1, block=0)
    c0 = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1,
                card_id=_cid(vocab, "BLADE_DANCE"), energy_cost=1)
    c1 = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=1, count=1,
                card_id=_cid(vocab, "ACCURACY"), energy_cost=1)
    for i, nm in enumerate(ally_deck):
        fb.add(Table.CARDS, zone=int(Zone.DECK), seat=1, pos=-1, count=1, card_id=_cid(vocab, nm), energy_cost=1)
    fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=0, relic_id=_rid(vocab, "RING_OF_THE_SNAKE"))
    for i, nm in enumerate(ally_relics):
        fb.add(Table.RELICS, seat=1, zone=int(ItemZone.OWNED), pos=i, relic_id=_rid(vocab, nm))
    for i, nm in enumerate(ally_potions):
        fb.add(Table.POTIONS, seat=1, zone=int(ItemZone.OWNED), slot=i, potion_id=_pid(vocab, nm))
    if with_map_node:
        fb.add(Table.MAP_NODES, row=0, col=0, point_type=1, state=1, resolved_room=0, flags=0)
    fb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0)
    fb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c1)
    fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _mk_2p_card_reward(
    vocab: Vocab,
    *,
    ally_char: str = "DEFECT",
    offer_cards: tuple[str, ...] = ("ACCURACY", "BLADE_DANCE"),
    ally_deck: tuple[str, ...] = ("STRIKE_IRONCLAD",),
    ally_relics: tuple[str, ...] = ("KUNAI",),
    ally_potions: tuple[str, ...] = ("BLOCK_POTION",),
    n_seats: int = 2,
) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 3
    fb.step_id = 2
    fb.glob[G.KIND] = int(Kind.CARD_REWARD)
    fb.glob[G.N_SEATS] = n_seats
    fb.glob[G.VIEW_MODE] = 1
    fb.glob[G.VIEW_SEAT] = 0
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 8
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=62, max_hp=70,
           alive=1, gold=110, deck_count=12, private_visible=1)
    if n_seats == 2:
        fb.add(Table.SEATS, seat=1, character_id=vocab.id("character", ally_char), hp=66, max_hp=80,
               alive=1, gold=140, deck_count=max(1, len(ally_deck)), private_visible=0)
        for nm in ally_deck:
            fb.add(Table.CARDS, zone=int(Zone.DECK), seat=1, pos=-1, count=1, card_id=_cid(vocab, nm), energy_cost=1)
        for i, nm in enumerate(ally_relics):
            fb.add(Table.RELICS, seat=1, zone=int(ItemZone.OWNED), pos=i, relic_id=_rid(vocab, nm))
        for i, nm in enumerate(ally_potions):
            fb.add(Table.POTIONS, seat=1, zone=int(ItemZone.OWNED), slot=i, potion_id=_pid(vocab, nm))
    for i, nm in enumerate(offer_cards):
        cr = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=i, count=1,
                    card_id=_cid(vocab, nm), energy_cost=1)
        fb.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=cr)
    opt_skip = fb.add(Table.OPTIONS, kind=int(OptionKind.CARD_REWARD_ALT), seat=0, pos=0, key_id=1)
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=opt_skip)
    return parse_frame(fb.build(hashes=False))


def _mk_2p_shop(
    vocab: Vocab,
    *,
    ally_char: str = "DEFECT",
    shop_card: str = "ACCURACY",
    shop_relic: str = "SHURIKEN",
) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 4
    fb.step_id = 3
    fb.glob[G.KIND] = int(Kind.SHOP)
    fb.glob[G.N_SEATS] = 2
    fb.glob[G.VIEW_MODE] = 1
    fb.glob[G.VIEW_SEAT] = 0
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 10
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70,
           alive=1, gold=300, deck_count=12, private_visible=1)
    fb.add(Table.SEATS, seat=1, character_id=vocab.id("character", ally_char), hp=65, max_hp=80,
           alive=1, gold=200, deck_count=12, private_visible=0)
    fb.add(Table.CARDS, zone=int(Zone.DECK), seat=1, pos=-1, count=1, card_id=_cid(vocab, "STRIKE_IRONCLAD"), energy_cost=1)
    fb.add(Table.RELICS, seat=1, zone=int(ItemZone.OWNED), pos=0, relic_id=_rid(vocab, "KUNAI"))
    cr = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=0, count=1,
                card_id=_cid(vocab, shop_card), energy_cost=1)
    rr = fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OFFER), pos=0, relic_id=_rid(vocab, shop_relic))
    o_card = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=0,
                    key_id=_opt_key(vocab, "shop_section", "CHARACTER_CARD"),
                    price=75, flags=3, ref_table=int(Table.CARDS), ref_row=cr)
    o_rel = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=1,
                   key_id=_opt_key(vocab, "shop_section", "RELIC"),
                   price=180, flags=3, ref_table=int(Table.RELICS), ref_row=rr)
    o_rem = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=2,
                   key_id=_opt_key(vocab, "shop_section", "CARD_REMOVAL"),
                   price=75, flags=3, ref_table=-1, ref_row=-1)
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_card)
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_rel)
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_rem)
    fb.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _mk_2p_card_select(
    vocab: Vocab,
    *,
    sub: CardSelectSub,
    ally_char: str = "DEFECT",
    card_name: str = "ACCURACY",
) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 5
    fb.step_id = 4
    fb.glob[G.KIND] = int(Kind.CARD_SELECT)
    fb.glob[G.KIND_SUB] = int(sub)
    fb.glob[G.N_SEATS] = 2
    fb.glob[G.VIEW_MODE] = 1
    fb.glob[G.VIEW_SEAT] = 0
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 9
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70,
           alive=1, gold=100, deck_count=12, private_visible=1)
    fb.add(Table.SEATS, seat=1, character_id=vocab.id("character", ally_char), hp=65, max_hp=80,
           alive=1, gold=100, deck_count=12, private_visible=0)
    c0 = fb.add(Table.CARDS, zone=int(Zone.CHOICE), seat=0, pos=0, count=1,
                card_id=_cid(vocab, card_name), energy_cost=1)
    c1 = fb.add(Table.CARDS, zone=int(Zone.CHOICE), seat=0, pos=1, count=1,
                card_id=_cid(vocab, "BLADE_DANCE"), energy_cost=1)
    fb.add(Table.ACTIONS, verb=int(Verb.SELECT_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0)
    fb.add(Table.ACTIONS, verb=int(Verb.SELECT_CARD), seat=0, src_table=int(Table.CARDS), src_row=c1)
    return parse_frame(fb.build(hashes=False))


def _mk_2p_treasure(vocab: Vocab, *, ally_char: str = "DEFECT", relic_name: str = "SHURIKEN") -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 6
    fb.step_id = 5
    fb.glob[G.KIND] = int(Kind.TREASURE)
    fb.glob[G.KIND_SUB] = int(TreasurePhase.RELIC)
    fb.glob[G.TREASURE_PHASE] = int(TreasurePhase.RELIC)
    fb.glob[G.N_SEATS] = 2
    fb.glob[G.VIEW_MODE] = 1
    fb.glob[G.VIEW_SEAT] = 0
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 9
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70,
           alive=1, gold=100, deck_count=12, private_visible=1)
    fb.add(Table.SEATS, seat=1, character_id=vocab.id("character", ally_char), hp=65, max_hp=80,
           alive=1, gold=100, deck_count=12, private_visible=0)
    r0 = fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OFFER), pos=0, relic_id=_rid(vocab, relic_name))
    r1 = fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OFFER), pos=1, relic_id=_rid(vocab, "KUNAI"))
    o0 = fb.add(Table.OPTIONS, kind=int(OptionKind.TREASURE_RELIC), seat=0, pos=0,
                key_id=0, ref_table=int(Table.RELICS), ref_row=r0)
    o1 = fb.add(Table.OPTIONS, kind=int(OptionKind.TREASURE_RELIC), seat=0, pos=1,
                key_id=0, ref_table=int(Table.RELICS), ref_row=r1)
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o0)
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o1)
    return parse_frame(fb.build(hashes=False))


def _make_paired_nets(tok: Tokenizer, catalog: Catalog) -> tuple[SpireNet, SpireNet]:
    torch.manual_seed(1234)
    net_off = SpireNet(tok.layout, TINY_BASE, catalog).eval()
    cfg_on = dataclasses.replace(TINY_BASE, ally_coop_v1=True)
    net_on = SpireNet(tok.layout, cfg_on, catalog).eval()
    sd = net_off.state_dict()
    missing, unexpected = net_on.load_state_dict(sd, strict=False)
    assert not unexpected
    assert missing and all(k.startswith("ally_coop_v1.") for k in missing)
    return net_off, net_on


def _perturb_ally_module(ac: AllyCoopV1Module, seed: int = 77) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in ac.named_parameters():
            w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.08, generator=g)
            if name.endswith("emb.weight"):
                w[0].zero_()
            p.copy_(w.to(p.dtype))


def test_step0_exact_parity_all_scenarios() -> None:
    vocab, catalog = _load_live_vc()
    tok = _mk_tok(vocab)
    net_off, net_on = _make_paired_nets(tok, catalog)
    frames = [
        _mk_1p_combat(vocab),
        _mk_2p_combat(vocab),
        _mk_2p_card_reward(vocab),
        _mk_2p_shop(vocab),
        _mk_2p_card_select(vocab, sub=CardSelectSub.CHOOSE_A_CARD),
        _mk_2p_card_select(vocab, sub=CardSelectSub.DECK_REMOVAL),
        _mk_2p_treasure(vocab),
    ]
    batch = tok.collate([tok.encode(f) for f in frames])
    with torch.no_grad():
        out_off = net_off(batch)
        out_on = net_on(batch)
    for k in OUTPUT_KEYS:
        a, b = out_off[k], out_on[k]
        finite_m = torch.isfinite(a) | torch.isfinite(b)
        diff = (a[finite_m] - b[finite_m]).abs().max().item()
        assert diff == 0.0, f"Step-0 mismatch on {k}: {diff}"


def test_strict_1p_solo_invariance_after_perturbation() -> None:
    vocab, catalog = _load_live_vc()
    tok = _mk_tok(vocab)
    net_off, net_on = _make_paired_nets(tok, catalog)
    assert net_on.ally_coop_v1 is not None
    _perturb_ally_module(net_on.ally_coop_v1, seed=101)
    solo_frames = [_mk_1p_combat(vocab), _mk_2p_card_reward(vocab, n_seats=1)]
    batch = tok.collate([tok.encode(f) for f in solo_frames])
    with torch.no_grad():
        out_off = net_off(batch)
        out_on = net_on(batch)
    for k in OUTPUT_KEYS:
        a, b = out_off[k], out_on[k]
        finite_m = torch.isfinite(a) | torch.isfinite(b)
        assert (a[finite_m] - b[finite_m]).abs().max().item() == 0.0, f"1P leaked on {k}"


def test_teammate_class_sensitivity_and_removal_guard() -> None:
    vocab, catalog = _load_live_vc()
    tok = _mk_tok(vocab)
    net_off, net_on = _make_paired_nets(tok, catalog)
    ac = net_on.ally_coop_v1
    assert ac is not None

    acc_id = _cid(vocab, "ACCURACY")
    shur_id = _rid(vocab, "SHURIKEN")
    with torch.no_grad():
        for slot in range(6):
            ac.card_ally_class_logit[acc_id, slot] = 0.25 * (slot + 1) - 0.5
            ac.relic_ally_class_logit[shur_id, slot] = -0.2 * (slot + 1) + 0.4

    # Check all 6 playable classes shift CARD_REWARD and SHOP card/relic logits exactly while leaving CARD_REMOVAL untouched
    seen_card_deltas: list[float] = []
    seen_shop_card_deltas: list[float] = []
    seen_shop_rel_deltas: list[float] = []
    seen_choose_deltas: list[float] = []
    for slot, ch in enumerate(CANONICAL_PLAYABLE_CHARS):
        b_cr = tok.collate([tok.encode(_mk_2p_card_reward(vocab, ally_char=ch))])
        b_sh = tok.collate([tok.encode(_mk_2p_shop(vocab, ally_char=ch))])
        b_ch = tok.collate([tok.encode(_mk_2p_card_select(vocab, sub=CardSelectSub.CHOOSE_A_CARD, ally_char=ch))])
        b_rm = tok.collate([tok.encode(_mk_2p_card_select(vocab, sub=CardSelectSub.DECK_REMOVAL, ally_char=ch))])
        with torch.no_grad():
            cr_d = (net_on(b_cr)["logits"][0, 1] - net_off(b_cr)["logits"][0, 1]).item()
            cr_skip = (net_on(b_cr)["logits"][0, 0] - net_off(b_cr)["logits"][0, 0]).item()
            cr_other = (net_on(b_cr)["logits"][0, 2] - net_off(b_cr)["logits"][0, 2]).item()
            sh_diff = net_on(b_sh)["logits"][0] - net_off(b_sh)["logits"][0]
            ch_d = (net_on(b_ch)["logits"][0, 0] - net_off(b_ch)["logits"][0, 0]).item()
            rm_diff = net_on(b_rm)["logits"][0] - net_off(b_rm)["logits"][0]
        exp_card = float(2.0 * torch.tanh(torch.tensor(0.25 * (slot + 1) - 0.5)).item())
        exp_rel = float(2.0 * torch.tanh(torch.tensor(-0.2 * (slot + 1) + 0.4)).item())
        assert cr_d == pytest.approx(exp_card, abs=1e-5)
        assert cr_skip == pytest.approx(0.0, abs=1e-6)
        assert cr_other == pytest.approx(0.0, abs=1e-6)
        assert sh_diff[0].item() == pytest.approx(exp_card, abs=1e-5)
        assert sh_diff[1].item() == pytest.approx(exp_rel, abs=1e-5)
        assert sh_diff[2].item() == pytest.approx(0.0, abs=1e-6)  # CARD_REMOVAL untouched!
        assert sh_diff[3].item() == pytest.approx(0.0, abs=1e-6)  # LEAVE_SHOP untouched!
        assert ch_d == pytest.approx(exp_card, abs=1e-5)
        assert torch.allclose(rm_diff[:2], torch.zeros(2), atol=1e-6)  # DECK_REMOVAL untouched!
        seen_card_deltas.append(round(cr_d, 4))
        seen_shop_card_deltas.append(round(sh_diff[0].item(), 4))
        seen_shop_rel_deltas.append(round(sh_diff[1].item(), 4))
        seen_choose_deltas.append(round(ch_d, 4))

    assert len(set(seen_card_deltas)) == 6
    assert seen_card_deltas == seen_shop_card_deltas == seen_choose_deltas
    assert len(set(seen_shop_rel_deltas)) == 6


def test_teammate_deck_relic_potion_sensitivity_combat_and_ooc() -> None:
    vocab, catalog = _load_live_vc()
    tok = _mk_tok(vocab)
    _, net_on = _make_paired_nets(tok, catalog)
    ac = net_on.ally_coop_v1
    assert ac is not None
    _perturb_ally_module(ac, seed=202)

    p_names = [nm for i, nm in enumerate(vocab["potion"].entries) if i > 0 and not nm.startswith("<")]
    assert len(p_names) >= 2

    # Combat sensitivity to ally deck, relic, and potion
    c_base = tok.collate([tok.encode(_mk_2p_combat(
        vocab, ally_deck=("STRIKE_IRONCLAD",), ally_relics=("KUNAI",), ally_potions=(p_names[0],)))])
    c_deck = tok.collate([tok.encode(_mk_2p_combat(
        vocab, ally_deck=("ACCURACY", "BLADE_DANCE", "DEFEND_SILENT"), ally_relics=("KUNAI",), ally_potions=(p_names[0],)))])
    c_rel = tok.collate([tok.encode(_mk_2p_combat(
        vocab, ally_deck=("STRIKE_IRONCLAD",), ally_relics=("SHURIKEN", "ORNAMENTAL_FAN"), ally_potions=(p_names[0],)))])
    c_pot = tok.collate([tok.encode(_mk_2p_combat(
        vocab, ally_deck=("STRIKE_IRONCLAD",), ally_relics=("KUNAI",), ally_potions=(p_names[1],)))])

    with torch.no_grad():
        ob = net_on(c_base)
        od = net_on(c_deck)
        or_ = net_on(c_rel)
        op = net_on(c_pot)
        for other, label in ((od, "deck"), (or_, "relic"), (op, "potion")):
            v_diff = (other["value"] - ob["value"]).abs().max().item()
            p_diff = (other["pwin_logit"] - ob["pwin_logit"]).abs().max().item()
            l_diff = (other["logits"][0, :3] - ob["logits"][0, :3]).abs().max().item()
            assert v_diff > 1e-6 and p_diff > 1e-6 and l_diff > 1e-6, f"combat ignored ally {label}: {v_diff}, {p_diff}, {l_diff}"

    # Out-of-combat drafting sensitivity to ally deck & relic
    o_base = tok.collate([tok.encode(_mk_2p_card_reward(
        vocab, ally_deck=("STRIKE_IRONCLAD",), ally_relics=("KUNAI",), ally_potions=(p_names[0],)))])
    o_diff = tok.collate([tok.encode(_mk_2p_card_reward(
        vocab, ally_deck=("ACCURACY", "BLADE_DANCE", "NOXIOUS_FUMES"), ally_relics=("SNECKO_SKULL",), ally_potions=(p_names[1],)))])
    with torch.no_grad():
        a = net_on(o_base)
        b = net_on(o_diff)
        assert (a["value"] - b["value"]).abs().max().item() > 1e-6
        assert (a["logits"][0, :3] - b["logits"][0, :3]).abs().max().item() > 1e-6


def test_gradient_flow_and_lr_mult() -> None:
    vocab, catalog = _load_live_vc()
    tok = _mk_tok(vocab)
    cfg = dataclasses.replace(TINY_BASE, ally_coop_v1=True)
    net = SpireNet(tok.layout, cfg, catalog)
    assert net.ally_coop_v1 is not None

    groups = _param_groups(net, weight_decay=1e-4, ally_coop_v1_lr_mult=8.0)
    ac_groups = [g for g in groups if g.get("ally_coop_v1")]
    assert ac_groups and all(g["lr_mult"] == 8.0 for g in ac_groups)

    base_lr = 1e-3
    opt = torch.optim.AdamW(groups, lr=base_lr)
    for g in opt.param_groups:
        g["lr"] = base_lr * g.get("lr_mult", 1.0)

    frames = [
        _mk_2p_combat(vocab, ally_char="DEFECT"),
        _mk_2p_card_reward(vocab, ally_char="IRONCLAD"),
        _mk_2p_shop(vocab, ally_char="REGENT"),
        _mk_2p_treasure(vocab, ally_char="SILENT"),
    ]
    batch = tok.collate([tok.encode(f) for f in frames])

    required_prefixes = (
        "card_ally_class_logit",
        "relic_ally_class_logit",
        "ally_card_emb",
        "ally_relic_emb",
        "ally_potion_emb",
        "cand_card_emb",
        "glob_pre_out",
        "glob_post_out",
        "cond_out",
        "card_tok_out",
        "card_logit_out",
        "relic_tok_out",
        "relic_logit_out",
        "hand_tok_out",
    )

    for step in range(2):
        opt.zero_grad()
        out = net(batch)
        logits = out["logits"]
        legal = torch.isfinite(logits)
        safe_logits = logits.masked_fill(~legal, 0.0)
        loss = safe_logits.sum() * 0.2 + out["value"].sum() + out["pwin_logit"].sum()
        loss.backward()
        if step == 1:
            for name, p in net.ally_coop_v1.named_parameters():
                assert p.grad is not None, f"missing grad on {name}"
                assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
            for pref in required_prefixes:
                grads = [p.grad.abs().sum().item() for n, p in net.ally_coop_v1.named_parameters() if n.startswith(pref)]
                assert grads and sum(grads) > 0.0, f"zero grad on {pref}"
        opt.step()


@pytest.mark.parametrize(
    "ckpt_path,cfg_rel",
    [
        (
            REPO_ROOT / "runs" / "ironclad-2p-async-race-v0115" / "ckpt" / "latest.pt",
            "configs/runs/ironclad-2p-async-race-local4090.json",
        ),
        (
            PROJECT_ROOT / "runs" / "silent-2p-async-race-v0115" / "synced" / "latest.pt",
            "configs/runs/silent-2p-async-race-l4.json",
        ),
    ],
)
def test_real_checkpoint_preserve_counters_upgrade_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ckpt_path: Path, cfg_rel: str
) -> None:
    if not ckpt_path.is_file():
        pytest.skip(f"checkpoint missing: {ckpt_path}")
    vocab, catalog = _load_live_vc()
    monkeypatch.chdir(PY_ROOT)
    cfg_path = PY_ROOT / cfg_rel
    cfg = load_config(str(cfg_path))
    out_pt = tmp_path / "upgraded.pt"

    proc = subprocess.run(
        [
            sys.executable, "-B", str(PY_ROOT / "scripts" / "make_warmstart_ckpt.py"),
            "--in", str(ckpt_path),
            "--out", str(out_pt),
            "--run-config", str(cfg_path),
            "--vocab", str(REPO_ROOT / "host" / "vocab" / "vocab.json"),
            "--catalog", str(REPO_ROOT / "host" / "vocab" / "catalog.json"),
            "--preserve-counters",
        ],
        cwd=str(PY_ROOT),
        env={**dict(__import__("os").environ), "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"make_warmstart_ckpt failed:\n{proc.stdout}\n{proc.stderr}"
    assert "SELF-VERIFY OK" in proc.stdout

    ck_old = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ck_new = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert ck_new["counters"]["updates"] == ck_old["counters"]["updates"]
    assert ck_new["counters"]["samples_seen"] == ck_old["counters"]["samples_seen"]
    assert ck_new["config"]["ally_coop_v1_lr_mult"] == 8.0

    # Verify Step-0 forward parity between pre-upgrade and upgraded EMA weights
    from spire.evalpanel import load_policy_net

    vocab_path = REPO_ROOT / "host" / "vocab" / "vocab.json"
    catalog_path = REPO_ROOT / "host" / "vocab" / "catalog.json"
    net_old, tok_old, _, _ = load_policy_net(
        ckpt_path, device="cpu", weights="ema", vocab_path=vocab_path, catalog_path=catalog_path
    )
    net_new, tok_new, _, _ = load_policy_net(
        out_pt, device="cpu", weights="ema", vocab_path=vocab_path, catalog_path=catalog_path
    )
    net_old.eval()
    net_new.eval()

    frames_raw = [_mk_2p_combat(vocab, with_map_node=True), _mk_2p_card_reward(vocab), _mk_2p_shop(vocab)]
    frames = []
    for f in frames_raw:
        # Append empty FORECAST + TURN/FOE/ROUTE trailer tables (N_TABLES 16 -> 20) for real configs.
        import numpy as np
        from spire.schema import (
            DIR_STRIDE,
            FORECAST_N_COLS,
            FORECAST_TABLE,
            FNV_EMPTY_I32,
            H,
            WORD,
            CALC_N_COLS,
            CALC_TABLES,
        )
        arr = np.frombuffer(f.payload, dtype="<i4").copy()
        pos = arr.size
        trailers = []
        for tid, nc in ((FORECAST_TABLE, FORECAST_N_COLS), *zip(CALC_TABLES, CALC_N_COLS)):
            trailers.append(np.array([tid, 0, nc, (pos + DIR_STRIDE) * WORD, FNV_EMPTY_I32], dtype="<i4"))
            pos += DIR_STRIDE
        arr = np.concatenate([arr, *trailers])
        arr[int(H.N_TABLES)] = 20
        arr[int(H.FRAME_BYTES)] = arr.size * WORD
        frames.append(parse_frame(arr.tobytes()))
    batch_old = tok_old.collate([tok_old.encode(f) for f in frames])
    batch_new = tok_new.collate([tok_new.encode(f) for f in frames])
    with torch.no_grad():
        oo = net_old(batch_old)
        on = net_new(batch_new)
    for k in OUTPUT_KEYS:
        a, b = oo[k], on[k]
        m = torch.isfinite(a) | torch.isfinite(b)
        assert (a[m] - b[m]).abs().max().item() == 0.0, f"Step-0 upgrade parity failed on {k}"
