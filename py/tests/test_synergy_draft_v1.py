"""Unit tests for SynergyDraftV1Module (model.synergy_draft_v1) and in-place checkpoint upgrade."""
from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.host import real_host_spec
from spire.learner import Learner
from spire.model import OUTPUT_KEYS, ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import (
    ActionCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    ItemZone,
    Kind,
    MsgType,
    OptionCol,
    OptionKind,
    RelicCol,
    SeatCol,
    Table,
    Verb,
    Zone,
)
from spire.synergy_draft_v1 import (
    SYN_CARD_DIM,
    SYN_GLOB_DIM,
    SYN_RELIC_DIM,
    SynergyDraftV1Module,
)
from spire.synth import FrameBuilder
from spire.tokenize import Ent, Tokenizer, TokenizerConfig, batch_to
from spire.train import load_config
from spire.vocab import Catalog, Vocab

PY_ROOT = Path(__file__).resolve().parents[1]
TINY_BASE = ModelConfig(
    d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16,
    value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
    seat_symmetry=True, plan_slots=2,
    silent_shiv_v1=True,
)


def _load_live_vc() -> tuple[Vocab, Catalog]:
    vdir = PY_ROOT.parent / "host" / "vocab"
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


def _mk_combat(vocab: Vocab) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = 1
    fb.glob[G.KIND] = int(Kind.COMBAT)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 5
    fb.glob[G.IN_COMBAT] = 1
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70, energy=3, alive=1, deck_count=12, private_visible=1)
    fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, hp=60, max_hp=70, alive=1, block=0)
    fb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, hp=40, max_hp=40, alive=1, block=0)
    c0 = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=_cid(vocab, "BLADE_DANCE"), energy_cost=1)
    fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=0, relic_id=_rid(vocab, "KUNAI"))
    fb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0)
    fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _mk_card_reward(
    vocab: Vocab,
    *,
    floor: int = 5,
    hp: int = 65,
    max_hp: int = 70,
    deck_cards: list[str] = (),
    offer_cards: list[str] = ("ACCURACY", "BLADE_DANCE"),
    own_relics: list[str] = (),
    ally_attacks: int = 0,
    ally_relics: list[str] = (),
) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = 2
    n_seats = 2 if (ally_attacks > 0 or ally_relics) else 1
    fb.glob[G.KIND] = int(Kind.CARD_REWARD)
    fb.glob[G.N_SEATS] = n_seats
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=hp, max_hp=max_hp, alive=1,
           deck_count=max(1, len(deck_cards)), private_visible=1)
    if n_seats == 2:
        fb.add(Table.SEATS, seat=1, character_id=vocab.id("character", "IRONCLAD"), hp=70, max_hp=80, alive=1,
               deck_count=max(1, ally_attacks), private_visible=0)
        for i in range(ally_attacks):
            fb.add(Table.CARDS, zone=int(Zone.DECK), seat=1, pos=i, count=1, card_id=_cid(vocab, "STRIKE_IRONCLAD"))
        for j, rnm in enumerate(ally_relics):
            fb.add(Table.RELICS, seat=1, zone=int(ItemZone.OWNED), pos=j, relic_id=_rid(vocab, rnm))
    for i, nm in enumerate(deck_cards):
        fb.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=i, count=1, card_id=_cid(vocab, nm))
    for j, rnm in enumerate(own_relics):
        fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=j, relic_id=_rid(vocab, rnm))
    for k, nm in enumerate(offer_cards):
        cr = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=k, count=1, card_id=_cid(vocab, nm))
        fb.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=cr)
    fb.add(Table.ACTIONS, verb=int(Verb.SKIP), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _mk_shop_relics(vocab: Vocab, offer_relics: list[str], deck_cards: list[str] = ("BLADE_DANCE",)) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = 3
    fb.glob[G.KIND] = int(Kind.SHOP)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 6
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=65, max_hp=70, alive=1,
           deck_count=len(deck_cards), private_visible=1)
    for i, nm in enumerate(deck_cards):
        fb.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=i, count=1, card_id=_cid(vocab, nm))
    for k, rnm in enumerate(offer_relics):
        rr = fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OFFER), pos=k, relic_id=_rid(vocab, rnm))
        orow = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=k,
                      key_id=vocab.id("shop_section", "RELIC"), ref_table=int(Table.RELICS), ref_row=rr)
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
    fb.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _mk_treasure_or_event(vocab: Vocab, kind: Kind, opt_kind: OptionKind, offer_relics: list[str]) -> object:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = 4
    fb.glob[G.KIND] = int(kind)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 9
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70, alive=1,
           deck_count=12, private_visible=1)
    for k, rnm in enumerate(offer_relics):
        rr = fb.add(Table.RELICS, seat=0, zone=int(ItemZone.OFFER), pos=k, relic_id=_rid(vocab, rnm))
        orow = fb.add(Table.OPTIONS, kind=int(opt_kind), seat=0, pos=k,
                      key_id=0, ref_table=int(Table.RELICS), ref_row=rr)
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
    return parse_frame(fb.build(hashes=False))


def _extract_from_batch(mod: SynergyDraftV1Module, tok: Tokenizer, frame: object):
    samp = tok.encode(frame)  # type: ignore[arg-type]
    b = batch_to(tok.collate([samp]), torch.device("cpu"))
    B, T = b["tok_mask"].shape
    Nk, Nv = b["kid_mask"].shape[0], b["var_mask"].shape[0]
    A = b["act_mask"].shape[1]
    BT = B * T
    N = BT + Nk + Nv + B * A
    types, raw, dest = b["types"], b["raw"], b["dest"]
    full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
    full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
    return full_types[:BT], full_raw[:BT], mod.extract_features(full_types[:BT], full_raw[:BT], T, BT, B, torch.float32)


def test_step0_exact_zero_parity_all_screens() -> None:
    vocab, catalog = _load_live_vc()
    tok = _mk_tok(vocab)
    torch.manual_seed(123)
    net_off = SpireNet(tok.layout, TINY_BASE, catalog).eval()
    mcfg_on = dataclasses.replace(TINY_BASE, synergy_draft_v1=True)
    torch.manual_seed(123)
    net_on = SpireNet(tok.layout, mcfg_on, catalog).eval()

    # Copy all shared weights identically
    sd_off = net_off.state_dict()
    sd_on = net_on.state_dict()
    for k, v in sd_off.items():
        sd_on[k] = v.clone()
    net_on.load_state_dict(sd_on, strict=True)

    frames = [
        _mk_combat(vocab),
        _mk_card_reward(vocab, floor=5, hp=65, deck_cards=["BLADE_DANCE"], offer_cards=["ACCURACY", "BLADE_DANCE"], own_relics=["KUNAI"]),
        _mk_card_reward(vocab, floor=5, hp=65, deck_cards=["BLADE_DANCE"], offer_cards=["FLANKING", "BLADE_SYMPHONY"], ally_attacks=5, ally_relics=["SHURIKEN"]),
        _mk_shop_relics(vocab, ["KUNAI", "VELVET_CHOKER"], ["BLADE_DANCE", "CLOAK_AND_DAGGER"]),
        _mk_treasure_or_event(vocab, Kind.TREASURE, OptionKind.TREASURE_RELIC, ["KUNAI", "VELVET_CHOKER"]),
        _mk_treasure_or_event(vocab, Kind.EVENT, OptionKind.EVENT_OPTION, ["SHURIKEN", "VELVET_CHOKER"]),
    ]
    with torch.no_grad():
        for fr in frames:
            b = batch_to(tok.collate([tok.encode(fr)]), torch.device("cpu"))  # type: ignore[arg-type]
            o0 = net_off(b)
            o1 = net_on(b)
            for key in OUTPUT_KEYS:
                diff = (o0[key] - o1[key]).abs()
                finite = torch.isfinite(o0[key]) & torch.isfinite(o1[key])
                assert torch.equal(torch.isfinite(o0[key]), torch.isfinite(o1[key]))
                if finite.any():
                    assert float(diff[finite].max()) == 0.0, f"non-zero Step-0 diff on {key}: {float(diff[finite].max())}"


def test_synergy_features_combat_zero_and_ooc_semantics() -> None:
    vocab, catalog = _load_live_vc()
    tok = _mk_tok(vocab)
    mod = SynergyDraftV1Module(tok.layout, catalog, 32)
    c_zone_slot = tok.layout.slot(Ent.CARD, CardCol.ZONE)
    c_cid_slot = tok.layout.slot(Ent.CARD, CardCol.CARD_ID)
    r_zone_slot = tok.layout.slot(Ent.RELIC, RelicCol.ZONE)
    r_rid_slot = tok.layout.slot(Ent.RELIC, RelicCol.RELIC_ID)

    # 1. Combat strictly zero
    _, _, (cf, cm, rf, rm, gf, gm) = _extract_from_batch(mod, tok, _mk_combat(vocab))
    assert float(cm.abs().sum()) == 0.0 and float(cf.abs().sum()) == 0.0
    assert float(rm.abs().sum()) == 0.0 and float(rf.abs().sum()) == 0.0
    assert float(gm.abs().sum()) == 0.0 and float(gf.abs().sum()) == 0.0

    def _card_row(tt, tr, cf_, cid):
        idx = ((tt == int(Ent.CARD)) & (tr[:, c_zone_slot].long() == int(Zone.OFFER)) & (tr[:, c_cid_slot].long() == cid)).nonzero(as_tuple=False)[0, 0]
        return cf_[int(idx)]

    # 2. Owned KUNAI boosts BLADE_DANCE col 9 (core relic) & col 10 (any shiv relic)
    tt0, tr0, (cf0, _, _, _, _, _) = _extract_from_batch(mod, tok, _mk_card_reward(vocab, offer_cards=["BLADE_DANCE"]))
    tt1, tr1, (cf1, _, _, _, _, _) = _extract_from_batch(mod, tok, _mk_card_reward(vocab, offer_cards=["BLADE_DANCE"], own_relics=["KUNAI"]))
    bd0 = _card_row(tt0, tr0, cf0, _cid(vocab, "BLADE_DANCE"))
    bd1 = _card_row(tt1, tr1, cf1, _cid(vocab, "BLADE_DANCE"))
    assert float(bd1[9]) > float(bd0[9]) and float(bd1[10]) > float(bd0[10])

    # 3. Act 1 high-HP vs low-HP speculative ACCURACY
    tth, trh, (cfh, _, _, _, _, _) = _extract_from_batch(mod, tok, _mk_card_reward(vocab, floor=4, hp=68, max_hp=70, offer_cards=["ACCURACY"]))
    ttl, trl, (cfl, _, _, _, _, _) = _extract_from_batch(mod, tok, _mk_card_reward(vocab, floor=4, hp=15, max_hp=70, offer_cards=["ACCURACY"]))
    acc_hi = _card_row(tth, trh, cfh, _cid(vocab, "ACCURACY"))
    acc_lo = _card_row(ttl, trl, cfl, _cid(vocab, "ACCURACY"))
    assert float(acc_hi[6]) > float(acc_lo[6])  # higher safety-weighted speculative option value
    assert float(acc_lo[8]) > float(acc_hi[8])  # higher Act 1 low-HP risk guard

    # 4. Offered KUNAI vs VELVET_CHOKER in SHOP
    tts, trs, (_, _, rfs, rms, _, _) = _extract_from_batch(mod, tok, _mk_shop_relics(vocab, ["KUNAI", "VELVET_CHOKER"], ["BLADE_DANCE", "CLOAK_AND_DAGGER"]))
    ik = int(((tts == int(Ent.RELIC)) & (trs[:, r_zone_slot].long() == int(ItemZone.OFFER)) & (trs[:, r_rid_slot].long() == _rid(vocab, "KUNAI"))).nonzero(as_tuple=False)[0, 0])
    iv = int(((tts == int(Ent.RELIC)) & (trs[:, r_zone_slot].long() == int(ItemZone.OFFER)) & (trs[:, r_rid_slot].long() == _rid(vocab, "VELVET_CHOKER"))).nonzero(as_tuple=False)[0, 0])
    assert float(rms[ik]) == 1.0 and float(rms[iv]) == 1.0
    assert float(rfs[ik, 1]) > 0.0 and float(rfs[ik, 5]) > 0.0 and float(rfs[ik, 9]) == 0.0
    assert float(rfs[iv, 9]) > 0.0 and float(rfs[iv, 1]) == 0.0

    # 5. 2P ally attack deck + SHURIKEN boosts FLANKING cols 16 & 17
    tta, tra, (cfa, _, _, _, gfa, _) = _extract_from_batch(mod, tok, _mk_card_reward(vocab, offer_cards=["FLANKING"], ally_attacks=4, ally_relics=["SHURIKEN"]))
    fl = _card_row(tta, tra, cfa, _cid(vocab, "FLANKING"))
    assert float(fl[16]) == 1.0 and float(fl[17]) > 0.0
    assert float(gfa[:, 7].max()) > 0.0


def test_synergy_draft_gradients_finite_nonzero() -> None:
    vocab, catalog = _load_live_vc()
    tok = _mk_tok(vocab)
    mcfg = dataclasses.replace(TINY_BASE, synergy_draft_v1=True)
    net = SpireNet(tok.layout, mcfg, catalog)
    fr = _mk_shop_relics(vocab, ["KUNAI", "VELVET_CHOKER"], ["BLADE_DANCE", "CLOAK_AND_DAGGER"])
    fr_cr = _mk_card_reward(vocab, floor=4, hp=65, deck_cards=["BLADE_DANCE"], offer_cards=["ACCURACY", "BLADE_DANCE"], own_relics=["SHURIKEN"])
    b = batch_to(tok.collate([tok.encode(fr), tok.encode(fr_cr)]), torch.device("cpu"))  # type: ignore[arg-type]
    out = net(b)
    loss = out["value"].sum() + out["logits"].masked_fill(~torch.isfinite(out["logits"]), 0.0).sum()
    loss.backward()
    syn = net.synergy_draft_v1
    assert syn is not None
    for name in ("card_out", "relic_out", "glob_out"):
        g = getattr(syn, name).weight.grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0.0, f"bad grad for {name}"


def test_real_checkpoint_preserve_counters_upgrade(tmp_path: Path) -> None:
    src_ckpt = Path("/home/colemak/projects/spire2advisor/runs/silent-shiv-v0115/synced/latest.pt")
    if not src_ckpt.is_file():
        pytest.skip("live synced latest.pt not present")
    src = torch.load(src_ckpt, map_location="cpu", weights_only=True)
    cfg_rel = "configs/runs/silent-shiv-v0115-l4.json"
    if not (PY_ROOT / cfg_rel).is_file():
        cfg_rel = "configs/runs/silent-2p-async-race-l4.json"
    out_ckpt = tmp_path / "upgraded.pt"
    res = subprocess.run(
        [
            sys.executable, "-B", "scripts/make_warmstart_ckpt.py",
            "--preserve-counters",
            "--in", str(src_ckpt),
            "--out", str(out_ckpt),
            "--run-config", cfg_rel,
        ],
        cwd=str(PY_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "SELF-VERIFY OK" in res.stdout
    up = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert up["counters"]["updates"] == src["counters"]["updates"]
    assert up["counters"]["samples_seen"] == src["counters"]["samples_seen"]
    assert up["counters"]["ema_steps"] == src["counters"]["ema_steps"]
    new_keys = sorted(set(up["model"]) - set(src["model"]))
    assert new_keys and all(
        k.startswith((
            "synergy_draft_v1.",
            "ally_coop_v1.",
            "draw_top_select_v1.",
            "dominated_and_power_first_v1.",
            "enchant_select_v1.",
            "pile_forecast_v2.",
            "macro_obs_v1.pubrun_fix_v1.",
            "calc6r6_inputs_v1.",
            "ctde_critic_v1.",
        ))
        for k in new_keys
    )
    assert not (set(src["model"]) - set(up["model"]))
