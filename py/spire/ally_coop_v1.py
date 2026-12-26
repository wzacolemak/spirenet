"""Zero-initialized pure-Python Teammate Class, Deck, Relic & Potion module (``model.ally_coop_v1``).

Pure-Python, 100% public-information residual module (ZERO Host/Wire/Tokenizer changes,
ZERO hardcoded card or relic names, strictly ``0.0`` at Step 0 via zero-initialized output
projections and logit tables, strictly ``0.0`` in 1P solo where ``N_SEATS <= 1``) exposing
teammate identity and public game state to both combat and out-of-combat decisions:

1. **Shared Teammate State Encoder (79 -> 48 -> ``glob_pre``, ``glob_post``, ``cond``)**:
   - One-hot/multi-hot teammate character class vector over the 6 playable classes
     (``DEFECT``, ``FOOL``, ``IRONCLAD``, ``NECROBINDER``, ``REGENT``, ``SILENT``).
   - Teammate public vitals (alive, HP ratio, combat block, gold, deck size, relic count, potion count).
   - Teammate public ``Zone.DECK`` role distribution (18 catalog-derived dims) and learned card bag (16 dims).
   - Teammate ``ItemZone.OWNED`` relic role counts (8 catalog-derived dims) and learned relic bag (16 dims).
   - Teammate ``ItemZone.OWNED`` learned potion bag (8 dims).
   Active in both combat and out-of-combat ``ViewMode.SEAT`` frames.

2. **Out-of-Combat Candidate Card Branch (38 -> 48, paired with teammate state 144 -> 48)**:
   - ``Ent.CARD`` token residual (``Zone.OFFER`` / ``Zone.CHOICE``) plus direct zero-init
     ``card_ally_class_logit`` (``(n_card_rows, 6)``) and MLP logit shortcut strictly restricted to
     positive acquisitions (``Zone.OFFER`` or ``CARD_SELECT``/``CHOOSE_A_CARD``), never biasing
     ``DECK_REMOVAL``, ``DECK_TRANSFORM``, ``DECK_UPGRADE``, or ``DECK_ENCHANT``.

3. **Out-of-Combat Offered Relic Branch (27 -> 32, paired with teammate state 96 -> 32)**:
   - ``Ent.RELIC`` token residual (``ItemZone.OFFER``) plus direct zero-init
     ``relic_ally_class_logit`` (``(n_relic_rows, 6)``) and MLP logit shortcut.

4. **In-Combat Hand Card Branch (39 -> 32, paired with teammate state 96 -> 32)**:
   - Acting seat ``Zone.HAND`` token residual conditioned on teammate state, round, and vitals.

5. **Option Logit Propagation**:
   - Propagates offered card/relic logit deltas onto ``Ent.OPTION`` tokens pointing at them via
     ``rel[1]`` (covering ``SHOP_ENTRY`` cards/relics, ``REWARD_ITEM``, ``TREASURE_RELIC``, and
     ``EVENT`` card offers without touching ``CARD_REMOVAL``).

All operations are strictly ``O(B * T)`` with static padded tensor shapes (ZERO ``(B, T, T)``
tensors, ZERO ``.item()``, ZERO host syncs, ZERO Python loops over ``B``/``T``), safe for CUDA
``GraphRunner`` and ``bf16``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import CardCol, CardSelectSub, G, ItemZone, Kind, PotionCol, RelicCol, SeatCol, Zone
from .tokenize import Ent, TokenLayout
from .vocab import Catalog, Vocab

ALLY_COOP_V1_INIT_SEED = 0x414C4C59  # "ALLY"
CANONICAL_PLAYABLE_CHARS: tuple[str, ...] = (
    "DEFECT",
    "FOOL",
    "IRONCLAD",
    "NECROBINDER",
    "REGENT",
    "SILENT",
)
ALLY_N_CLASSES = 6
ALLY_CARD_ROLE_DIM = 18
ALLY_RELIC_ROLE_DIM = 8
ALLY_VITALS_DIM = 7
ALLY_CARD_BAG_DIM = 16
ALLY_RELIC_BAG_DIM = 16
ALLY_POTION_BAG_DIM = 8
ALLY_CTX_DIM = (
    ALLY_N_CLASSES
    + ALLY_VITALS_DIM
    + ALLY_CARD_ROLE_DIM
    + ALLY_RELIC_ROLE_DIM
    + ALLY_CARD_BAG_DIM
    + ALLY_RELIC_BAG_DIM
    + ALLY_POTION_BAG_DIM
)  # 79
ALLY_STATE_DIM = 48

ALLY_CARD_CTX_DIM = ALLY_CARD_ROLE_DIM + 4  # 22
ALLY_CARD_IN_DIM = ALLY_CARD_CTX_DIM + ALLY_CARD_BAG_DIM  # 38
ALLY_CARD_HIDDEN = 48

ALLY_RELIC_CTX_DIM = ALLY_RELIC_ROLE_DIM + 3  # 11
ALLY_RELIC_IN_DIM = ALLY_RELIC_CTX_DIM + ALLY_RELIC_BAG_DIM  # 27
ALLY_RELIC_HIDDEN = 32

ALLY_HAND_CTX_DIM = ALLY_CARD_ROLE_DIM + 5  # 23
ALLY_HAND_IN_DIM = ALLY_HAND_CTX_DIM + ALLY_CARD_BAG_DIM  # 39
ALLY_HAND_HIDDEN = 32

_CARD_ATTR_VARS_15 = frozenset({"StrengthPower", "DexterityPower", "VigorPower"})
_CARD_ATTR_VARS_16 = frozenset({"PoisonPower", "DoomPower"})
_CARD_ATTR_VARS_17 = frozenset({
    "Stars", "Forge", "FocusPower", "AimPower", "Summon", "OstyDamage", "StretchPower",
})
_CARD_ATTR_TAGS_17 = frozenset({"Shiv", "Wah", "Cho", "Ki", "Shoot"})

_RELIC_DEF_VARS = frozenset({"Block", "Heal", "MaxHp"})
_RELIC_OFF_VARS = frozenset({"Damage", "StrengthPower", "VulnerablePower", "ExtraDamage", "Repeat"})
_RELIC_SPEC_VARS = frozenset({"Stars", "Lightning", "AimPower"})


def build_char_slot_table(vocab: Vocab | None, n_char_rows: int) -> np.ndarray:
    """Map character vocab IDs -> canonical 0..5 slot (-1 for non-playable/padding)."""
    tbl = np.full((max(int(n_char_rows), 1),), -1, dtype=np.int64)
    if vocab is None or "character" not in vocab.categories:
        return tbl
    entries = vocab["character"].entries
    c_idx = vocab["character"].index
    matched = 0
    for slot, name in enumerate(CANONICAL_PLAYABLE_CHARS):
        vid = c_idx.get(name, -1)
        if 0 < vid < tbl.shape[0]:
            tbl[int(vid)] = slot
            matched += 1
    if matched == 0:
        slot = 0
        for vid, nm in enumerate(entries):
            if vid <= 0 or vid >= tbl.shape[0]:
                continue
            u = str(nm).upper()
            if u.startswith("<") or "DEPRECATED" in u or "RANDOM" in u or "ROTATING" in u:
                continue
            tbl[vid] = slot
            slot += 1
            if slot >= ALLY_N_CLASSES:
                break
    return tbl


def build_ally_card_role_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    """Build catalog-derived (n_card_rows, 18) role table with zero hardcoded card names."""
    tbl = np.zeros((max(int(n_card_rows), 1), ALLY_CARD_ROLE_DIM), dtype=np.float32)
    if catalog is None:
        return tbl
    for cid in catalog.entries.get("card", ()):
        if cid <= 0 or cid >= tbl.shape[0]:
            continue
        rec = catalog.entry("card", cid, 0)
        if not rec:
            continue
        ctype = str(rec.get("type") or "")
        target_type = str(rec.get("target_type") or "")
        mp_constraint = str(rec.get("multiplayer_constraint") or "")
        energy_cost = int(rec.get("energy_cost") or 0)
        costs_x = bool(rec.get("costs_x"))
        keywords = set(rec.get("keywords") or ())
        pvars = set(rec.get("printed_vars") or ())
        tags = set(rec.get("tags") or ())
        orb_evoke = str(rec.get("orb_evoke_type") or "")

        row = tbl[cid]
        if ctype == "Attack":
            row[0] = 1.0
        elif ctype == "Skill":
            row[1] = 1.0
        elif ctype == "Power":
            row[2] = 1.0
        elif ctype in ("Curse", "Status"):
            row[3] = 1.0
        if bool(rec.get("gains_block")) or ("Block" in pvars):
            row[4] = 1.0
        if target_type == "AllEnemies":
            row[5] = 1.0
        if target_type in ("AnyAlly", "AllAllies"):
            row[6] = 1.0
        if mp_constraint == "MultiplayerOnly":
            row[7] = 1.0
        if energy_cost == 0 and not costs_x:
            row[8] = 1.0
        if energy_cost >= 2 or costs_x:
            row[9] = 1.0
        if "Exhaust" in keywords:
            row[10] = 1.0
        if "Cards" in pvars:
            row[11] = 1.0
        if "Energy" in pvars:
            row[12] = 1.0
        if "VulnerablePower" in pvars:
            row[13] = 1.0
        if "WeakPower" in pvars:
            row[14] = 1.0
        if pvars & _CARD_ATTR_VARS_15:
            row[15] = 1.0
        if pvars & _CARD_ATTR_VARS_16:
            row[16] = 1.0
        if (
            (pvars & _CARD_ATTR_VARS_17)
            or (orb_evoke not in ("", "None"))
            or (tags & _CARD_ATTR_TAGS_17)
        ):
            row[17] = 1.0
    return tbl


def build_ally_relic_role_table(catalog: Catalog | None, n_relic_rows: int) -> np.ndarray:
    """Build catalog-derived (n_relic_rows, 8) role table with zero hardcoded relic names."""
    tbl = np.zeros((max(int(n_relic_rows), 1), ALLY_RELIC_ROLE_DIM), dtype=np.float32)
    if catalog is None:
        return tbl
    for rid in catalog.entries.get("relic", ()):
        if rid <= 0 or rid >= tbl.shape[0]:
            continue
        rec = catalog.entry("relic", rid, 0)
        if not rec:
            continue
        rarity = str(rec.get("rarity") or "")
        pvars = set(rec.get("printed_vars") or ())

        row = tbl[rid]
        if rarity in ("Boss", "Ancient"):
            row[0] = 1.0
        if rarity in ("Rare", "Shop"):
            row[1] = 1.0
        if "Energy" in pvars:
            row[2] = 1.0
        if "Cards" in pvars:
            row[3] = 1.0
        if pvars & _RELIC_DEF_VARS:
            row[4] = 1.0
        if pvars & _RELIC_OFF_VARS:
            row[5] = 1.0
        if "DexterityPower" in pvars:
            row[6] = 1.0
        if bool(rec.get("adds_pet")) or bool(rec.get("spawns_pets")) or bool(pvars & _RELIC_SPEC_VARS):
            row[7] = 1.0
    return tbl


class AllyCoopV1Module(nn.Module):
    """Zero-initialized public teammate-class, deck, relic, and potion awareness module."""

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_model: int, d_cond: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cond = d_cond

        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_kind_sub = layout.derived_slot[Ent.GLOBAL]["kind_sub"]
        self._g_n_seats = layout.slot(Ent.GLOBAL, G.N_SEATS)
        self._g_floor = layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_round = layout.slot(Ent.GLOBAL, G.COMBAT_ROUND)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._s_idx = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_char = layout.slot(Ent.SEAT, SeatCol.CHARACTER_ID)
        self._s_alive = layout.slot(Ent.SEAT, SeatCol.ALIVE)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._s_block = layout.slot(Ent.SEAT, SeatCol.BLOCK)
        self._s_gold = layout.slot(Ent.SEAT, SeatCol.GOLD)
        self._s_deck_cnt = layout.slot(Ent.SEAT, SeatCol.DECK_COUNT)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_count = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_cid = layout.slot(Ent.CARD, CardCol.CARD_ID)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)

        self._p_seat = layout.slot(Ent.POTION, PotionCol.SEAT)
        self._p_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._p_pid = layout.slot(Ent.POTION, PotionCol.POTION_ID)

        n_char_rows = max(int(layout.regions["character"][1]), 1)
        n_card_rows = max(int(layout.regions["card"][1]), 1)
        n_relic_rows = max(int(layout.regions["relic"][1]), 1)
        n_potion_rows = max(int(layout.regions["potion"][1]), 1)

        vocab = None if catalog is None else catalog.vocab
        self.register_buffer(
            "char_slot_tbl",
            torch.from_numpy(build_char_slot_table(vocab, n_char_rows)),
            persistent=False,
        )
        self.register_buffer(
            "card_role_tbl",
            torch.from_numpy(build_ally_card_role_table(catalog, n_card_rows)),
            persistent=False,
        )
        self.register_buffer(
            "relic_role_tbl",
            torch.from_numpy(build_ally_relic_role_table(catalog, n_relic_rows)),
            persistent=False,
        )

        # Learned bag & candidate identity embeddings (padding_idx=0)
        self.ally_card_emb = nn.Embedding(n_card_rows, ALLY_CARD_BAG_DIM, padding_idx=0)
        self.ally_relic_emb = nn.Embedding(n_relic_rows, ALLY_RELIC_BAG_DIM, padding_idx=0)
        self.ally_potion_emb = nn.Embedding(n_potion_rows, ALLY_POTION_BAG_DIM, padding_idx=0)
        self.cand_card_emb = nn.Embedding(n_card_rows, ALLY_CARD_BAG_DIM, padding_idx=0)

        # Direct Card/Relic x Teammate-Class logit bias tables (exact 0.0 at Step 0)
        self.card_ally_class_logit = nn.Parameter(torch.zeros(n_card_rows, ALLY_N_CLASSES))
        self.relic_ally_class_logit = nn.Parameter(torch.zeros(n_relic_rows, ALLY_N_CLASSES))

        # Shared teammate state encoder
        self.ally_norm = nn.LayerNorm(ALLY_CTX_DIM, elementwise_affine=False)
        self.ally_in = nn.Linear(ALLY_CTX_DIM, ALLY_STATE_DIM)
        self.glob_pre_out = nn.Linear(ALLY_STATE_DIM, d_model, bias=False)
        self.glob_post_out = nn.Linear(ALLY_STATE_DIM, d_model, bias=False)
        self.cond_out = nn.Linear(ALLY_STATE_DIM, d_cond, bias=False)

        # Out-of-combat candidate card branch
        self.card_norm = nn.LayerNorm(ALLY_CARD_IN_DIM, elementwise_affine=False)
        self.card_in = nn.Linear(ALLY_CARD_IN_DIM, ALLY_CARD_HIDDEN)
        self.card_pair = nn.Linear(ALLY_CARD_HIDDEN * 3, ALLY_CARD_HIDDEN)
        self.card_tok_out = nn.Linear(ALLY_CARD_HIDDEN, d_model, bias=False)
        self.card_logit_out = nn.Linear(ALLY_CARD_HIDDEN, 1, bias=False)

        # Out-of-combat offered relic branch
        self.relic_norm = nn.LayerNorm(ALLY_RELIC_IN_DIM, elementwise_affine=False)
        self.relic_in = nn.Linear(ALLY_RELIC_IN_DIM, ALLY_RELIC_HIDDEN)
        self.relic_ally_proj = nn.Linear(ALLY_STATE_DIM, ALLY_RELIC_HIDDEN)
        self.relic_pair = nn.Linear(ALLY_RELIC_HIDDEN * 3, ALLY_RELIC_HIDDEN)
        self.relic_tok_out = nn.Linear(ALLY_RELIC_HIDDEN, d_model, bias=False)
        self.relic_logit_out = nn.Linear(ALLY_RELIC_HIDDEN, 1, bias=False)

        # In-combat acting hand branch
        self.hand_norm = nn.LayerNorm(ALLY_HAND_IN_DIM, elementwise_affine=False)
        self.hand_in = nn.Linear(ALLY_HAND_IN_DIM, ALLY_HAND_HIDDEN)
        self.hand_ally_proj = nn.Linear(ALLY_STATE_DIM, ALLY_HAND_HIDDEN)
        self.hand_pair = nn.Linear(ALLY_HAND_HIDDEN * 3, ALLY_HAND_HIDDEN)
        self.hand_tok_out = nn.Linear(ALLY_HAND_HIDDEN, d_model, bias=False)

        self.reset_deterministic(0.02)

    def reset_deterministic(self, init_std: float) -> None:
        g = torch.Generator(device="cpu").manual_seed(ALLY_COOP_V1_INIT_SEED)
        with torch.no_grad():
            for emb in (self.ally_card_emb, self.ally_relic_emb, self.ally_potion_emb, self.cand_card_emb):
                w = torch.empty(emb.weight.shape, dtype=torch.float32).normal_(0.0, init_std, generator=g)
                w[0].zero_()
                emb.weight.copy_(w.to(emb.weight.dtype))
            for lin in (
                self.ally_in,
                self.card_in,
                self.card_pair,
                self.relic_in,
                self.relic_ally_proj,
                self.relic_pair,
                self.hand_in,
                self.hand_ally_proj,
                self.hand_pair,
            ):
                w = torch.empty(lin.weight.shape, dtype=torch.float32).normal_(0.0, init_std, generator=g)
                lin.weight.copy_(w.to(lin.weight.dtype))
                if lin.bias is not None:
                    lin.bias.zero_()
            self.card_ally_class_logit.zero_()
            self.relic_ally_class_logit.zero_()
            for out_lin in (
                self.glob_pre_out,
                self.glob_post_out,
                self.cond_out,
                self.card_tok_out,
                self.card_logit_out,
                self.relic_tok_out,
                self.relic_logit_out,
                self.hand_tok_out,
            ):
                out_lin.weight.zero_()

    def extract_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        T: int,
        B: int,
    ) -> dict[str, Tensor]:
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)

            # ---- 1. GLOBAL / DECISION ----
            is_glob_bt = tt == int(Ent.GLOBAL)
            kind_b = torch.where(is_glob_bt, tr[:, :, self._g_kind].long(), 0).sum(dim=1)
            kind_sub_b = torch.where(is_glob_bt, tr[:, :, self._g_kind_sub].long() & 15, 0).sum(dim=1)
            n_seats_b = torch.where(is_glob_bt, tr[:, :, self._g_n_seats].long().clamp_min(1), 0).sum(dim=1).clamp_min(1)
            is_mp_bool_b = n_seats_b > 1
            is_mp_b = is_mp_bool_b.float()
            is_mp_b1 = is_mp_bool_b.unsqueeze(1)
            in_combat_b = torch.where(is_glob_bt, tr[:, :, self._g_in_combat].long(), 0).sum(dim=1) > 0
            out_combat_b = ~in_combat_b
            in_combat_b1 = in_combat_b.unsqueeze(1)
            out_combat_b1 = out_combat_b.unsqueeze(1)
            in_combat_f = in_combat_b.float()
            floor_b = torch.where(is_glob_bt, tr[:, :, self._g_floor].float().clamp_min(0.0), 0.0).sum(dim=1)
            rem_floor_b = (1.0 - floor_b / 50.0).clamp(0.0, 1.0)
            round_b = torch.where(is_glob_bt, tr[:, :, self._g_round].float().clamp_min(0.0), 0.0).sum(dim=1)
            round_norm_b = (round_b / 10.0).clamp(0.0, 2.0)

            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)

            # ---- 2. SEATS (own HP ratio + teammate class one-hot + public vitals) ----
            is_seat_bt = tt == int(Ent.SEAT)
            s_idx_bt = tr[:, :, self._s_idx].long()
            is_act_seat_bt = is_seat_bt & (s_idx_bt == act_seat_b1)
            own_hp_b = torch.where(is_act_seat_bt, tr[:, :, self._s_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            own_max_hp_b = torch.where(is_act_seat_bt, tr[:, :, self._s_max_hp].float().clamp_min(1.0), 0.0).sum(dim=1).clamp_min(1.0)
            own_hp_ratio_b = (own_hp_b / own_max_hp_b).clamp(0.0, 1.0)

            is_ally_seat_bt = is_seat_bt & (s_idx_bt != act_seat_b1) & (s_idx_bt >= 0) & is_mp_b1
            is_ally_seat_f = is_ally_seat_bt.float()
            s_char_bt = tr[:, :, self._s_char].long().clamp(0, self.char_slot_tbl.shape[0] - 1)
            ally_slot_bt = self.char_slot_tbl[s_char_bt]
            ally_slot_valid = (ally_slot_bt >= 0).float().unsqueeze(-1)
            ally_oh_bt = F.one_hot(ally_slot_bt.clamp(0, ALLY_N_CLASSES - 1), ALLY_N_CLASSES).float() * ally_slot_valid
            ally_char_oh = (ally_oh_bt * is_ally_seat_f.unsqueeze(-1)).sum(dim=1).clamp(0.0, 1.0) * is_mp_b.unsqueeze(-1)

            ally_n_b = is_ally_seat_f.sum(dim=1).clamp_min(1.0)
            ally_alive_b = (torch.where(is_ally_seat_bt, tr[:, :, self._s_alive].float().clamp(0.0, 1.0), 0.0).sum(dim=1) / ally_n_b) * is_mp_b
            ally_hp_b = torch.where(is_ally_seat_bt, tr[:, :, self._s_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            ally_max_hp_b = torch.where(is_ally_seat_bt, tr[:, :, self._s_max_hp].float().clamp_min(0.0), 0.0).sum(dim=1).clamp_min(1.0)
            ally_hp_ratio_b = (ally_hp_b / ally_max_hp_b).clamp(0.0, 1.0) * is_mp_b
            ally_block_sum_b = torch.where(is_ally_seat_bt, tr[:, :, self._s_block].float().clamp_min(0.0), 0.0).sum(dim=1)
            ally_block_norm_b = (torch.log1p(ally_block_sum_b) / 4.0).clamp(0.0, 2.0) * in_combat_f * is_mp_b
            ally_gold_sum_b = torch.where(is_ally_seat_bt, tr[:, :, self._s_gold].float().clamp_min(0.0), 0.0).sum(dim=1)
            ally_gold_norm_b = (torch.log1p(ally_gold_sum_b) / 6.0).clamp(0.0, 2.0) * is_mp_b
            ally_deck_cnt_seat_sum_b = torch.where(is_ally_seat_bt, tr[:, :, self._s_deck_cnt].float().clamp_min(0.0), 0.0).sum(dim=1)
            ally_deck_cnt_seat_b = (ally_deck_cnt_seat_sum_b / 30.0).clamp(0.0, 2.0) * is_mp_b

            # ---- 3. CARDS (teammate public deck in BOTH combat & OOC; own OOC offers; own combat hand) ----
            is_card_bt = tt == int(Ent.CARD)
            c_zone_bt = tr[:, :, self._c_zone].long()
            c_seat_bt = tr[:, :, self._c_seat].long()
            c_cnt_bt = tr[:, :, self._c_count].float().clamp_min(1.0)
            c_cid_bt = tr[:, :, self._c_cid].long().clamp(0, self.card_role_tbl.shape[0] - 1)
            c_roles_bt = self.card_role_tbl[c_cid_bt]  # (B, T, 18)

            is_deck_ally_bt = is_card_bt & (c_zone_bt == int(Zone.DECK)) & (c_seat_bt != act_seat_b1) & (c_seat_bt >= 0) & is_mp_b1
            ally_card_cnt_bt = torch.where(is_deck_ally_bt, c_cnt_bt, 0.0)
            ally_deck_sz_b = ally_card_cnt_bt.sum(dim=1).clamp_min(1.0)
            ally_deck_weights_bt = (ally_card_cnt_bt / ally_deck_sz_b.unsqueeze(1)) * is_mp_b.unsqueeze(1)
            ally_deck_roles_b = (ally_deck_weights_bt.unsqueeze(-1) * c_roles_bt).sum(dim=1)

            cand_mask_bt = is_card_bt & out_combat_b1 & ((c_zone_bt == int(Zone.OFFER)) | (c_zone_bt == int(Zone.CHOICE))) & is_mp_b1
            is_choose_a_card_b1 = ((kind_b == int(Kind.CARD_SELECT)) & (kind_sub_b == int(CardSelectSub.CHOOSE_A_CARD))).unsqueeze(1)
            acquire_card_mask_bt = (
                is_card_bt
                & out_combat_b1
                & is_mp_b1
                & ((c_zone_bt == int(Zone.OFFER)) | ((c_zone_bt == int(Zone.CHOICE)) & is_choose_a_card_b1))
            )
            seat_ok_c = (c_seat_bt == act_seat_b1) | (c_seat_bt < 0)
            hand_mask_bt = is_card_bt & in_combat_b1 & (c_zone_bt == int(Zone.HAND)) & seat_ok_c & is_mp_b1

            # ---- 4. RELICS (teammate owned in BOTH combat & OOC; own OOC offers) ----
            is_rel_bt = tt == int(Ent.RELIC)
            r_seat_bt = tr[:, :, self._r_seat].long()
            r_zone_bt = tr[:, :, self._r_zone].long()
            r_rid_bt = tr[:, :, self._r_rid].long().clamp(0, self.relic_role_tbl.shape[0] - 1)
            r_roles_bt = self.relic_role_tbl[r_rid_bt]  # (B, T, 8)

            is_rel_ally_bt = is_rel_bt & (r_zone_bt == int(ItemZone.OWNED)) & (r_seat_bt != act_seat_b1) & (r_seat_bt >= 0) & is_mp_b1
            is_rel_ally_f = is_rel_ally_bt.float()
            ally_relic_cnt_b = is_rel_ally_f.sum(dim=1)
            ally_relic_weights_bt = (is_rel_ally_f / ally_relic_cnt_b.clamp_min(1.0).sqrt().unsqueeze(1)) * is_mp_b.unsqueeze(1)
            ally_relic_roles_b = ((is_rel_ally_f.unsqueeze(-1) * r_roles_bt).sum(dim=1) / 3.0).clamp(0.0, 2.0) * is_mp_b.unsqueeze(-1)

            seat_ok_r = (r_seat_bt == act_seat_b1) | (r_seat_bt < 0)
            offer_relic_mask_bt = is_rel_bt & out_combat_b1 & (r_zone_bt == int(ItemZone.OFFER)) & seat_ok_r & is_mp_b1

            # ---- 5. POTIONS (teammate owned in BOTH combat & OOC) ----
            is_pot_bt = tt == int(Ent.POTION)
            p_seat_bt = tr[:, :, self._p_seat].long()
            p_zone_bt = tr[:, :, self._p_zone].long()
            p_pid_bt = tr[:, :, self._p_pid].long().clamp(0, self.ally_potion_emb.num_embeddings - 1)

            is_pot_ally_bt = is_pot_bt & (p_zone_bt == int(ItemZone.OWNED)) & (p_seat_bt != act_seat_b1) & (p_seat_bt >= 0) & is_mp_b1
            is_pot_ally_f = is_pot_ally_bt.float()
            ally_pot_cnt_b = is_pot_ally_f.sum(dim=1)
            ally_pot_weights_bt = (is_pot_ally_f / ally_pot_cnt_b.clamp_min(1.0).sqrt().unsqueeze(1)) * is_mp_b.unsqueeze(1)

            # ---- 6. Vitals & branch contexts ----
            ally_vitals_b = torch.stack(
                [
                    ally_alive_b,
                    ally_hp_ratio_b,
                    ally_block_norm_b,
                    ally_gold_norm_b,
                    ally_deck_cnt_seat_b,
                    (ally_relic_cnt_b / 12.0).clamp(0.0, 2.0) * is_mp_b,
                    (ally_pot_cnt_b / 3.0).clamp(0.0, 1.5) * is_mp_b,
                ],
                dim=-1,
            )

            rem_bt = rem_floor_b.unsqueeze(1).expand(B, T)
            own_hp_bt = own_hp_ratio_b.unsqueeze(1).expand(B, T)
            ally_hp_bt = ally_hp_ratio_b.unsqueeze(1).expand(B, T)
            round_bt = round_norm_b.unsqueeze(1).expand(B, T)
            ally_alive_bt = ally_alive_b.unsqueeze(1).expand(B, T)
            ally_blk_bt = ally_block_norm_b.unsqueeze(1).expand(B, T)
            is_acq_f_bt = acquire_card_mask_bt.float()

            card_ctx_bt = torch.cat(
                [c_roles_bt, torch.stack([rem_bt, own_hp_bt, ally_hp_bt, is_acq_f_bt], dim=-1)],
                dim=-1,
            )
            relic_ctx_bt = torch.cat(
                [r_roles_bt, torch.stack([rem_bt, own_hp_bt, ally_hp_bt], dim=-1)],
                dim=-1,
            )
            hand_ctx_bt = torch.cat(
                [c_roles_bt, torch.stack([round_bt, own_hp_bt, ally_hp_bt, ally_alive_bt, ally_blk_bt], dim=-1)],
                dim=-1,
            )

            is_opt_bt = tt == int(Ent.OPTION)

        return {
            "is_mp": is_mp_b,
            "ally_char_oh": ally_char_oh,
            "ally_vitals": ally_vitals_b,
            "ally_deck_roles": ally_deck_roles_b,
            "ally_relic_roles": ally_relic_roles_b,
            "c_cid": c_cid_bt,
            "ally_deck_weights": ally_deck_weights_bt,
            "r_rid": r_rid_bt,
            "ally_relic_weights": ally_relic_weights_bt,
            "p_pid": p_pid_bt,
            "ally_pot_weights": ally_pot_weights_bt,
            "cand_mask": cand_mask_bt,
            "acquire_card_mask": acquire_card_mask_bt,
            "hand_mask": hand_mask_bt,
            "offer_relic_mask": offer_relic_mask_bt,
            "card_ctx": card_ctx_bt,
            "relic_ctx": relic_ctx_bt,
            "hand_ctx": hand_ctx_bt,
            "is_opt": is_opt_bt,
        }

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        tok_rel1: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if tok_types is None or tok_raw is None:
            full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
            full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
            tok_types = full_types[:BT]
            tok_raw = full_raw[:BT]

        f = self.extract_features(tok_types, tok_raw, T, B)
        w_dtype = self.ally_in.weight.dtype

        is_mp_b = f["is_mp"].to(w_dtype)  # (B,)
        is_mp_b1 = is_mp_b.unsqueeze(1)
        ally_char_oh = f["ally_char_oh"].to(w_dtype)  # (B, 6)

        # Learned teammate bags (O(B * T), zero (B, T, T) tensors, grads active)
        c_cid = f["c_cid"]
        r_rid = f["r_rid"]
        p_pid = f["p_pid"]
        ally_deck_bag = (
            self.ally_card_emb(c_cid) * f["ally_deck_weights"].to(w_dtype).unsqueeze(-1)
        ).sum(dim=1)
        ally_relic_bag = (
            self.ally_relic_emb(r_rid) * f["ally_relic_weights"].to(w_dtype).unsqueeze(-1)
        ).sum(dim=1)
        ally_pot_bag = (
            self.ally_potion_emb(p_pid) * f["ally_pot_weights"].to(w_dtype).unsqueeze(-1)
        ).sum(dim=1)

        # Shared teammate state (B, ALLY_STATE_DIM)
        ally_in_vec = torch.cat(
            [
                ally_char_oh,
                f["ally_vitals"].to(w_dtype),
                f["ally_deck_roles"].to(w_dtype),
                f["ally_relic_roles"].to(w_dtype),
                ally_deck_bag,
                ally_relic_bag,
                ally_pot_bag,
            ],
            dim=-1,
        )
        ally_state = F.gelu(self.ally_in(self.ally_norm(ally_in_vec)), approximate="tanh") * is_mp_b1
        d_glob_pre = (self.glob_pre_out(ally_state) * is_mp_b1).to(P_tok.dtype)
        d_glob_post = (self.glob_post_out(ally_state) * is_mp_b1).to(P_tok.dtype)
        d_cond = (self.cond_out(ally_state) * is_mp_b1).to(P_tok.dtype)

        # Out-of-combat candidate card branch
        cand_mask_f = f["cand_mask"].to(w_dtype)
        acq_mask_f = f["acquire_card_mask"].to(w_dtype)
        cand_emb = self.cand_card_emb(c_cid)
        card_in_vec = torch.cat([f["card_ctx"].to(w_dtype), cand_emb], dim=-1)
        h_card = F.gelu(self.card_in(self.card_norm(card_in_vec)), approximate="tanh")
        a_card = ally_state.unsqueeze(1).expand(B, T, ALLY_STATE_DIM)
        z_card = F.gelu(
            self.card_pair(torch.cat([h_card, a_card, h_card * a_card], dim=-1)),
            approximate="tanh",
        )
        d_card_tok = (self.card_tok_out(z_card) * cand_mask_f.unsqueeze(-1)).reshape(BT, self.d_model)

        # Out-of-combat offered relic branch
        offer_rel_mask_f = f["offer_relic_mask"].to(w_dtype)
        offer_rel_emb = self.ally_relic_emb(r_rid)
        rel_in_vec = torch.cat([f["relic_ctx"].to(w_dtype), offer_rel_emb], dim=-1)
        h_rel = F.gelu(self.relic_in(self.relic_norm(rel_in_vec)), approximate="tanh")
        a_rel = self.relic_ally_proj(ally_state).unsqueeze(1).expand(B, T, ALLY_RELIC_HIDDEN)
        z_rel = F.gelu(
            self.relic_pair(torch.cat([h_rel, a_rel, h_rel * a_rel], dim=-1)),
            approximate="tanh",
        )
        d_rel_tok = (self.relic_tok_out(z_rel) * offer_rel_mask_f.unsqueeze(-1)).reshape(BT, self.d_model)

        # In-combat acting hand branch
        hand_mask_f = f["hand_mask"].to(w_dtype)
        hand_in_vec = torch.cat([f["hand_ctx"].to(w_dtype), cand_emb], dim=-1)
        h_hand = F.gelu(self.hand_in(self.hand_norm(hand_in_vec)), approximate="tanh")
        a_hand = self.hand_ally_proj(ally_state).unsqueeze(1).expand(B, T, ALLY_HAND_HIDDEN)
        z_hand = F.gelu(
            self.hand_pair(torch.cat([h_hand, a_hand, h_hand * a_hand], dim=-1)),
            approximate="tanh",
        )
        d_hand_tok = (self.hand_tok_out(z_hand) * hand_mask_f.unsqueeze(-1)).reshape(BT, self.d_model)

        P_tok_out = P_tok + (d_card_tok + d_rel_tok + d_hand_tok).to(P_tok.dtype)

        # Direct Card/Relic x Teammate-Class logit shortcuts + MLP logit heads (fp32, bounded via 2*tanh)
        ally_char_fp32 = f["ally_char_oh"].float()  # (B, 6)
        card_tbl_raw = (self.card_ally_class_logit[c_cid].float() * ally_char_fp32.unsqueeze(1)).sum(dim=-1)
        card_mlp_raw = self.card_logit_out(z_card).squeeze(-1).float()
        card_logit_bt = 2.0 * torch.tanh(card_tbl_raw + card_mlp_raw) * f["acquire_card_mask"].float()

        rel_tbl_raw = (self.relic_ally_class_logit[r_rid].float() * ally_char_fp32.unsqueeze(1)).sum(dim=-1)
        rel_mlp_raw = self.relic_logit_out(z_rel).squeeze(-1).float()
        rel_logit_bt = 2.0 * torch.tanh(rel_tbl_raw + rel_mlp_raw) * f["offer_relic_mask"].float()

        ally_logit_tok = (card_logit_bt + rel_logit_bt).reshape(BT)

        # Propagate offered card/relic logit deltas to Ent.OPTION tokens (SHOP_ENTRY, REWARD_ITEM, TREASURE_RELIC, EVENT)
        # Never modifies CARD_REMOVAL (whose ref_table/ref_row is -1 -> rel1 >= BT).
        opt_ref = tok_rel1.clamp(0, BT - 1)
        is_opt_ref = f["is_opt"].reshape(BT) & (tok_rel1 < BT)
        ally_logit_tok = ally_logit_tok + torch.where(
            is_opt_ref,
            ally_logit_tok[opt_ref],
            ally_logit_tok.new_zeros(()),
        )

        return P_tok_out, d_glob_pre, d_glob_post, d_cond, ally_logit_tok
