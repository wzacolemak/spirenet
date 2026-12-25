"""Zero-initialized pure-Python Synergy x Relic x Speculative Option Value module (``model.synergy_draft_v1``).

Pure-Python, 100% public-information out-of-combat residual module (ZERO Host/Wire/Tokenizer changes,
strictly ``0.0`` during combat, exact ``0.0`` Step-0 forward parity via bias-free zero-initialized output
projections) addressing three macro drafting blind spots:

1. **Card Branch (20 -> 48 -> ``d_model``, out-of-combat ``Zone.OFFER`` / ``Zone.CHOICE`` ``Ent.CARD``)**:
   - Bilateral Enabler x Payoff synergy across Shiv, Discard, and Poison axes (including owned relics).
   - Speculative early-game Option Value: ``scarcity_core * is_first_copy * rem_floor_frac * safety_headroom * pool_prior * (1 - choker)``.
   - Act 1 low-HP risk guard, Velvet Choker anti-synergy warning, dominant-axis focus match, cross-axis
     Poison-vs-Shiv tension, diminishing-returns copy count, and 2P teammate public attack/relic synergy.

2. **Relic Branch (12 -> 32 -> ``d_model``, out-of-combat ``ItemZone.OFFER`` ``Ent.RELIC``)**:
   - Offered synergy relics crossed with current deck density across Shiv, Discard, and Poison.
   - Early-game speculative Option Value for core multi-attack/Shiv/Discard/Poison relics.
   - Explicit ``VELVET_CHOKER`` anti-synergy warning scaled by Shiv/Discard deck density.

3. **Global Branch (8 -> 32 -> ``d_model``, out-of-combat ``Ent.GLOBAL``)**:
   - Summarizes deck axis balance, owned synergy relic strength, Velvet Choker status, remaining floor
     horizon, safety headroom, and 2P ally synergy directly into the Critic Value Head and trunk.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python loops
over ``B``/``T``), safe for CUDA ``GraphRunner`` and ``bf16``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import CardCol, G, ItemZone, RelicCol, SeatCol, Zone
from .tokenize import Ent, TokenLayout
from .vocab import Catalog

SYNERGY_DRAFT_V1_INIT_SEED = 0x53594E44  # "SYND"
SYN_CARD_DIM = 20
SYN_CARD_HIDDEN = 48
SYN_RELIC_DIM = 12
SYN_RELIC_HIDDEN = 32
SYN_GLOB_DIM = 8
SYN_GLOB_HIDDEN = 32

_SHIV_ENABLERS: frozenset[str] = frozenset({
    "BLADE_DANCE", "CLOAK_AND_DAGGER", "LEADING_STRIKE", "UP_MY_SLEEVE",
    "HIDDEN_DAGGERS", "BLADE_OF_INK", "BLADE_SYMPHONY", "INFINITE_BLADES",
    "STORM_OF_STEEL", "FAN_OF_KNIVES", "SLICE", "DAGGER_SPRAY",
})
_SHIV_PAYOFFS: frozenset[str] = frozenset({
    "ACCURACY", "PHANTOM_BLADES", "FAN_OF_KNIVES", "KNIFE_TRAP",
    "AFTERIMAGE", "FINISHER", "STRANGLE", "SERPENT_FORM", "PANACHE",
})
_DISC_ENABLERS: frozenset[str] = frozenset({
    "ACROBATICS", "CALCULATED_GAMBLE", "DAGGER_THROW", "PREPARED",
    "TOOLS_OF_THE_TRADE", "HIDDEN_DAGGERS", "STORM_OF_STEEL",
    "SHADOW_STEP", "WELL_LAID_PLANS",
})
_DISC_PAYOFFS: frozenset[str] = frozenset({
    "TACTICIAN", "REFLEX", "SNEAKY", "UNTOUCHABLE", "ABRASIVE",
    "FLICK_FLACK", "HAND_TRICK", "MASTER_PLANNER", "MEMENTO_MORI", "RICOCHET",
})
_POIS_ENABLERS: frozenset[str] = frozenset({
    "DEADLY_POISON", "POISONED_STAB", "NOXIOUS_FUMES", "BOUNCING_FLASK",
    "CORROSIVE_WAVE", "BUBBLE_BUBBLE", "HAZE", "SNAKEBITE", "ENVENOM", "CONCOCT",
})
_POIS_PAYOFFS: frozenset[str] = frozenset({
    "ACCELERANT", "OUTBREAK", "MIRAGE", "CORROSIVE_WAVE", "NOXIOUS_FUMES",
})
_COOP_CARDS: frozenset[str] = frozenset({
    "BLADE_SYMPHONY", "FLANKING", "CONCOCT", "SNEAKY",
})

_RELIC_SHIV_ALL: frozenset[str] = frozenset({
    "NINJA_SCROLL", "HELICAL_DART", "KUNAI", "SHURIKEN", "ORNAMENTAL_FAN",
    "KUSARIGAMA", "NUNCHAKU", "PEN_NIB", "JOSS_PAPER", "IRON_CLUB",
    "DAUGHTER_OF_THE_WIND",
})
_RELIC_SHIV_CORE: frozenset[str] = frozenset({
    "NINJA_SCROLL", "HELICAL_DART", "KUNAI", "SHURIKEN", "ORNAMENTAL_FAN", "KUSARIGAMA",
})
_RELIC_DISC: frozenset[str] = frozenset({"TINGSHA", "TOUGH_BANDAGES"})
_RELIC_POIS: frozenset[str] = frozenset({"SNECKO_SKULL", "TWISTED_FUNNEL"})
_RELIC_ANTI_MULTI: frozenset[str] = frozenset({"VELVET_CHOKER"})

# Card table columns (n_card_rows, 12)
_C_SHIV_EN = 0
_C_SHIV_PAY = 1
_C_DISC_EN = 2
_C_DISC_PAY = 3
_C_POIS_EN = 4
_C_POIS_PAY = 5
_C_RARITY_KEY = 6
_C_IS_POWER = 7
_C_IS_ATTACK = 8
_C_IS_BLOCK = 9
_C_IS_COOP = 10
_C_POOL_PRIOR = 11
_C_COLS = 12

# Relic table columns (n_relic_rows, 6)
_R_SHIV_ALL = 0
_R_SHIV_CORE = 1
_R_DISC = 2
_R_POIS = 3
_R_ANTI_MULTI = 4
_R_ANY_SYN = 5
_R_COLS = 6


def build_synergy_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    tbl = np.zeros((n_card_rows, _C_COLS), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    if "card" not in vocab.categories:
        return tbl
    c_idx = vocab["card"].index

    def _cid(name: str) -> int:
        v = c_idx.get(name, 0)
        return int(v) if 0 < v < n_card_rows else 0

    for names, col in (
        (_SHIV_ENABLERS, _C_SHIV_EN),
        (_SHIV_PAYOFFS, _C_SHIV_PAY),
        (_DISC_ENABLERS, _C_DISC_EN),
        (_DISC_PAYOFFS, _C_DISC_PAY),
        (_POIS_ENABLERS, _C_POIS_EN),
        (_POIS_PAYOFFS, _C_POIS_PAY),
        (_COOP_CARDS, _C_IS_COOP),
    ):
        for nm in names:
            cid = _cid(nm)
            if cid:
                tbl[cid, col] = 1.0

    # Catalog-derived attributes & Common/Uncommon enabler pool completion priors
    axis_cu_counts = [0, 0, 0]  # shiv, disc, pois
    axis_sets = (_SHIV_ENABLERS, _DISC_ENABLERS, _POIS_ENABLERS)
    for cid in catalog.entries.get("card", ()):
        if cid <= 0 or cid >= n_card_rows:
            continue
        rec = catalog.entry("card", cid, 0)
        if not rec:
            continue
        rarity = str(rec.get("rarity") or "")
        if rarity == "Rare":
            tbl[cid, _C_RARITY_KEY] = 1.0
        elif rarity == "Uncommon":
            tbl[cid, _C_RARITY_KEY] = 0.6
        ctype = str(rec.get("type") or "")
        if ctype == "Power":
            tbl[cid, _C_IS_POWER] = 1.0
        elif ctype == "Attack":
            tbl[cid, _C_IS_ATTACK] = 1.0
        if rec.get("gains_block"):
            tbl[cid, _C_IS_BLOCK] = 1.0
        if rarity in ("Common", "Uncommon"):
            nm = vocab["card"].entries[cid] if cid < len(vocab["card"].entries) else ""
            for i, eset in enumerate(axis_sets):
                if nm in eset:
                    axis_cu_counts[i] += 1

    priors = [min(1.0, cnt / 8.0) for cnt in axis_cu_counts]
    for cid in range(1, n_card_rows):
        p = 0.0
        if tbl[cid, _C_SHIV_PAY] > 0.5:
            p = max(p, priors[0])
        if tbl[cid, _C_DISC_PAY] > 0.5:
            p = max(p, priors[1])
        if tbl[cid, _C_POIS_PAY] > 0.5:
            p = max(p, priors[2])
        if p == 0.0 and tbl[cid, _C_RARITY_KEY] >= 0.6 and tbl[cid, _C_IS_POWER] > 0.5:
            p = 0.5
        tbl[cid, _C_POOL_PRIOR] = p

    return tbl


def build_synergy_relic_table(catalog: Catalog | None, n_relic_rows: int) -> np.ndarray:
    tbl = np.zeros((n_relic_rows, _R_COLS), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    if "relic" not in vocab.categories:
        return tbl
    r_idx = vocab["relic"].index

    def _rid(name: str) -> int:
        v = r_idx.get(name, 0)
        return int(v) if 0 < v < n_relic_rows else 0

    for names, col in (
        (_RELIC_SHIV_ALL, _R_SHIV_ALL),
        (_RELIC_SHIV_CORE, _R_SHIV_CORE),
        (_RELIC_DISC, _R_DISC),
        (_RELIC_POIS, _R_POIS),
        (_RELIC_ANTI_MULTI, _R_ANTI_MULTI),
    ):
        for nm in names:
            rid = _rid(nm)
            if rid:
                tbl[rid, col] = 1.0

    tbl[:, _R_ANY_SYN] = np.maximum.reduce([
        tbl[:, _R_SHIV_ALL],
        tbl[:, _R_SHIV_CORE],
        tbl[:, _R_DISC],
        tbl[:, _R_POIS],
    ])
    return tbl


class SynergyDraftV1Module(nn.Module):
    """Zero-initialized 3-branch out-of-combat synergy, relic, and speculative option-value module."""

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

        self._g_floor = layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_n_seats = layout.slot(Ent.GLOBAL, G.N_SEATS)

        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)

        self._s_idx = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._s_hp = layout.slot(Ent.SEAT, SeatCol.HP)
        self._s_max_hp = layout.slot(Ent.SEAT, SeatCol.MAX_HP)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_count = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_cid = layout.slot(Ent.CARD, CardCol.CARD_ID)

        self._r_seat = layout.slot(Ent.RELIC, RelicCol.SEAT)
        self._r_zone = layout.slot(Ent.RELIC, RelicCol.ZONE)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)

        n_card_rows = max(int(layout.regions["card"][1]), 1)
        n_relic_rows = max(int(layout.regions["relic"][1]), 1)
        self.register_buffer("card_syn_tbl", torch.from_numpy(build_synergy_card_table(catalog, n_card_rows)), persistent=False)
        self.register_buffer("relic_syn_tbl", torch.from_numpy(build_synergy_relic_table(catalog, n_relic_rows)), persistent=False)

        self.card_norm = nn.LayerNorm(SYN_CARD_DIM, elementwise_affine=False)
        self.card_in = nn.Linear(SYN_CARD_DIM, SYN_CARD_HIDDEN)
        self.card_out = nn.Linear(SYN_CARD_HIDDEN, d_model, bias=False)

        self.relic_norm = nn.LayerNorm(SYN_RELIC_DIM, elementwise_affine=False)
        self.relic_in = nn.Linear(SYN_RELIC_DIM, SYN_RELIC_HIDDEN)
        self.relic_out = nn.Linear(SYN_RELIC_HIDDEN, d_model, bias=False)

        self.glob_norm = nn.LayerNorm(SYN_GLOB_DIM, elementwise_affine=False)
        self.glob_in = nn.Linear(SYN_GLOB_DIM, SYN_GLOB_HIDDEN)
        self.glob_out = nn.Linear(SYN_GLOB_HIDDEN, d_model, bias=False)

        self.reset_deterministic(0.02)

    def reset_deterministic(self, init_std: float) -> None:
        g = torch.Generator(device="cpu").manual_seed(SYNERGY_DRAFT_V1_INIT_SEED)
        for lin_in, lin_out in (
            (self.card_in, self.card_out),
            (self.relic_in, self.relic_out),
            (self.glob_in, self.glob_out),
        ):
            w = torch.empty(lin_in.weight.shape, dtype=torch.float32).normal_(0.0, init_std, generator=g)
            with torch.no_grad():
                lin_in.weight.copy_(w.to(lin_in.weight.dtype))
                if lin_in.bias is not None:
                    lin_in.bias.zero_()
                lin_out.weight.zero_()

    def extract_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        T: int,
        BT: int,
        B: int,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)

            # ---- 1. GLOBAL / DECISION / SEAT ----
            is_glob_bt = tt == int(Ent.GLOBAL)
            in_combat_b = torch.where(is_glob_bt, tr[:, :, self._g_in_combat].long(), 0).sum(dim=1) > 0
            out_combat_b = ~in_combat_b
            out_combat_b1 = out_combat_b.unsqueeze(1)
            out_combat_f = out_combat_b.float()

            floor_b = torch.where(is_glob_bt, tr[:, :, self._g_floor].float().clamp_min(0.0), 0.0).sum(dim=1)
            n_seats_b = torch.where(is_glob_bt, tr[:, :, self._g_n_seats].long().clamp_min(1), 0).sum(dim=1).clamp_min(1)
            is_mp_b = (n_seats_b > 1).float()
            rem_floor_b = (1.0 - floor_b / 50.0).clamp(0.0, 1.0)
            act1_early_b = (floor_b <= 17.5).float()

            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)

            is_act_seat_bt = (tt == int(Ent.SEAT)) & (tr[:, :, self._s_idx].long() == act_seat_b1)
            act_hp_b = torch.where(is_act_seat_bt, tr[:, :, self._s_hp].float().clamp_min(0.0), 0.0).sum(dim=1)
            act_max_hp_b = torch.where(is_act_seat_bt, tr[:, :, self._s_max_hp].float().clamp_min(1.0), 0.0).sum(dim=1).clamp_min(1.0)
            hp_ratio_b = (act_hp_b / act_max_hp_b).clamp(0.0, 1.0)

            # ---- 2. CARDS (own deck + 2P ally public deck) ----
            is_card_bt = tt == int(Ent.CARD)
            c_zone_bt = tr[:, :, self._c_zone].long()
            c_seat_bt = tr[:, :, self._c_seat].long()
            c_cnt_bt = tr[:, :, self._c_count].float().clamp_min(1.0)
            c_cid_bt = tr[:, :, self._c_cid].long().clamp(0, self.card_syn_tbl.shape[0] - 1)
            cm = self.card_syn_tbl[c_cid_bt]  # (B, T, 12)

            seat_ok_c = (c_seat_bt == act_seat_b1) | (c_seat_bt < 0)
            is_deck_own_bt = is_card_bt & (c_zone_bt == int(Zone.DECK)) & seat_ok_c & out_combat_b1
            own_cnt_f = torch.where(is_deck_own_bt, c_cnt_bt, 0.0)

            own_shiv_en_b = (own_cnt_f * cm[:, :, _C_SHIV_EN]).sum(dim=1)
            own_shiv_pay_b = (own_cnt_f * cm[:, :, _C_SHIV_PAY]).sum(dim=1)
            own_disc_en_b = (own_cnt_f * cm[:, :, _C_DISC_EN]).sum(dim=1)
            own_disc_pay_b = (own_cnt_f * cm[:, :, _C_DISC_PAY]).sum(dim=1)
            own_pois_en_b = (own_cnt_f * cm[:, :, _C_POIS_EN]).sum(dim=1)
            own_pois_pay_b = (own_cnt_f * cm[:, :, _C_POIS_PAY]).sum(dim=1)
            own_attacks_b = (own_cnt_f * cm[:, :, _C_IS_ATTACK]).sum(dim=1)
            own_blocks_b = (own_cnt_f * cm[:, :, _C_IS_BLOCK]).sum(dim=1)

            safety_headroom_b = (
                hp_ratio_b * 0.60
                + (own_attacks_b / 6.0).clamp(0.0, 1.0) * 0.25
                + (own_blocks_b / 6.0).clamp(0.0, 1.0) * 0.15
            ).clamp(0.0, 1.0)

            is_deck_ally_bt = (
                is_card_bt
                & (c_zone_bt == int(Zone.DECK))
                & (c_seat_bt != act_seat_b1)
                & (c_seat_bt >= 0)
                & (n_seats_b.unsqueeze(1) > 1)
                & out_combat_b1
            )
            ally_cnt_f = torch.where(is_deck_ally_bt, c_cnt_bt, 0.0)
            ally_deck_sz_b = ally_cnt_f.sum(dim=1).clamp_min(1.0)
            ally_atk_ratio_b = ((ally_cnt_f * cm[:, :, _C_IS_ATTACK]).sum(dim=1) / ally_deck_sz_b).clamp(0.0, 1.0) * is_mp_b

            # ---- 3. RELICS (own owned + 2P ally owned + offered) ----
            is_rel_bt = tt == int(Ent.RELIC)
            r_seat_bt = tr[:, :, self._r_seat].long()
            r_zone_bt = tr[:, :, self._r_zone].long()
            r_rid_bt = tr[:, :, self._r_rid].long().clamp(0, self.relic_syn_tbl.shape[0] - 1)
            rm = self.relic_syn_tbl[r_rid_bt]  # (B, T, 6)

            seat_ok_r = (r_seat_bt == act_seat_b1) | (r_seat_bt < 0)
            is_rel_own_f = (is_rel_bt & (r_zone_bt == int(ItemZone.OWNED)) & seat_ok_r & out_combat_b1).float()
            own_rel_shiv_b = (is_rel_own_f * rm[:, :, _R_SHIV_ALL]).sum(dim=1)
            own_rel_shiv_core_b = (is_rel_own_f * rm[:, :, _R_SHIV_CORE]).sum(dim=1)
            own_rel_disc_b = (is_rel_own_f * rm[:, :, _R_DISC]).sum(dim=1)
            own_rel_pois_b = (is_rel_own_f * rm[:, :, _R_POIS]).sum(dim=1)
            own_rel_choker_b = (is_rel_own_f * rm[:, :, _R_ANTI_MULTI]).sum(dim=1).clamp(0.0, 1.0)

            is_rel_ally_f = (
                is_rel_bt
                & (r_zone_bt == int(ItemZone.OWNED))
                & (r_seat_bt != act_seat_b1)
                & (r_seat_bt >= 0)
                & (n_seats_b.unsqueeze(1) > 1)
                & out_combat_b1
            ).float()
            ally_rel_shiv_b = (is_rel_ally_f * rm[:, :, _R_SHIV_ALL]).sum(dim=1) * is_mp_b

            # Axis strength summaries (for dominant focus & cross-axis tension)
            shiv_str_b = own_shiv_en_b + own_shiv_pay_b + 1.5 * own_rel_shiv_b
            disc_str_b = own_disc_en_b + own_disc_pay_b + 1.5 * own_rel_disc_b
            pois_str_b = own_pois_en_b + own_pois_pay_b + 1.5 * own_rel_pois_b
            dom_shiv_b = ((shiv_str_b >= 0.5) & (shiv_str_b >= disc_str_b) & (shiv_str_b >= pois_str_b)).float()
            dom_disc_b = ((disc_str_b >= 0.5) & (disc_str_b > shiv_str_b) & (disc_str_b >= pois_str_b)).float()
            dom_pois_b = ((pois_str_b >= 0.5) & (pois_str_b > shiv_str_b) & (pois_str_b > disc_str_b)).float()

            # ---- 4. Branch 1: Out-of-Combat Candidate CARDS (20 dims) ----
            is_cand_ooc_bt = (
                is_card_bt
                & out_combat_b1
                & ((c_zone_bt == int(Zone.OFFER)) | (c_zone_bt == int(Zone.CHOICE)))
            )
            match_deck = (
                (c_cid_bt.unsqueeze(2) == c_cid_bt.unsqueeze(1))
                & (c_cid_bt.unsqueeze(2) > 0)
                & is_deck_own_bt.unsqueeze(1)
                & is_cand_ooc_bt.unsqueeze(2)
            )
            copies_owned_bt = (match_deck.float() * c_cnt_bt.unsqueeze(1)).sum(dim=2)
            is_first_copy_bt = (copies_owned_bt < 0.5).float()

            c_shiv_en = cm[:, :, _C_SHIV_EN]
            c_shiv_pay = cm[:, :, _C_SHIV_PAY]
            c_disc_en = cm[:, :, _C_DISC_EN]
            c_disc_pay = cm[:, :, _C_DISC_PAY]
            c_pois_en = cm[:, :, _C_POIS_EN]
            c_pois_pay = cm[:, :, _C_POIS_PAY]
            c_rarity_key = cm[:, :, _C_RARITY_KEY]
            c_is_power = cm[:, :, _C_IS_POWER]
            c_is_attack = cm[:, :, _C_IS_ATTACK]
            c_is_coop = cm[:, :, _C_IS_COOP]
            c_pool_prior = cm[:, :, _C_POOL_PRIOR]

            is_shiv_any = ((c_shiv_en + c_shiv_pay) > 0.5).float()
            is_disc_any = ((c_disc_en + c_disc_pay) > 0.5).float()
            is_pois_any = ((c_pois_en + c_pois_pay) > 0.5).float()
            spec_core_bt = (
                (c_shiv_pay > 0.5)
                | (c_disc_pay > 0.5)
                | ((c_rarity_key >= 0.6) & (c_is_power > 0.5))
            ).float()

            rem_b1 = rem_floor_b.unsqueeze(1)
            hp_b1 = hp_ratio_b.unsqueeze(1)
            safe_b1 = safety_headroom_b.unsqueeze(1)
            early_b1 = act1_early_b.unsqueeze(1)
            chok_b1 = own_rel_choker_b.unsqueeze(1)

            f_c0 = c_shiv_en * ((own_shiv_pay_b + own_rel_shiv_b).unsqueeze(1) / 2.0).clamp(0.0, 2.5)
            f_c1 = c_shiv_pay * ((own_shiv_en_b + 0.5 * own_rel_shiv_b).unsqueeze(1) / 3.0).clamp(0.0, 2.5)
            f_c2 = c_disc_en * ((own_disc_pay_b + own_rel_disc_b).unsqueeze(1) / 2.0).clamp(0.0, 2.5)
            f_c3 = c_disc_pay * ((own_disc_en_b + 0.5 * own_rel_disc_b).unsqueeze(1) / 3.0).clamp(0.0, 2.5)
            f_c4 = c_pois_en * ((own_pois_pay_b + own_rel_pois_b).unsqueeze(1) / 2.0).clamp(0.0, 2.5)
            f_c5 = c_pois_pay * ((own_pois_en_b + 0.5 * own_rel_pois_b).unsqueeze(1) / 3.0).clamp(0.0, 2.5)
            f_c6 = spec_core_bt * is_first_copy_bt * rem_b1 * safe_b1 * c_pool_prior * (1.0 - chok_b1)
            f_c7 = spec_core_bt * is_first_copy_bt * rem_b1 * c_pool_prior
            f_c8 = spec_core_bt * early_b1 * (1.0 - hp_b1).clamp(0.0, 1.0)
            f_c9 = ((c_shiv_en > 0.5) | (c_is_attack > 0.5)).float() * (own_rel_shiv_core_b.unsqueeze(1).clamp(0.0, 3.0) / 2.0)
            f_c10 = ((c_shiv_en > 0.5) | (c_is_attack > 0.5)).float() * (own_rel_shiv_b.unsqueeze(1).clamp(0.0, 4.0) / 3.0)
            f_c11 = is_shiv_any * chok_b1
            f_c12 = is_shiv_any * dom_shiv_b.unsqueeze(1) + is_disc_any * dom_disc_b.unsqueeze(1) + is_pois_any * dom_pois_b.unsqueeze(1)
            f_c13 = (
                is_shiv_any * (1.0 - is_pois_any) * (pois_str_b.unsqueeze(1) >= 2.0).float()
                + is_pois_any * (1.0 - is_shiv_any) * (shiv_str_b.unsqueeze(1) >= 2.0).float()
            )
            f_c14 = (copies_owned_bt / 3.0).clamp(0.0, 2.0)
            f_c15 = is_first_copy_bt
            f_c16 = c_is_coop * is_mp_b.unsqueeze(1)
            f_c17 = ((c_is_coop > 0.5) | (c_shiv_en > 0.5)).float() * (
                (ally_atk_ratio_b + 0.5 * ally_rel_shiv_b.clamp(0.0, 2.0)).unsqueeze(1)
            ) * is_mp_b.unsqueeze(1)
            f_c18 = rem_b1.expand(B, T)
            f_c19 = hp_b1.expand(B, T)

            card_feats_bt = torch.stack(
                [
                    f_c0, f_c1, f_c2, f_c3, f_c4, f_c5, f_c6, f_c7, f_c8, f_c9,
                    f_c10, f_c11, f_c12, f_c13, f_c14, f_c15, f_c16, f_c17, f_c18, f_c19,
                ],
                dim=-1,
            ) * is_cand_ooc_bt.float().unsqueeze(-1)
            card_mask = is_cand_ooc_bt.reshape(BT).to(dtype)
            card_feats = card_feats_bt.reshape(BT, SYN_CARD_DIM).to(dtype)

            # ---- 5. Branch 2: Out-of-Combat Offered RELICS (12 dims) ----
            is_rel_offer_bt = is_rel_bt & (r_zone_bt == int(ItemZone.OFFER)) & seat_ok_r & out_combat_b1
            r_shiv_all = rm[:, :, _R_SHIV_ALL]
            r_shiv_core = rm[:, :, _R_SHIV_CORE]
            r_disc = rm[:, :, _R_DISC]
            r_pois = rm[:, :, _R_POIS]
            r_anti = rm[:, :, _R_ANTI_MULTI]
            r_any = rm[:, :, _R_ANY_SYN]

            relic_feats_bt = torch.stack(
                [
                    r_shiv_all * (own_shiv_en_b.unsqueeze(1) / 3.0).clamp(0.0, 2.5),
                    r_shiv_core * (own_shiv_en_b.unsqueeze(1) / 3.0).clamp(0.0, 2.5),
                    r_shiv_all * (own_attacks_b.unsqueeze(1) / 6.0).clamp(0.0, 2.0),
                    r_disc * (own_disc_en_b.unsqueeze(1) / 3.0).clamp(0.0, 2.5),
                    r_pois * (own_pois_en_b.unsqueeze(1) / 3.0).clamp(0.0, 2.5),
                    r_shiv_core * rem_b1,
                    r_shiv_all * rem_b1,
                    r_disc * rem_b1,
                    r_pois * rem_b1,
                    r_anti * (0.5 + ((own_shiv_en_b + own_disc_en_b).unsqueeze(1) / 2.0).clamp(0.0, 2.5)),
                    r_any * rem_b1,
                    r_any * hp_b1,
                ],
                dim=-1,
            ) * is_rel_offer_bt.float().unsqueeze(-1)
            relic_mask = (is_rel_offer_bt & (relic_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            relic_feats = relic_feats_bt.reshape(BT, SYN_RELIC_DIM).to(dtype)

            # ---- 6. Branch 3: Out-of-Combat GLOBAL (8 dims) ----
            is_glob_ooc_bt = is_glob_bt & out_combat_b1
            glob_feats_b = torch.stack(
                [
                    (shiv_str_b / 4.0).clamp(0.0, 2.5),
                    (disc_str_b / 4.0).clamp(0.0, 2.5),
                    (pois_str_b / 4.0).clamp(0.0, 2.5),
                    ((own_rel_shiv_b + own_rel_disc_b + own_rel_pois_b) / 3.0).clamp(0.0, 2.5),
                    own_rel_choker_b,
                    rem_floor_b,
                    safety_headroom_b,
                    (ally_atk_ratio_b + 0.5 * ally_rel_shiv_b.clamp(0.0, 2.0)) * is_mp_b,
                ],
                dim=-1,
            ) * out_combat_f.unsqueeze(-1)
            glob_feats_bt = glob_feats_b.unsqueeze(1).expand(B, T, SYN_GLOB_DIM) * is_glob_ooc_bt.float().unsqueeze(-1)
            glob_mask = is_glob_ooc_bt.reshape(BT).to(dtype)
            glob_feats = glob_feats_bt.reshape(BT, SYN_GLOB_DIM).to(dtype)

        return card_feats, card_mask, relic_feats, relic_mask, glob_feats, glob_mask

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        if pre_feats is None:
            if tok_types is None or tok_raw is None:
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types = full_types[:BT]
                tok_raw = full_raw[:BT]
            card_feats, card_mask, relic_feats, relic_mask, glob_feats, glob_mask = self.extract_features(
                tok_types, tok_raw, T, BT, B, P_tok.dtype
            )
        else:
            card_feats, card_mask, relic_feats, relic_mask, glob_feats, glob_mask = pre_feats

        h_card = F.gelu(self.card_in(self.card_norm(card_feats)), approximate="tanh")
        d_card = self.card_out(h_card) * card_mask.unsqueeze(1)

        h_relic = F.gelu(self.relic_in(self.relic_norm(relic_feats)), approximate="tanh")
        d_relic = self.relic_out(h_relic) * relic_mask.unsqueeze(1)

        h_glob = F.gelu(self.glob_in(self.glob_norm(glob_feats)), approximate="tanh")
        d_glob = self.glob_out(h_glob) * glob_mask.unsqueeze(1)

        return P_tok + (d_card + d_relic + d_glob).to(P_tok.dtype)
