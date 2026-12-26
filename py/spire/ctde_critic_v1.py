"""Zero-initialized 2P CTDE Privileged Critic (``model.ctde_critic_v1`` / ``ppo.ctde_critic``).

Centralized Training, Decentralized Execution (CTDE) for 2P async-race training:
- During training only, ``Actor`` caches the frozen teammate's latest pre-action
  ``ViewMode.SEAT`` frame (private hand/draw/discard, energy, ``TURN``/``FOE`` solver truth,
  and neural value/entropy) inside ``PartnerPrivSnapshot``.
- ``SpireNet.forward(batch)`` NEVER reads ``priv_ally`` and NEVER calls ``ctde_critic_v1``
  (zero inference leakage; teammates need zero mod in real multiplayer).
- ``CtdeCriticV1Module.forward`` detaches both ``g_trunk`` and ``pub_val_logits`` so its
  HL-Gauss loss produces zero gradient on the trunk, embeddings, policy, or public value head.
- ``delta_out`` is bias-free and zero-initialized, and gated by ``has_priv = (priv_ally[:, 0] > 0.5)``,
  guaranteeing exact ``0.0`` Step-0 parity and exact ``V_ctde == V_pub`` on 1P solo frames.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .proto import Frame
from .schema import (
    ActionCol,
    CardCol,
    CostFlag,
    FoeCol,
    FoeFlag,
    G,
    HandFlag,
    SeatCol,
    Table,
    TurnCol,
    TurnFlag,
    Verb,
    Zone,
)

CTDE_ALLY_DIM = 32
CTDE_HIDDEN = 256
CTDE_INIT_SEED = 0x43544445  # "CTDE"
_KW_BIT_UNPLAYABLE = 1 << 3


def _symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


@dataclass(frozen=True)
class CtdeCriticPPOConfig:
    """``ppo.ctde_critic`` configuration (serialized only when enabled)."""

    vf_coef: float = 0.5
    lr_mult: float = 10.0
    warmup_updates: int = 20
    ramp_updates: int = 30
    max_beta: float = 0.75
    ev_guard_margin: float = 0.02
    distill_public_value: bool = True

    def __post_init__(self) -> None:
        assert math.isfinite(self.vf_coef) and self.vf_coef >= 0.0, f"ctde_critic.vf_coef={self.vf_coef!r}"
        assert math.isfinite(self.lr_mult) and self.lr_mult > 0.0, f"ctde_critic.lr_mult={self.lr_mult!r}"
        assert (
            isinstance(self.warmup_updates, int)
            and not isinstance(self.warmup_updates, bool)
            and self.warmup_updates >= 0
        ), f"ctde_critic.warmup_updates={self.warmup_updates!r}"
        assert (
            isinstance(self.ramp_updates, int)
            and not isinstance(self.ramp_updates, bool)
            and self.ramp_updates >= 1
        ), f"ctde_critic.ramp_updates={self.ramp_updates!r}"
        assert math.isfinite(self.max_beta) and 0.0 <= self.max_beta <= 1.0, f"ctde_critic.max_beta={self.max_beta!r}"
        assert math.isfinite(self.ev_guard_margin) and self.ev_guard_margin >= 0.0, (
            f"ctde_critic.ev_guard_margin={self.ev_guard_margin!r}"
        )
        assert isinstance(self.distill_public_value, bool), (
            f"ctde_critic.distill_public_value={self.distill_public_value!r}"
        )

    def beta_for_elapsed(self, elapsed: int) -> float:
        """Scheduled advantage blend coefficient ``beta`` after ``elapsed`` CTDE updates."""
        if elapsed < self.warmup_updates:
            return 0.0
        frac = min(1.0, float(elapsed - self.warmup_updates + 1) / float(self.ramp_updates))
        return float(self.max_beta * frac)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PartnerPrivSnapshot:
    """Latest pre-action teammate snapshot cached inside ``Actor`` during training only."""

    vec32_base: np.ndarray  # (32,) float32
    step_id: int
    floor: int
    in_combat: bool
    turn_number: int
    partner_v: float | None


def _find_seat_row(frame: Frame, seat_id: int) -> tuple[int, np.ndarray | None]:
    seats = frame.table(Table.SEATS)
    if seats.shape[0] == 0:
        return -1, None
    for idx in range(seats.shape[0]):
        if int(seats[idx, SeatCol.SEAT]) == seat_id:
            return idx, seats[idx]
    return 0, seats[0]


def extract_partner_priv_snapshot(
    frame: Frame,
    partner_meta: Mapping[str, float],
    chosen_action: int,
    *,
    prev_v: float | None = None,
) -> PartnerPrivSnapshot:
    """Extract a 32-dim private summary strictly from the partner's own ``ViewMode.SEAT`` frame."""
    vec = np.zeros(CTDE_ALLY_DIM, dtype=np.float32)
    in_combat = bool(int(frame.glob[G.IN_COMBAT]) > 0)
    floor = int(frame.glob[G.TOTAL_FLOOR])
    act_seat = int(frame.gvals[G.ACTING_SEAT])
    seat_idx, seat_row = _find_seat_row(frame, act_seat)
    turn_number = int(seat_row[SeatCol.TURN_NUMBER]) if (in_combat and seat_row is not None) else 0

    vec[0] = 1.0  # has_snap
    vec[1] = 1.0 if in_combat else 0.0
    # vec[2..4] = same_combat, same_turn, snap_freshness (populated at main-seat read time)

    has_net = float(partner_meta.get("has_net", 0.0)) > 0.5
    if has_net:
        pv = float(partner_meta.get("value", 0.0))
        pwin = float(partner_meta.get("pwin", 0.5))
        floors = float(partner_meta.get("floors", 0.0))
        hp_pred = float(partner_meta.get("hp_pred", 0.0))
        dv = (pv - float(prev_v)) if prev_v is not None else 0.0
        norm_ent = float(partner_meta.get("norm_ent", 0.0))
        new_prev_v: float | None = pv if math.isfinite(pv) else prev_v
    else:
        pv = float(prev_v) if prev_v is not None else 0.0
        pwin = 0.5
        floors = 0.0
        hp_pred = 0.0
        dv = 0.0
        norm_ent = 0.0
        new_prev_v = prev_v

    vec[5] = pv
    vec[6] = pwin
    vec[7] = floors
    vec[8] = hp_pred
    vec[9] = dv
    vec[10] = norm_ent

    if in_combat and seat_row is not None:
        cards = frame.table(Table.CARDS)
        if cards.shape[0] > 0:
            is_seat = cards[:, CardCol.SEAT] == act_seat
            hand = cards[is_seat & (cards[:, CardCol.ZONE] == int(Zone.HAND))]
            if hand.shape[0] > 0:
                cnt = np.maximum(hand[:, CardCol.COUNT].astype(np.float32), 1.0)
                hand_n = float(cnt.sum())
                playable = (hand[:, CardCol.HAND_FLAGS] & int(HandFlag.CAN_PLAY)) != 0
                is_x = (hand[:, CardCol.COST_FLAGS] & int(CostFlag.COSTS_X)) != 0
                ecost = hand[:, CardCol.ENERGY_COST]
                unplay_kw = (hand[:, CardCol.KEYWORD_BITS] & _KW_BIT_UNPLAYABLE) != 0
                is_0cost = playable & (~is_x) & (ecost == 0)
                is_high = playable & (is_x | (ecost >= 2))
                is_unplay = unplay_kw | (~playable)
                upg = hand[:, CardCol.UPGRADE_LEVEL] > 0
                vec[11] = hand_n / 10.0
                vec[12] = float(cnt[playable].sum()) / 10.0
                vec[13] = float(cnt[is_0cost].sum()) / 5.0
                vec[14] = float(cnt[is_high].sum()) / 5.0
                vec[15] = float(cnt[is_unplay].sum()) / 5.0
                vec[16] = float(cnt[upg].sum()) / max(hand_n, 1.0)

            draw = cards[is_seat & (cards[:, CardCol.ZONE] == int(Zone.DRAW))]
            disc = cards[is_seat & (cards[:, CardCol.ZONE] == int(Zone.DISCARD))]
            exh = cards[is_seat & (cards[:, CardCol.ZONE] == int(Zone.EXHAUST))]
            if draw.shape[0] > 0:
                vec[27] = float(np.maximum(draw[:, CardCol.COUNT].astype(np.float32), 1.0).sum()) / 30.0
                vec[30] = 1.0 if bool(np.any(draw[:, CardCol.POS] >= 0)) else 0.0
            if disc.shape[0] > 0:
                vec[28] = float(np.maximum(disc[:, CardCol.COUNT].astype(np.float32), 1.0).sum()) / 30.0
            if exh.shape[0] > 0:
                vec[29] = float(np.maximum(exh[:, CardCol.COUNT].astype(np.float32), 1.0).sum()) / 20.0

        vec[17] = max(0.0, float(seat_row[SeatCol.ENERGY])) / 5.0
        vec[18] = max(0.0, float(seat_row[SeatCol.STARS])) / 5.0
        acts = frame.actions
        if 0 <= chosen_action < acts.shape[0]:
            vec[19] = 1.0 if int(acts[chosen_action, ActionCol.VERB]) == int(Verb.END_TURN) else 0.0

        foe_tbl = frame.foe
        if foe_tbl is not None and foe_tbl.shape[0] > 0:
            flags = foe_tbl[:, FoeCol.FLAGS]
            live_mask = (flags & int(FoeFlag.UNHITTABLE)) == 0
            if bool(np.any(live_mask)):
                live_foe = foe_tbl[live_mask]
                dmg_sum = float(np.maximum(live_foe[:, FoeCol.DMG_REACHABLE].astype(np.float64), 0.0).sum())
                kill_mask = (live_foe[:, FoeCol.FLAGS] & int(FoeFlag.KILL)) != 0
                vec[20] = _symlog(dmg_sum) / 5.0
                vec[23] = 1.0 if bool(np.any(kill_mask)) else 0.0
                vec[24] = 1.0 if bool(np.all(kill_mask)) else 0.0

        turn_tbl = frame.turn
        if turn_tbl is not None and turn_tbl.shape[0] > 0:
            trow = None
            for i in range(turn_tbl.shape[0]):
                if int(turn_tbl[i, TurnCol.OWNER_ROW]) == seat_idx:
                    trow = turn_tbl[i]
                    break
            if trow is None:
                trow = turn_tbl[0]
            t_blk = max(0.0, float(trow[TurnCol.BLOCK_REACHABLE]))
            t_loss_min = max(0.0, float(trow[TurnCol.HP_LOSS_MIN]))
            t_inc = max(0.0, float(trow[TurnCol.INCOMING]))
            t_flags = int(trow[TurnCol.FLAGS])
            vec[21] = _symlog(t_blk) / 5.0
            vec[22] = _symlog(t_loss_min) / 5.0
            vec[25] = 1.0 if (t_blk >= t_inc or t_loss_min <= 0.0) else 0.0
            vec[26] = 1.0 if (t_flags & int(TurnFlag.LETHAL_UNAVOIDABLE)) != 0 else 0.0

    vec[31] = 1.0  # is_2p
    np.nan_to_num(vec, copy=False, nan=0.0, posinf=10.0, neginf=-10.0)
    np.clip(vec, -10.0, 10.0, out=vec)
    vec[0] = 1.0
    vec[31] = 1.0
    return PartnerPrivSnapshot(
        vec32_base=vec,
        step_id=int(frame.step_id),
        floor=floor,
        in_combat=in_combat,
        turn_number=turn_number,
        partner_v=new_prev_v,
    )


def build_main_step_priv_ally(snap: PartnerPrivSnapshot | None, main_frame: Frame) -> np.ndarray:
    """Build causal pre-action ``(32,)`` float32 ``priv_ally`` vector for the main seat."""
    if snap is None or int(main_frame.glob[G.N_SEATS]) <= 1:
        return np.zeros(CTDE_ALLY_DIM, dtype=np.float32)

    out = snap.vec32_base.copy()
    main_in_combat = bool(int(main_frame.glob[G.IN_COMBAT]) > 0)
    main_floor = int(main_frame.glob[G.TOTAL_FLOOR])
    act_seat = int(main_frame.gvals[G.ACTING_SEAT])
    _, seat_row = _find_seat_row(main_frame, act_seat)
    main_turn = int(seat_row[SeatCol.TURN_NUMBER]) if (main_in_combat and seat_row is not None) else -1

    same_combat = 1.0 if (snap.in_combat and main_in_combat and snap.floor == main_floor) else 0.0
    same_turn = 1.0 if (same_combat > 0.5 and snap.turn_number == main_turn) else 0.0
    age = max(0, int(main_frame.step_id) - snap.step_id)
    freshness = 1.0 / (1.0 + 0.25 * float(age))

    out[0] = 1.0
    out[2] = same_combat
    out[3] = same_turn
    out[4] = freshness
    if same_combat < 0.5:
        out[11:31] = 0.0
    out[31] = 1.0
    return out


class CtdeCriticV1Module(nn.Module):
    """Training-only HL-Gauss residual critic conditioned on detached trunk + teammate private state."""

    zero_init_param_names: tuple[str, ...] = ("delta_out.weight",)

    def __init__(self, d_model: int, value_bins: int, init_std: float = 0.02) -> None:
        super().__init__()
        assert value_bins > 0, f"CtdeCriticV1Module requires value_bins > 0, got {value_bins}"
        self.d_model = int(d_model)
        self.value_bins = int(value_bins)
        self.trunk_ln = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.fc1 = nn.Linear(self.d_model + CTDE_ALLY_DIM, CTDE_HIDDEN)
        self.ln1 = nn.LayerNorm(CTDE_HIDDEN)
        self.fc2 = nn.Linear(CTDE_HIDDEN, CTDE_HIDDEN)
        self.ln2 = nn.LayerNorm(CTDE_HIDDEN)
        self.delta_out = nn.Linear(CTDE_HIDDEN, self.value_bins, bias=False)
        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        g = torch.Generator(device="cpu")
        g.manual_seed(CTDE_INIT_SEED)
        with torch.no_grad():
            for lin in (self.fc1, self.fc2):
                w = torch.empty(lin.weight.shape, dtype=torch.float32, device="cpu")
                w.normal_(mean=0.0, std=float(init_std), generator=g)
                lin.weight.copy_(w.to(device=lin.weight.device, dtype=lin.weight.dtype))
                if lin.bias is not None:
                    lin.bias.zero_()
            for ln in (self.ln1, self.ln2):
                ln.weight.fill_(1.0)
                ln.bias.zero_()
            self.delta_out.weight.zero_()

    def forward(
        self,
        g_trunk: Tensor,
        pub_val_logits: Tensor,
        priv_ally: Tensor,
        val_centers: Tensor,
    ) -> dict[str, Tensor]:
        g_det = self.trunk_ln(g_trunk.detach().float())
        pub_det = pub_val_logits.detach().float()
        pa = priv_ally.float()
        has_priv = (pa[:, 0:1] > 0.5).float()
        h = F.gelu(self.ln1(self.fc1(torch.cat([g_det, pa], dim=-1))), approximate="tanh")
        h = F.gelu(self.ln2(self.fc2(h)), approximate="tanh")
        ctde_val_logits = pub_det + self.delta_out(h) * has_priv
        ctde_val = (F.softmax(ctde_val_logits, dim=-1) * val_centers.float()).sum(-1)
        return {"ctde_value": ctde_val, "ctde_value_logits": ctde_val_logits}
