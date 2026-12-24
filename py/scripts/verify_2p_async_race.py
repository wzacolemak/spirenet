#!/usr/bin/env python3
"""CPU end-to-end verification of 2P SEAT-view asynchronous random race.

Drives the isolated spirenet-2p SpireHost (--serve) with ViewMode.SEAT and real
frozen v0.115.0 SpireNet models from PartnerPool on BOTH seats. Asserts strict
per-seat isolation (zero private teammate card/action/calc leakage, public teammate
DECK and RELICS visible) and combat interleaving across both seats.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path("/home/colemak/projects/spire2advisor/spirenet-2p")
sys.path.insert(0, str(REPO / "py"))

from spire.host import HostConfig, HostProcess, real_host_spec
from spire.partner_pool import ASK_EVERY_SEAT_BIT, PartnerPool, make_partner_cycle_ban
from spire.proto import Frame, ResetCmd
from spire.schema import (
    ActionCol,
    CardCol,
    G,
    Kind,
    MsgType,
    PotCalcCol,
    PotionCol,
    RelicCol,
    SeatCol,
    Table,
    TurnCalc6Col,
    TurnCol,
    ViewMode,
    Zone,
)

PRIVATE_ZONES = (int(Zone.HAND), int(Zone.DRAW), int(Zone.DISCARD), int(Zone.EXHAUST), int(Zone.PLAY))
HOST_TOML = REPO / "py" / "configs" / "hosts" / "local_2p_async_race.toml"


def check_frame_isolation(frame: Frame, n_seats: int, stats: dict) -> int:
    g = frame.gvals
    assert g[G.N_SEATS] == n_seats, f"expected n_seats={n_seats}, got {g[G.N_SEATS]}"
    assert g[G.VIEW_MODE] == int(ViewMode.SEAT), f"expected view_mode=1 (SEAT), got {g[G.VIEW_MODE]}"
    acting = int(g[G.ACTING_SEAT])
    view_seat = int(g[G.VIEW_SEAT])
    assert 0 <= acting < n_seats, f"expected 0 <= acting_seat < {n_seats}, got {acting}"
    assert acting == view_seat, f"acting_seat={acting} != view_seat={view_seat}"

    seats = frame.table(Table.SEATS)
    assert len(seats) == n_seats
    for s in range(n_seats):
        pv = int(seats[s, SeatCol.PRIVATE_VISIBLE])
        want = 1 if s == acting else 0
        assert pv == want, f"seat {s} PRIVATE_VISIBLE={pv}, expected {want} (acting={acting})"

    in_combat = bool(g[G.IN_COMBAT])
    cards = frame.table(Table.CARDS)
    if len(cards):
        mate_mask = cards[:, CardCol.SEAT] != acting
        mate_zones = cards[mate_mask, CardCol.ZONE]
        for pz in PRIVATE_ZONES:
            assert not np.any(mate_zones == pz), (
                f"PRIVATE CARD LEAK: teammate card in zone {Zone(pz).name} while acting={acting}, "
                f"kind={Kind(g[G.KIND]).name}, step={frame.step_id}"
            )
        mate_deck_count = int(np.sum(mate_zones == int(Zone.DECK)))
        if mate_deck_count > 0:
            if in_combat:
                stats["mate_deck_seen_combat"] += 1
            else:
                stats["mate_deck_seen_noncombat"] += 1

    relics = frame.table(Table.RELICS)
    if len(relics) and np.any(relics[:, RelicCol.SEAT] != acting):
        stats["mate_relics_seen"] += 1

    potions = frame.table(Table.POTIONS)
    if len(potions) and np.any(potions[:, PotionCol.SEAT] != acting):
        stats["mate_potions_seen"] += 1

    actions = frame.table(Table.ACTIONS)
    assert len(actions) == frame.n_actions and len(actions) > 0
    bad_act = actions[:, ActionCol.SEAT] != acting
    assert not np.any(bad_act), (
        f"ACTION LEAK: saw actions for seats {actions[bad_act, ActionCol.SEAT].tolist()} while acting={acting}"
    )

    turn = frame.turn
    if turn is not None and len(turn):
        bad_turn = turn[:, TurnCol.OWNER_ROW] != acting
        assert not np.any(bad_turn), (
            f"CALC TURN LEAK: OWNER_ROW={turn[:, TurnCol.OWNER_ROW].tolist()} while acting={acting}"
        )
        stats["turn_checked"] += 1

    tc6 = frame.turn_calc6
    if tc6 is not None and len(tc6):
        bad_tc6 = tc6[:, TurnCalc6Col.OWNER_ROW] != acting
        assert not np.any(bad_tc6), (
            f"CALC6 TURN LEAK: OWNER_ROW={tc6[:, TurnCalc6Col.OWNER_ROW].tolist()} while acting={acting}"
        )
        stats["turn_calc6_checked"] += 1

    pc = frame.pot_calc
    if pc is not None and len(pc):
        for pr in pc[:, PotCalcCol.OWNER_POTION_ROW].tolist():
            assert 0 <= pr < len(potions), f"POT_CALC owner row {pr} out of bounds ({len(potions)})"
            p_seat = int(potions[pr, PotionCol.SEAT])
            assert p_seat == acting, f"POT_CALC LEAK: owner potion seat={p_seat} while acting={acting}"
        stats["pot_calc_checked"] += 1

    return acting


def run_episode(
    host: HostProcess,
    pool: PartnerPool,
    lineup: tuple[str, str],
    seed: int,
    max_decisions: int,
) -> dict:
    t0 = time.monotonic()
    char_ids = tuple(pool.vocab.id("character", c) for c in lineup)
    assert all(cid >= 2 for cid in char_ids), f"bad character ids for {lineup}: {char_ids}"
    flags = pool.reset_flags | ASK_EVERY_SEAT_BIT
    cmd = ResetCmd(
        characters=char_ids,
        ascension=0,
        seed=seed,
        view_mode=ViewMode.SEAT,
        view_seat=0,
        flags=flags,
        max_decisions=max_decisions,
    )
    frame = host.reset_with(cmd)
    rng = np.random.default_rng(seed)
    cycle_bans = {s: make_partner_cycle_ban(pool.vocab) for s in range(len(lineup))}

    stats = {
        "lineup": list(lineup),
        "seed": seed,
        "obs_frames": 0,
        "combat_frames": 0,
        "combat_seat_counts": Counter(),
        "all_seat_counts": Counter(),
        "combat_switches": 0,
        "mate_deck_seen_combat": 0,
        "mate_deck_seen_noncombat": 0,
        "mate_relics_seen": 0,
        "mate_potions_seen": 0,
        "turn_checked": 0,
        "turn_calc6_checked": 0,
        "pot_calc_checked": 0,
        "max_tokens": 0,
        "terminal_result": None,
        "final_floor": None,
    }

    prev_combat_seat: int | None = None
    while frame.msg_type == MsgType.OBS:
        acting = check_frame_isolation(frame, len(lineup), stats)
        stats["obs_frames"] += 1
        stats["all_seat_counts"][acting] += 1
        if frame.gvals[G.IN_COMBAT]:
            stats["combat_frames"] += 1
            stats["combat_seat_counts"][acting] += 1
            if prev_combat_seat is not None and prev_combat_seat != acting:
                stats["combat_switches"] += 1
            prev_combat_seat = acting
        else:
            prev_combat_seat = None

        char_name = lineup[acting]
        tok = pool.tokenizer(char_name)
        n_tok = tok.encode(frame).n_tokens
        if n_tok > stats["max_tokens"]:
            stats["max_tokens"] = int(n_tok)

        action = pool.act(char_name, frame, cycle_ban=cycle_bans[acting], rng=rng, temperature=0.0)
        frame = host.step(action)

    assert frame.msg_type == MsgType.TERMINAL, f"expected TERMINAL, got {frame.msg_type}"
    stats["terminal_result"] = int(frame.result)
    stats["final_floor"] = int(frame.gvals[G.TOTAL_FLOOR])
    stats["elapsed_s"] = round(time.monotonic() - t0, 2)
    stats["combat_seat_counts"] = dict(sorted(stats["combat_seat_counts"].items()))
    stats["all_seat_counts"] = dict(sorted(stats["all_seat_counts"].items()))
    stats["host_errors"] = int(host.stats.errors)

    assert stats["obs_frames"] >= 50, f"too few OBS frames: {stats}"
    assert stats["combat_frames"] >= 10, f"too few combat frames: {stats}"
    assert set(stats["combat_seat_counts"].keys()) == {0, 1}, f"both seats must act in combat: {stats}"
    assert stats["combat_switches"] > 0, f"expected async-race interleaving in combat: {stats}"
    assert stats["mate_deck_seen_combat"] > 0, f"expected teammate public DECK in combat: {stats}"
    assert stats["mate_deck_seen_noncombat"] > 0, f"expected teammate public DECK out of combat: {stats}"
    assert stats["mate_relics_seen"] > 0, f"expected teammate public RELICS: {stats}"
    assert stats["host_errors"] == 0, f"unexpected host protocol errors: {stats}"
    return stats


def main() -> int:
    os.environ["SPIREHOST_GAME_DIR"] = str(REPO / "host" / "game")
    spec = real_host_spec(HOST_TOML)
    pool = PartnerPool(characters=("SILENT", "IRONCLAD", "DEFECT"), device="cpu", use_bf16=False)
    print(f"Loaded PartnerPool chars={pool.characters} reset_flags=0x{pool.reset_flags:X}", flush=True)

    hcfg = HostConfig(
        command=spec.command,
        env=spec.env,
        verify_hashes=True,
        expected_hashes=(pool.vocab.hash, int(pool.manifest["SILENT"]["catalog_hash"])),
        name="verify2p",
        reset_timeout=60.0,
        step_timeout=30.0,
    )
    host = HostProcess(hcfg)
    results = []
    try:
        for lineup, seed in (
            (("SILENT", "IRONCLAD"), 12345),
            (("DEFECT", "SILENT"), 67890),
        ):
            res = run_episode(host, pool, lineup, seed, max_decisions=160)
            results.append(res)
            print(json.dumps(res, ensure_ascii=False), flush=True)
    finally:
        host.close()

    print("VERIFY_2P_ASYNC_RACE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
