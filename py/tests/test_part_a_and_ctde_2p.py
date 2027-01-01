from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

PY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PY_ROOT.parent
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import spire.host as sh  # noqa: E402
from spire import ipc  # noqa: E402
from spire.ctde_critic_v1 import (  # noqa: E402
    CTDE_ALLY_DIM,
    CtdeCriticPPOConfig,
    build_main_step_priv_ally,
    extract_partner_priv_snapshot,
)
from spire.evalpanel import load_policy_net  # noqa: E402
from spire.learner import Learner  # noqa: E402
from spire.model import SpireNet, hl_gauss_probs  # noqa: E402
from spire.partner_pool import PartnerPool  # noqa: E402
from spire.rewards import RoomIds, frame_facts  # noqa: E402
from spire.rollout import RolloutConfig, RolloutStore, build_batch  # noqa: E402
from spire.schema import G, ResetFlag  # noqa: E402
from spire.tokenize import Tokenizer  # noqa: E402
from spire.train import load_config, load_vocab  # noqa: E402
from spire.vocab import Catalog, Vocab  # noqa: E402

VOCAB_PATH = REPO_ROOT / "host/vocab/vocab.json"
CATALOG_PATH = REPO_ROOT / "host/vocab/catalog.json"
HOST_DLL = REPO_ROOT / "host/out/bin/SpireHost/release/SpireHost.dll"
PARTNER_MANIFEST = Path("/home/colemak/projects/spire2advisor/checkpoints/partner_pool_v01150.json")
IRONCLAD_CFG = PY_ROOT / "configs/runs/ironclad-2p-async-race-local4090.json"
SILENT_L4_CFG = PY_ROOT / "configs/runs/silent-2p-async-race-l4.json"
SILENT_LOCAL_CFG = PY_ROOT / "configs/runs/silent-2p-async-race-local4090.json"
IRONCLAD_LIVE = REPO_ROOT / "runs/ironclad-2p-async-race-v0115/ckpt/latest.pt"
SILENT_SYNCED = Path("/home/colemak/projects/spire2advisor/runs/silent-2p-async-race-v0115/synced/latest.pt")

BASE_FLAGS = 134216475
CALC6R6_FLAGS = BASE_FLAGS | int(ResetFlag.CALC6R6_TRUTH)


def _start_host() -> sh.HostProcess:
    cmd = ("/home/colemak/.dotnet/dotnet", str(HOST_DLL), "--serve")
    env = {
        **os.environ,
        "DOTNET_ROOT": "/home/colemak/.dotnet",
        "SPIREHOST_GAME_DIR": str(REPO_ROOT / "host/game"),
        "SPIREHOST_CALC_SHIV_BUFF": "1",
    }
    return sh.HostProcess(sh.HostConfig(command=cmd, env=env, start_timeout=30.0))


def _collect_2p_frames(vocab: Vocab, chars: tuple[str, str], *, flags: int = CALC6R6_FLAGS, max_steps: int = 80):
    h = _start_host()
    frames = []
    try:
        c0 = vocab["character"].index[chars[0]]
        c1 = vocab["character"].index[chars[1]]
        f = h.reset(characters=(c0, c1), ascension=10, flags=flags, view_mode=1, view_seat=0, seed=12345)
        for _ in range(max_steps):
            frames.append(f)
            if f.msg_type != 1:
                break
            if len(frames) >= 12 and any(int(x.glob[G.IN_COMBAT]) > 0 for x in frames):
                seats = {int(x.gvals[G.ACTING_SEAT]) for x in frames if int(x.glob[G.IN_COMBAT]) > 0}
                if len(seats) >= 2:
                    break
            f = h.step(0)
        return frames
    finally:
        h.close()


def test_configs_enable_part_a_and_ctde():
    for path in (IRONCLAD_CFG, SILENT_L4_CFG, SILENT_LOCAL_CFG):
        cfg = load_config(path)
        assert cfg.tokenizer.calc6r6_inputs is True
        assert cfg.actor.reset_flags == CALC6R6_FLAGS
        m = cfg.model.config()
        assert m.draw_top_select_v1 is True
        assert m.dominated_and_power_first_v1 is True
        assert m.enchant_select_v1 is True
        assert m.pile_forecast_v2 is True
        assert m.macro_pubrun_fix_v1 is True
        assert m.calc6r6_inputs_v1 is True
        assert m.ctde_critic_v1 is True
        assert cfg.ppo.ctde_critic is not None
        assert cfg.ppo.ctde_critic.warmup_updates == 20
        assert cfg.ppo.ctde_critic.ramp_updates == 30
        assert cfg.ppo.ctde_critic.max_beta == 0.75
        assert cfg.ppo.ctde_critic.ev_guard_margin == 0.02
        assert cfg.ppo.ctde_critic.distill_public_value is True
    ic = load_config(IRONCLAD_CFG)
    assert ic.ppo.lr == pytest.approx(1.2e-5)
    assert ic.ppo.grad_clip == pytest.approx(0.5)
    assert ic.ppo.ally_coop_v1_lr_mult == pytest.approx(2.0)
    assert ic.ppo.specialist_v2_lr_mult == pytest.approx(2.0)
    assert ic.ppo.ctde_critic is not None and ic.ppo.ctde_critic.lr_mult == pytest.approx(3.0)
    assert ic.learner.milestone_every_updates == 25
    assert ic.learner.milestone_keep == 5
    assert ic.learner.keep_best is True
    assert ic.learner.best_min_games == 200
    for path in (SILENT_L4_CFG, SILENT_LOCAL_CFG):
        sc = load_config(path)
        assert sc.model.synergy_draft_v1 is True
        assert sc.model.ally_coop_v1 is True
        assert sc.model.silent_shiv_v1 is True
        assert sc.ppo.lr == pytest.approx(1.2e-5)
        assert sc.ppo.grad_clip == pytest.approx(0.5)
        assert sc.ppo.ally_coop_v1_lr_mult == pytest.approx(2.0)
        assert sc.ppo.specialist_v2_lr_mult == pytest.approx(2.0)
        assert sc.ppo.ctde_critic is not None and sc.ppo.ctde_critic.lr_mult == pytest.approx(3.0)
        assert sc.ppo.ent_coef == pytest.approx(0.0015)
        assert sc.ppo.combat_temperature == pytest.approx(0.75)
        assert sc.ppo.plans.file == "configs/silent_shiv_v01150.json"
        assert sc.ppo.plans.on is True
        assert sc.ppo.plans.p_free == pytest.approx(0.7)
        assert sc.ppo.plans.p_free_end == pytest.approx(1.0)
        assert sc.ppo.plans.p_free_start_update == 225
        assert sc.ppo.plans.p_free_fade_updates == 200
        assert sc.ppo.plans.plan_lr_mult == pytest.approx(1.0)
        assert sc.ppo.plans.teach_shop is False
        assert sc.hard_case.free_plan_only is True
    l4 = load_config(SILENT_L4_CFG)
    assert l4.ppo.ema_decay == pytest.approx(0.992)
    assert l4.ppo.micro_tokens == 12288
    assert l4.learner.micro_tokens == 12288


@pytest.mark.skipif(not (HOST_DLL.is_file() and PARTNER_MANIFEST.is_file()), reason="host/partner pool missing")
def test_partner_pool_calc6r6_and_priv_snapshot():
    vocab = Vocab.load(VOCAB_PATH)
    pool = PartnerPool(
        PARTNER_MANIFEST,
        characters=("DEFECT", "IRONCLAD", "SILENT"),
        device="cpu",
        use_bf16=False,
        vocab_path=VOCAB_PATH,
        catalog_path=CATALOG_PATH,
        allow_calc6r6=True,
    )
    assert pool.reset_flags == CALC6R6_FLAGS

    h = _start_host()
    try:
        f = h.reset(
            characters=(vocab["character"].index["IRONCLAD"], vocab["character"].index["DEFECT"]),
            ascension=10,
            flags=CALC6R6_FLAGS,
            view_mode=1,
            view_seat=0,
            seed=2026,
        )
        snap = None
        seen_combat_seat0 = seen_combat_seat1 = False
        seen_meta_net = False
        for _ in range(60):
            if f.msg_type != 1:
                break
            seat = int(f.gvals[G.ACTING_SEAT])
            ch = "IRONCLAD" if seat == 0 else "DEFECT"
            action, meta = pool.act_with_meta(ch, f, temperature=0.0)
            assert 0 <= action < int(f.n_actions)
            if meta["has_net"] > 0.5:
                seen_meta_net = True
                for k in ("value", "pwin", "floors", "hp_pred", "norm_ent"):
                    assert np.isfinite(meta[k]), f"non-finite meta[{k}]={meta[k]}"
                assert 0.0 <= meta["norm_ent"] <= 1.0
                assert 0.0 <= meta["pwin"] <= 1.0
            if seat == 1:
                snap = extract_partner_priv_snapshot(f, meta, action, prev_v=None if snap is None else snap.partner_v)
                assert snap.vec32_base.shape == (CTDE_ALLY_DIM,)
                assert np.all(np.isfinite(snap.vec32_base))
                if int(f.glob[G.IN_COMBAT]) > 0:
                    seen_combat_seat1 = True
            elif int(f.glob[G.IN_COMBAT]) > 0:
                seen_combat_seat0 = True
                if snap is not None:
                    pa = build_main_step_priv_ally(snap, f)
                    assert pa.shape == (CTDE_ALLY_DIM,)
                    assert pa[0] == 1.0 and pa[31] == 1.0
                    assert np.all(np.isfinite(pa))
            if seen_combat_seat0 and seen_combat_seat1 and seen_meta_net:
                break
            f = h.step(action)
        assert seen_meta_net
        assert seen_combat_seat0 and seen_combat_seat1

        # 1P solo frame must always produce exact zeros even with a populated partner snapshot.
        f1 = h.reset(
            characters=(vocab["character"].index["SILENT"],),
            ascension=10,
            flags=CALC6R6_FLAGS,
            view_mode=0,
            view_seat=-1,
            seed=99,
        )
        assert np.all(build_main_step_priv_ally(snap, f1) == 0.0)
    finally:
        h.close()


@pytest.mark.skipif(not HOST_DLL.is_file(), reason="host dll missing")
def test_ctde_zero_forward_leakage_and_grad_isolation():
    cfg = load_config(IRONCLAD_CFG)
    vocab, catalog = load_vocab(cfg)
    tok = Tokenizer(vocab, cfg.tokenizer, native=False)
    net = SpireNet(tok.layout, cfg.model.config(), catalog).eval()

    frames = _collect_2p_frames(vocab, ("IRONCLAD", "DEFECT"))
    obs = [f for f in frames if f.msg_type == 1][:4]
    batch = tok.collate(tuple(tok.encode(f) for f in obs))
    B = len(obs)
    priv_zero = torch.zeros((B, CTDE_ALLY_DIM), dtype=torch.float32)
    priv_on = torch.zeros((B, CTDE_ALLY_DIM), dtype=torch.float32)
    priv_on[:, 0] = 1.0
    priv_on[:, 2] = 1.0
    priv_on[:, 5] = 0.65
    priv_on[:, 11] = 0.5
    priv_on[:, 31] = 1.0

    with torch.no_grad():
        out_pub0 = net(batch)
        out_ctde0 = net.forward_ctde(batch, priv_on)
        assert torch.equal(out_ctde0["ctde_value"], out_pub0["value"])
        assert torch.equal(out_ctde0["ctde_value_logits"], out_pub0["value_logits"])

    # Mutate CTDE weights to non-zero and verify zero public forward leakage + 1P exact zero delta.
    assert net.ctde_critic_v1 is not None
    with torch.no_grad():
        net.ctde_critic_v1.delta_out.weight.normal_(0.0, 0.05)

    with torch.no_grad():
        out_pub1 = net(batch)
        for k in ("logits", "value", "value_logits", "pwin_logit", "floors_pred", "hp_pred"):
            assert torch.equal(out_pub0[k], out_pub1[k]), f"public leak detected in {k}"
        out_solo = net.forward_ctde(batch, priv_zero)
        assert torch.equal(out_solo["ctde_value"], out_pub1["value"])
        out_priv = net.forward_ctde(batch, priv_on)
        assert float((out_priv["ctde_value"] - out_pub1["value"]).abs().max().item()) > 1e-4

    # Backward of CTDE loss alone must leave ALL non-CTDE gradients None or exact 0.0.
    net.train()
    net.zero_grad(set_to_none=True)
    out = net.forward_ctde(batch, priv_on)
    tgt = torch.full((B,), 0.8, dtype=torch.float32)
    p_tgt = hl_gauss_probs(tgt, net.val_edges, cfg.model.value_vmin, cfg.model.value_vmax, cfg.model.value_sigma)
    loss_ctde = -(p_tgt * F.log_softmax(out["ctde_value_logits"], dim=-1)).sum(-1).mean()
    loss_ctde.backward()

    ctde_nonzero = 0
    for name, p in net.named_parameters():
        if name.startswith("ctde_critic_v1."):
            assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), name
            if float(p.grad.abs().max().item()) > 0.0:
                ctde_nonzero += 1
        else:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"grad leak into {name}"
    assert ctde_nonzero == sum(1 for _ in net.ctde_critic_v1.parameters())


@pytest.mark.skipif(not HOST_DLL.is_file(), reason="host dll missing")
def test_ctde_ipc_and_learner_warmup_ramp_ev_guard(tmp_path: Path):
    cfg = load_config(SILENT_L4_CFG)
    vocab, catalog = load_vocab(cfg)
    tok = Tokenizer(vocab, cfg.tokenizer, native=False)
    ppo = dataclasses.replace(
        cfg.ppo,
        epochs=1,
        minibatch=8,
        micro_batch=4,
        micro_tokens=None,
        bf16=False,
        ctde_critic=CtdeCriticPPOConfig(
            vf_coef=0.5,
            lr_mult=10.0,
            warmup_updates=1,
            ramp_updates=2,
            max_beta=0.75,
            ev_guard_margin=0.02,
            distill_public_value=True,
        ),
    )
    net = SpireNet(tok.layout, cfg.model.config(), catalog)
    learner = Learner(net, tok, ppo, device=torch.device("cpu"), fast=False, plan_k=cfg.model.plan_slots)

    frames = _collect_2p_frames(vocab, ("SILENT", "DEFECT"))
    obs = [f for f in frames if f.msg_type == 1][:10]
    assert len(obs) >= 6
    samples = [tok.encode(f) for f in obs]

    segs: list = []
    store = RolloutStore(
        segs.append,
        RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=64, max_pending_steps=256),
        rewards=dataclasses.replace(cfg.rewards, gamma=ppo.gae.gamma),
        judged=False,
        beh_temp=True,
        record_prog=True,
        ctde=True,
    )
    c_s = vocab["character"].index["SILENT"]
    c_d = vocab["character"].index["DEFECT"]
    store.begin_episode(0, (c_s, c_d), ascension=10, seed_id=7)
    for k, (f, s) in enumerate(zip(obs[:-1], samples[:-1])):
        pa = np.zeros(CTDE_ALLY_DIM, dtype=np.float32)
        pa[0] = 1.0
        pa[5] = 0.2 + 0.05 * k
        pa[31] = 1.0
        store.add_step(0, frame_facts(f), s, 0, -0.5, 0.1 * k, 0, beh_temp=1.0, ctde=(0.12 * k, pa))
    store.truncate_episode(0, frame_facts(obs[-1]), 0.5, samples[-1], next_value_ctde=0.55)
    assert len(segs) == 1

    # IPC round-trip preserves CTDE fields exactly.
    blob = ipc.pack_segment(segs[0])
    dec = ipc.decode_segment(blob)
    assert dec.values_ctde is not None and dec.priv_ally is not None
    assert np.allclose(dec.values_ctde, segs[0].values_ctde)
    assert np.array_equal(dec.priv_ally, segs[0].priv_ally)
    assert dec.bootstrap_ctde == pytest.approx(segs[0].bootstrap_ctde)

    # Update 0: warmup -> beta_eff == 0.0, ctde_start_update == 0
    m0 = learner.update([dec])
    assert "ctde_critic" in m0
    assert "grad_norm" in m0["ctde_critic"]
    assert m0["ctde_critic"]["nonfinite_skipped"] == 0
    assert m0["ctde_critic"]["beta_sched"] == 0.0
    assert m0["ctde_critic"]["beta_eff"] == 0.0
    assert m0["ctde_critic"]["start_update"] == 0
    assert np.isfinite(m0["ctde_critic"]["loss"])
    assert "specialist_v2_lr" in m0 and "ally_coop_v1_lr" in m0

    # Save & reload preserves ctde_start_update
    ckpt = tmp_path / "ctde_test.pt"
    learner.save(ckpt)
    net2 = SpireNet(tok.layout, cfg.model.config(), catalog)
    learner2 = Learner(net2, tok, ppo, device=torch.device("cpu"), fast=False, plan_k=cfg.model.plan_slots)
    learner2.load(ckpt)
    assert learner2._ctde_start_update == 0

    # Reload with allow_config_change=True must apply lowered lr, lr_mults, and grad_clip to AdamW param_groups
    ppo_tuned = dataclasses.replace(
        ppo,
        lr=1.2e-5,
        grad_clip=0.5,
        ally_coop_v1_lr_mult=2.0,
        specialist_v2_lr_mult=2.0,
        ctde_critic=dataclasses.replace(ppo.ctde_critic, lr_mult=3.0),
    )
    net3 = SpireNet(tok.layout, cfg.model.config(), catalog)
    learner3 = Learner(net3, tok, ppo_tuned, device=torch.device("cpu"), fast=False, plan_k=cfg.model.plan_slots)
    learner3.load(ckpt, allow_config_change=True)
    assert learner3.cfg.grad_clip == pytest.approx(0.5)
    for g in learner3.opt.param_groups:
        if g.get("ally_coop_v1"):
            assert g["lr_mult"] == pytest.approx(2.0)
            assert g["lr"] == pytest.approx(2.4e-5)
        elif g.get("specialist_v2"):
            assert g["lr_mult"] == pytest.approx(2.0)
            assert g["lr"] == pytest.approx(2.4e-5)
        elif g.get("ctde_critic"):
            assert g["lr_mult"] == pytest.approx(3.0)
            assert g["lr"] == pytest.approx(3.6e-5)
        elif not g.get("critic"):
            assert g["lr"] == pytest.approx(1.2e-5 * g.get("lr_mult", 1.0))

    # Update 1: elapsed == 1 >= warmup_updates (1) -> ramp active
    dec1 = ipc.decode_segment(blob)
    m1 = learner2.update([dec1])
    assert m1["ctde_critic"]["beta_sched"] == pytest.approx(0.75 * 0.5)
    assert np.isfinite(m1["ctde_critic"]["loss"])

    # EV guard clamps beta_eff to 0.0 when n_priv >= 64 and ev_ctde < ev_pub - margin
    rb_big = build_batch([dec1] * 10, ppo.gae, learner2.version)
    assert rb_big.priv_ally is not None and rb_big.ret_ctde is not None and rb_big.values_ctde is not None
    rb_big.values = rb_big.returns.copy()
    rb_big.values_ctde = -rb_big.ret_ctde.copy() * 3.0 - 5.0
    st = learner2._ctde_mix(rb_big)
    assert st["beta_sched"] > 0.0
    assert st["ev_guarded"] is True
    assert st["beta_eff"] == 0.0


@pytest.mark.parametrize(
    "cfg_path,src_ckpt,chars",
    [
        (IRONCLAD_CFG, IRONCLAD_LIVE, ("IRONCLAD", "DEFECT")),
        (SILENT_L4_CFG, SILENT_SYNCED, ("SILENT", "IRONCLAD")),
    ],
)
@pytest.mark.skipif(not HOST_DLL.is_file(), reason="host dll missing")
def test_live_checkpoint_upgrade_step0_exact_parity(tmp_path: Path, cfg_path: Path, src_ckpt: Path, chars: tuple[str, str]):
    if not src_ckpt.is_file():
        pytest.skip(f"checkpoint not found: {src_ckpt}")
    out_ckpt = tmp_path / "upgraded.pt"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "SPIREHOST_GAME_DIR": str(REPO_ROOT / "host/game"),
    }
    res = subprocess.run(
        [
            sys.executable,
            str(PY_ROOT / "scripts/make_warmstart_ckpt.py"),
            "--in",
            str(src_ckpt),
            "--out",
            str(out_ckpt),
            "--run-config",
            str(cfg_path),
            "--preserve-counters",
        ],
        env=env,
        cwd=str(PY_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "SELF-VERIFY OK" in res.stdout

    src_ck = torch.load(src_ckpt, map_location="cpu", weights_only=True)
    up_ck = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert up_ck["counters"]["updates"] == src_ck["counters"]["updates"]
    assert up_ck["counters"]["samples_seen"] == src_ck["counters"]["samples_seen"]
    assert up_ck["counters"]["ema_steps"] == src_ck["counters"]["ema_steps"]
    assert tuple(up_ck["model"]["relic_mech.global_in.weight"].shape) == (384, 33)
    assert tuple(up_ck["model"]["relic_mech.global_post.weight"].shape) == (384, 33)

    net_old, tok_old, _, _ = load_policy_net(
        src_ckpt, device="cpu", weights="ema", vocab_path=VOCAB_PATH, catalog_path=CATALOG_PATH
    )
    net_new, tok_new, _, _ = load_policy_net(
        out_ckpt, device="cpu", weights="ema", vocab_path=VOCAB_PATH, catalog_path=CATALOG_PATH
    )
    net_old.eval()
    net_new.eval()

    frames = _collect_2p_frames(tok_new.vocab, chars, flags=CALC6R6_FLAGS)
    obs = [f for f in frames if f.msg_type == 1]
    assert any(int(f.glob[G.IN_COMBAT]) > 0 and int(f.gvals[G.ACTING_SEAT]) == 0 for f in obs)
    assert any(int(f.glob[G.IN_COMBAT]) > 0 and int(f.gvals[G.ACTING_SEAT]) == 1 for f in obs)

    # Compare on frames stripped of calc6r6 or with tok_old having calc6r6_inputs=True (identical legacy view)
    tok_old_c6 = Tokenizer(tok_old.vocab, dataclasses.replace(tok_old.config, calc6r6_inputs=True), native=False)
    for f in obs[:16]:
        b_old = tok_old_c6.collate((tok_old_c6.encode(f),))
        b_new = tok_new.collate((tok_new.encode(f),))
        with torch.no_grad():
            o_old = net_old(b_old)
            o_new = net_new(b_new)
        n_a = int(f.n_actions)
        d_logit = float((o_new["logits"][0, :n_a] - o_old["logits"][0, :n_a]).abs().max().item())
        d_val = float((o_new["value"] - o_old["value"]).abs().max().item())
        assert d_logit == 0.0, f"Step-0 logit drift {d_logit} on kind={int(f.glob[G.KIND])} seat={int(f.gvals[G.ACTING_SEAT])}"
        assert d_val == 0.0, f"Step-0 value drift {d_val} on kind={int(f.glob[G.KIND])} seat={int(f.gvals[G.ACTING_SEAT])}"


def test_microstepper_graph_budget_reset_and_oom_fallback(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    from spire import trainstep as ts
    from spire.tokenize import BatchShape

    class _FakeGraph:
        def __init__(self) -> None:
            self.resets = 0
            self.replays = 0

        def reset(self) -> None:
            self.resets += 1

        def replay(self) -> None:
            self.replays += 1

    ms = object.__new__(ts.MicroStepper)
    ms.device = torch.device("cpu")
    ms.graphs = True
    ms.tempered = False
    ms.copy_stream = None
    ms.shared_input = False
    ms.critic = False
    ms.ctde = False
    ms.micro_steps = 0
    ms.padded_samples = 0
    ms.eager_fallbacks = 0
    ms.captures = 0
    ms._caps = {}
    ms._res = {}
    ms.cfg = SimpleNamespace(micro_batch=64, micro_tokens=12288)

    # 1) Superseded shape clears evicted graph without calling g.reset() inside a shared pool
    old_shape = BatchShape(8, 64, 8, 64, 64, 64, 256)
    g_old = _FakeGraph()
    ms._caps[(8, 64)] = old_shape
    ms._res[old_shape] = SimpleNamespace(graphs={False: g_old})
    grown = ms.shape_for(BatchShape(8, 64, 16, 64, 64, 64, 256), 64)
    assert grown != old_shape
    assert g_old.resets == 0
    assert old_shape not in ms._res

    # 2) Budget cap prevents new captures once _MAX_LIVE_GRAPHS is reached
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (12 * 1024**3, 24 * 1024**3))
    for i in range(ts._MAX_LIVE_GRAPHS):
        sh_i = BatchShape(8, 128 + i, 8, 64, 64, 64, 256)
        ms._res[sh_i] = SimpleNamespace(graphs={False: _FakeGraph()})
    assert ms._live_graph_count() == ts._MAX_LIVE_GRAPHS
    assert ms._can_capture_graph() is False

    # 3) Low VRAM prevents new captures even when under count budget
    ms._res.clear()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: ((ts._GRAPH_MIN_FREE_MB - 64) * 1024**2, 24 * 1024**3))
    assert ms._can_capture_graph() is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: ((ts._GRAPH_MIN_FREE_MB + 64) * 1024**2, 24 * 1024**3))
    assert ms._can_capture_graph() is True

    # 4) OOM during _capture falls back cleanly to eager _body(r) without raising
    target_shape = BatchShape(8, 64, 8, 64, 64, 64, 256)
    fake_stage = SimpleNamespace(event=None, prepared_for=None, buf=torch.zeros(1))
    fake_res = SimpleNamespace(shape=target_shape, dev=torch.zeros(1), stages=[fake_stage], k=0, graphs={}, consumed=None)
    body_calls = []
    ms.tok = SimpleNamespace(shape_block=lambda _blk, _idx: target_shape)
    ms.shape_for = lambda _nat, _cap: target_shape
    ms._resources = lambda _sh: fake_res
    ms._fill = lambda *_a, **_kw: None
    ms._body = lambda r: body_calls.append(r)

    class _DummyEvent:
        def record(self, *_a):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "Event", _DummyEvent)

    def _boom_capture(_r):
        raise RuntimeError("CUDA error: out of memory (cuGraphInstantiateWithFlags)")

    ms._capture = _boom_capture
    ms.run(None, np.array([0], dtype=np.int64), np.zeros((1, 1)), np.zeros((1, 2), dtype=np.int64), 64)
    assert ms.eager_fallbacks == 1
    assert body_calls == [fake_res]
    assert ms.stats()["eager_fallbacks"] == 1
    assert ms.stats()["live_graphs"] == 0


@pytest.mark.skipif(not (HOST_DLL.is_file() and PARTNER_MANIFEST.is_file()), reason="host/partner pool missing")
def test_partner_pool_batched_parity_cpu():
    from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, _Env
    from spire.partner_pool import PartnerConfig, make_partner_cycle_ban

    vocab = Vocab.load(VOCAB_PATH)
    pool = PartnerPool(
        PARTNER_MANIFEST,
        characters=("IRONCLAD", "SILENT"),
        device="cpu",
        use_bf16=False,
        vocab_path=VOCAB_PATH,
        catalog_path=CATALOG_PATH,
        allow_calc6r6=True,
    )
    frames = [f for f in _collect_2p_frames(vocab, ("IRONCLAD", "SILENT"), max_steps=60) if f.msg_type == 1][:8]
    assert len(frames) >= 4
    # Include forced 1-action frame coverage check if present; always verify mixed batch parity with CycleBan.
    cbs_seq = [make_partner_cycle_ban(vocab) for _ in frames]
    cbs_bat = [make_partner_cycle_ban(vocab) for _ in frames]
    seq_res = [
        pool.act_with_meta("SILENT", f, cycle_ban=cb, temperature=0.0)
        for f, cb in zip(frames, cbs_seq)
    ]
    bat_res = pool.act_batch_with_meta("SILENT", frames, cycle_bans=cbs_bat, temperature=0.0, need_meta=True)
    assert len(bat_res) == len(seq_res)
    for (a_s, m_s), (a_b, m_b), cb_s, cb_b in zip(seq_res, bat_res, cbs_seq, cbs_bat):
        assert a_b == a_s
        assert cb_b.active_bans == cb_s.active_bans
        assert set(m_b.keys()) == set(m_s.keys())
        for k in m_s:
            assert abs(m_b[k] - m_s[k]) <= 1e-4, f"meta[{k}] mismatch: {m_b[k]} vs {m_s[k]}"

    # Actor queue + _flush_partner end-to-end check without requiring a live learner.
    sent: list[tuple[int, int]] = []

    class _StubHost:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.generation = 1
            self.pending = sh.Pending.NONE

        def route(self, _cb):
            pass

        def reply_timeout(self) -> float:
            return 0.0

        def send_step(self, action: int) -> None:
            sent.append((self.idx, int(action)))

    actor = object.__new__(Actor)
    actor.partner_pool = pool
    actor.partner_cfg = PartnerConfig(manifest=str(PARTNER_MANIFEST), main_character="IRONCLAD", temperature=0.0)
    actor._partner_rng = np.random.default_rng(7)
    actor.ctde = True
    actor.partner_decisions = 0
    actor._busy = set()
    actor._partner_ready = []
    from spire.actor import STAGES
    from spire.metrics import StageClock

    actor.clock = StageClock(STAGES)
    actor._retire = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected retire"))
    actor._fail_episode = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected fail"))

    partner_frame = next(f for f in frames if int(f.gvals[G.ACTING_SEAT]) == 1 and int(f.n_actions) > 1)
    env0 = _Env(0, 0, _StubHost(0), None, None)
    env0.main_seat = 0
    env0.seat_chars = ("IRONCLAD", "SILENT")
    env0.partner_cycles = {1: make_partner_cycle_ban(vocab)}
    env0.frame = partner_frame
    env0.partner_snap = None
    assert actor._maybe_step_partner(env0, partner_frame) is True
    assert len(actor._partner_ready) == 1
    assert actor.partner_decisions == 0
    actor._flush_partner()
    assert len(actor._partner_ready) == 0
    assert actor.partner_decisions == 1
    assert len(sent) == 1 and sent[0][0] == 0
    assert env0.partner_snap is not None and env0.frame is None


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HOST_DLL.is_file() and PARTNER_MANIFEST.is_file()),
    reason="CUDA / host / partner pool missing",
)
def test_partner_pool_cuda_graphs_and_vram_guard():
    vocab = Vocab.load(VOCAB_PATH)
    frames = [
        f for f in _collect_2p_frames(vocab, ("IRONCLAD", "DEFECT"), max_steps=60)
        if f.msg_type == 1 and int(f.n_actions) > 1
    ][:6]
    assert len(frames) >= 2

    pool_eager = PartnerPool(
        PARTNER_MANIFEST,
        characters=("IRONCLAD", "DEFECT"),
        device="cuda:0",
        use_bf16=True,
        vocab_path=VOCAB_PATH,
        catalog_path=CATALOG_PATH,
        allow_calc6r6=True,
        use_graphs=False,
    )
    pool_graph = PartnerPool(
        PARTNER_MANIFEST,
        characters=("IRONCLAD", "DEFECT"),
        device="cuda:0",
        use_bf16=True,
        vocab_path=VOCAB_PATH,
        catalog_path=CATALOG_PATH,
        allow_calc6r6=True,
        use_graphs=True,
        max_graphs_per_char=4,
        graph_min_free_mb=256,
    )
    assert pool_graph._runners["IRONCLAD"].pool is not pool_graph._runners["DEFECT"].pool
    assert pool_graph._graph_pool is None

    res_eager = pool_eager.act_batch_with_meta("DEFECT", frames, temperature=0.0, need_meta=True)
    res_graph = pool_graph.act_batch_with_meta("DEFECT", frames, temperature=0.0, need_meta=True)
    captures_before = pool_graph._runners["DEFECT"].captures
    assert captures_before >= 1
    from spire.partner_pool import _PARTNER_COARSE_TOKENS, _PARTNER_GRAPH_MAX_BATCH

    for k in pool_graph._runners["DEFECT"].graphs:
        sh = k[0] if isinstance(k, tuple) else k
        assert sh.batch == _PARTNER_GRAPH_MAX_BATCH
        assert sh.tokens in _PARTNER_COARSE_TOKENS
    res_graph2 = pool_graph.act_batch_with_meta("DEFECT", frames, temperature=0.0, need_meta=True)
    assert pool_graph._runners["DEFECT"].captures == captures_before
    for (a_e, m_e), (a_g, m_g), (a_g2, _m_g2) in zip(res_eager, res_graph, res_graph2):
        assert a_g == a_e and a_g2 == a_e
        assert abs(m_g["value"] - m_e["value"]) <= 0.05
        assert abs(m_g["pwin"] - m_e["pwin"]) <= 0.05

    # High min_free_mb must bypass capture cleanly with zero graphs captured.
    pool_guard = PartnerPool(
        PARTNER_MANIFEST,
        characters=("IRONCLAD",),
        device="cuda:0",
        use_bf16=True,
        vocab_path=VOCAB_PATH,
        catalog_path=CATALOG_PATH,
        allow_calc6r6=True,
        use_graphs=True,
        graph_min_free_mb=999999,
    )
    res_guard = pool_guard.act_batch_with_meta("IRONCLAD", frames, temperature=0.0, need_meta=True)
    assert len(res_guard) == len(frames)
    assert pool_guard._runners["IRONCLAD"].captures == 0
    assert len(pool_guard._runners["IRONCLAD"].graphs) == 0


def test_actor_record_lost_uses_actual_reset_cmd_and_partner_decisions():
    from types import SimpleNamespace
    from spire.actor import Actor, ActorConfig, ActorCounters, EpisodeJob, _Env, seed_to_wire
    from spire.partner_pool import ASK_EVERY_SEAT_BIT
    from spire.proto import ResetCmd
    from spire.schema import ViewMode

    events: list[dict] = []
    actor = object.__new__(Actor)
    actor.cfg = ActorConfig(reset_flags=268434203, max_episode_decisions=30000)
    actor.counters = ActorCounters()
    actor.on_error = events.append
    actor.policy = SimpleNamespace(version=238)

    seed = "ABCDEFGHJKLM"
    wire_seed = seed_to_wire(seed)
    canonical_chars = (3, 1)  # e.g. DEFECT+IRONCLAD
    swapped_chars = (1, 3)    # randomized seat order actually sent on RESET
    actual_flags = actor.cfg.reset_flags | ASK_EVERY_SEAT_BIT
    actual_cmd = ResetCmd(swapped_chars, 10, wire_seed, ViewMode.SEAT, 0, actual_flags, 60000)

    ep = SimpleNamespace(
        episode_id=42,
        seed=wire_seed,
        characters=swapped_chars,
        actions=[0, 1, 2, 0],  # 4 answered steps (2 main + 2 partner)
        unanswered=1,           # + 1 unanswered partner step = 5 sent
    )
    host = SimpleNamespace(last_episode=ep)
    env = _Env(0, 7, host, None, None)
    env.job = EpisodeJob(characters=canonical_chars, lineup="DEFECT+IRONCLAD", ascension=10, seed=seed)
    env.reset_cmd = actual_cmd
    env.decisions = 2
    env.partner_decisions = 3

    actor._record_lost(env, RuntimeError("timeout"))
    assert actor.counters.lost_recorded == 1
    assert len(events) == 1
    rec = events[0]
    assert rec["kind"] == "lost"
    assert rec["characters"] == list(swapped_chars)
    assert rec["reset_flags"] == actual_flags
    assert rec["decisions"] == 2
    assert rec["actions"] == [0, 1, 2, 0]
    assert rec["unanswered"] == 1


def test_actor_extend_busy_deadlines():
    from spire.actor import Actor, _Env, _INF

    actor = object.__new__(Actor)
    e_busy_fin = _Env(0, 0, None, None, None)
    e_busy_fin.deadline = 100.0
    e_busy_inf = _Env(1, 1, None, None, None)
    e_busy_inf.deadline = _INF
    e_idle = _Env(2, 2, None, None, None)
    e_idle.deadline = 50.0
    actor._all = [e_busy_fin, e_busy_inf, e_idle]
    actor._busy = {0, 1}

    actor._extend_busy_deadlines(1.0)
    assert e_busy_fin.deadline == 100.0
    assert e_busy_inf.deadline == _INF
    assert e_idle.deadline == 50.0

    actor._extend_busy_deadlines(12.5)
    assert e_busy_fin.deadline == 112.5
    assert e_busy_inf.deadline == _INF
    assert e_idle.deadline == 50.0


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HOST_DLL.is_file() and SILENT_SYNCED.is_file()),
    reason="CUDA / host / checkpoint missing",
)
def test_torch_policy_launch_encoded_captures_graph():
    from spire.actor import TorchPolicy

    vocab = Vocab.load(VOCAB_PATH)
    frames = [
        f for f in _collect_2p_frames(vocab, ("SILENT", "IRONCLAD"), max_steps=60)
        if f.msg_type == 1 and int(f.gvals[G.ACTING_SEAT]) == 0 and int(f.n_actions) > 1
    ][:4]
    assert len(frames) >= 2
    net, tok, _, _ = load_policy_net(
        SILENT_SYNCED, device="cuda:0", weights="ema", vocab_path=VOCAB_PATH, catalog_path=CATALOG_PATH
    )
    net.eval()
    pol = TorchPolicy(net, tok, use_graphs=True, ctde=True)
    enc = tok.encode_batch(frames, sort=True)
    n_act = np.array([int(f.n_actions) for f in frames], dtype=np.int64)
    priv = np.zeros((len(frames), 32), dtype=np.float32)
    h = pol.launch_encoded(enc, 0, len(frames), n_act, priv_ally=priv)
    out = pol.finish(h)
    assert pol.runner is not None and pol.runner.captures >= 1
    assert out.actions.shape == (len(frames),)


def test_compile_no_grad_helper_falls_back_on_sources_error(monkeypatch):
    import spire.model as sm

    calls = {"comp": 0, "eager": 0}

    def fake_compile(fn, dynamic=True, backend="inductor"):
        def _comp(x, mode="ok"):
            calls["comp"] += 1
            if mode == "sources":
                raise AssertionError("sources must not be empty for symbol s51")
            if mode == "other":
                raise AssertionError("unrelated bug")
            return fn(x)
        return _comp

    monkeypatch.setattr(sm.torch, "compile", fake_compile)

    def _eager_fn(x, mode="ok"):
        calls["eager"] += 1
        return x + 1

    wrapped = sm._compile_no_grad_helper(_eager_fn, name="_c_test_helper")
    with pytest.raises(AssertionError, match="unrelated bug"):
        wrapped(1, mode="other")
    assert calls == {"comp": 1, "eager": 0}

    with pytest.warns(RuntimeWarning, match="_c_test_helper"):
        assert wrapped(2, mode="sources") == 3
    assert calls == {"comp": 2, "eager": 1}

    # Permanent fallback: subsequent calls bypass compiled path entirely.
    assert wrapped(5, mode="ok") == 6
    assert calls == {"comp": 2, "eager": 2}


def test_torch_policy_eager_uses_no_grad_and_forwards_flags():
    from spire.actor import TorchPolicy
    from spire.model import BatchFastFlags

    seen: dict = {}

    class _StubNet(SpireNet):
        def __init__(self):
            torch.nn.Module.__init__(self)

        def forward(self, batch, *, flags=None):
            seen["inference_mode"] = torch.is_inference_mode_enabled()
            seen["grad_enabled"] = torch.is_grad_enabled()
            seen["flags"] = flags
            return {
                "logits": torch.zeros((2, 4), dtype=torch.float32),
                "value": torch.zeros((2,), dtype=torch.float32),
            }

    pol = object.__new__(TorchPolicy)
    pol.net = _StubNet()
    pol._fwd = pol.net
    pol.device = torch.device("cpu")
    pol.dtype = torch.float32
    pol.cuda = False
    pol.include_pwin = False

    fl = BatchFastFlags(has_multiseat=False, has_crystal=False, has_map_nodes=False, has_noncombat_macro=False)
    lv = pol._eager({"dummy": torch.zeros((2, 1))}, None, flags=fl)
    assert lv.shape == (2, 5)
    assert seen["inference_mode"] is False
    assert seen["grad_enabled"] is False
    assert seen["flags"] == fl


def test_silent_2p_disable_plans_optimizer_repartition(tmp_path: Path):
    from spire.plan_migration import PLAN_PARAM_KEYS

    cfg = load_config(SILENT_L4_CFG)
    vocab, catalog = load_vocab(cfg)
    tok = Tokenizer(vocab, cfg.tokenizer, native=False)

    # Synthetic 14-group checkpoint (pre-u232 plan_lr_mult=5.0, old lr_mults 8.0/5.0/10.0)
    assert cfg.ppo.ctde_critic is not None
    ppo_14 = dataclasses.replace(
        cfg.ppo,
        bf16=False,
        lr=2.5e-5,
        ally_coop_v1_lr_mult=8.0,
        specialist_v2_lr_mult=5.0,
        ctde_critic=dataclasses.replace(cfg.ppo.ctde_critic, lr_mult=10.0),
        plans=dataclasses.replace(cfg.ppo.plans, plan_lr_mult=5.0),
    )
    net_14 = SpireNet(tok.layout, cfg.model.config(), catalog)
    learner_14 = Learner(net_14, tok, ppo_14, device=torch.device("cpu"), fast=False, plan_k=cfg.model.plan_slots)
    assert len(learner_14.opt.param_groups) == 14
    assert any(g.get("plan") for g in learner_14.opt.param_groups)

    orig_moments: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for idx, (n, p) in enumerate((n, p) for n, p in net_14.named_parameters() if p.requires_grad):
        ea = torch.full_like(p, float(idx + 1) * 1e-4)
        es = torch.full_like(p, float(idx + 1) * 1e-6)
        learner_14.opt.state[p] = {
            "step": torch.tensor(42.0),
            "exp_avg": ea.clone(),
            "exp_avg_sq": es.clone(),
        }
        orig_moments[n] = (ea, es)

    ckpt_14 = tmp_path / "silent_14g.pt"
    learner_14.save(ckpt_14)

    ppo = dataclasses.replace(cfg.ppo, bf16=False)
    net = SpireNet(tok.layout, cfg.model.config(), catalog)
    learner = Learner(net, tok, ppo, device=torch.device("cpu"), fast=False, plan_k=cfg.model.plan_slots)
    learner.load(ckpt_14, allow_config_change=True)
    assert len(learner.opt.param_groups) == 13
    assert not any(g.get("plan") for g in learner.opt.param_groups)
    for g in learner.opt.param_groups:
        if g.get("ally_coop_v1"):
            assert g["lr_mult"] == pytest.approx(cfg.ppo.ally_coop_v1_lr_mult)
            assert g["lr"] == pytest.approx(cfg.ppo.lr * cfg.ppo.ally_coop_v1_lr_mult)
        elif g.get("specialist_v2"):
            assert g["lr_mult"] == pytest.approx(cfg.ppo.specialist_v2_lr_mult)
            assert g["lr"] == pytest.approx(cfg.ppo.lr * cfg.ppo.specialist_v2_lr_mult)
        elif g.get("ctde_critic"):
            assert g["lr_mult"] == pytest.approx(cfg.ppo.ctde_critic.lr_mult)
            assert g["lr"] == pytest.approx(cfg.ppo.lr * cfg.ppo.ctde_critic.lr_mult)
        elif not g.get("critic"):
            assert g["lr"] == pytest.approx(cfg.ppo.lr * g.get("lr_mult", 1.0))

    # Plan params must now reside in trunk no-decay (index 1), and every param's AdamW moments must match bit-for-bit
    req = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    name_by_id = {id(p): n for n, p in req}
    trunk_other_names = {name_by_id[id(p)] for p in learner.opt.param_groups[1]["params"]}
    for pn in PLAN_PARAM_KEYS:
        if pn in orig_moments:
            assert pn in trunk_other_names
    for n, p in req:
        ea, es = orig_moments[n]
        new_st = learner.opt.state.get(p)
        assert new_st is not None, f"missing AdamW state on {n}"
        assert torch.equal(new_st["exp_avg"], ea), f"AdamW state drift on {n}.exp_avg"
        assert torch.equal(new_st["exp_avg_sq"], es), f"AdamW state drift on {n}.exp_avg_sq"

    # Also verify live synced checkpoint (already 13-group) loads cleanly with updated lr_mult/lr
    if SILENT_SYNCED.is_file():
        net_live = SpireNet(tok.layout, cfg.model.config(), catalog)
        learner_live = Learner(net_live, tok, ppo, device=torch.device("cpu"), fast=False, plan_k=cfg.model.plan_slots)
        learner_live.load(SILENT_SYNCED, allow_config_change=True)
        assert len(learner_live.opt.param_groups) == 13
        assert not any(g.get("plan") for g in learner_live.opt.param_groups)
        for g in learner_live.opt.param_groups:
            if g.get("ally_coop_v1"):
                assert g["lr_mult"] == pytest.approx(2.0)
                assert g["lr"] == pytest.approx(2.4e-5)
            elif g.get("specialist_v2"):
                assert g["lr_mult"] == pytest.approx(2.0)
                assert g["lr"] == pytest.approx(2.4e-5)
            elif g.get("ctde_critic"):
                assert g["lr_mult"] == pytest.approx(3.0)
                assert g["lr"] == pytest.approx(3.6e-5)
            elif not g.get("critic"):
                assert g["lr"] == pytest.approx(1.2e-5 * g.get("lr_mult", 1.0))


def test_plan_p_free_annealing_and_learner_compat(tmp_path: Path):
    from spire.plans import PlanConfig, plan_p_free_at

    base = PlanConfig(file="configs/silent_shiv_v01150.json", p_free=0.7)
    assert plan_p_free_at(base, 0) == pytest.approx(0.7)
    assert plan_p_free_at(base, 500) == pytest.approx(0.7)

    fade = PlanConfig(
        file="configs/silent_shiv_v01150.json",
        p_free=0.7,
        p_free_end=1.0,
        p_free_start_update=225,
        p_free_fade_updates=200,
    )
    assert plan_p_free_at(fade, 0) == pytest.approx(0.7)
    assert plan_p_free_at(fade, 225) == pytest.approx(0.7)
    assert plan_p_free_at(fade, 275) == pytest.approx(0.775)
    assert plan_p_free_at(fade, 325) == pytest.approx(0.85)
    assert plan_p_free_at(fade, 425) == pytest.approx(1.0)
    assert plan_p_free_at(fade, 500) == pytest.approx(1.0)

    off = PlanConfig(file="", p_free=0.7, p_free_end=1.0, p_free_start_update=225, p_free_fade_updates=200)
    assert plan_p_free_at(off, 425) == pytest.approx(0.7)

    cfg = load_config(SILENT_L4_CFG)
    vocab, catalog = load_vocab(cfg)
    tok = Tokenizer(vocab, cfg.tokenizer, native=False)
    ppo_base = dataclasses.replace(cfg.ppo, bf16=False, plans=base)
    d_base = ppo_base.to_dict()
    assert "p_free_end" not in d_base["plans"]
    assert "p_free_fade_updates" not in d_base["plans"]
    assert "p_free_start_update" not in d_base["plans"]

    net1 = SpireNet(tok.layout, cfg.model.config(), catalog)
    l1 = Learner(net1, tok, ppo_base, device=torch.device("cpu"), fast=False, plan_k=cfg.model.plan_slots)
    ckpt = tmp_path / "plans_fade_compat.pt"
    l1.save(ckpt)

    ppo_fade = dataclasses.replace(cfg.ppo, bf16=False, plans=fade)
    net2 = SpireNet(tok.layout, cfg.model.config(), catalog)
    l2 = Learner(net2, tok, ppo_fade, device=torch.device("cpu"), fast=False, plan_k=cfg.model.plan_slots)
    l2.load(ckpt, allow_config_change=False)
    assert l2.updates == 0
