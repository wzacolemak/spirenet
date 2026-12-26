#!/usr/bin/env python3
"""Convert a slim EMA SpireNet checkpoint into a full format=1 latest.pt ready for --resume.

Preserves all matching EMA tensors into both ``model`` and ``ema``, extends ``plan_*_emb`` rows
with zeros when target ``plan_slots`` > source ``plan_slots``, initializes zero-init new modules
(such as ``silent_shiv_v1``) cleanly from the target ``SpireNet`` constructor, builds an exact
matching empty AdamW optimizer state, writes ``extra`` via ``spire.train.checkpoint_extra``, and
self-verifies reload with ``torch.load(..., weights_only=True)`` and ``Learner.load(...)``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PY_ROOT = Path(__file__).resolve().parents[1]
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from spire import critic as critic_mod  # noqa: E402
from spire.learner import Learner, _param_groups  # noqa: E402
from spire.model import ModelConfig, SpireNet  # noqa: E402
from spire.tokenize import Tokenizer  # noqa: E402
from spire.train import checkpoint_extra, load_config, load_vocab  # noqa: E402


def _extend_plan_rows(state: dict[str, torch.Tensor], target_sd: dict[str, torch.Tensor]) -> list[str]:
    notes: list[str] = []
    for k, dst in target_sd.items():
        if k not in state:
            continue
        src = state[k]
        if src.shape == dst.shape:
            continue
        if len(src.shape) == 2 and len(dst.shape) == 2 and src.shape[1] == dst.shape[1] and dst.shape[0] > src.shape[0]:
            if any(tok in k for tok in ("plan_cond_emb", "plan_global_emb", "plan_post_emb")):
                merged = torch.zeros_like(dst)
                merged[: src.shape[0]].copy_(src.to(dtype=dst.dtype))
                state[k] = merged
                notes.append(f"extended {k}: {tuple(src.shape)} -> {tuple(dst.shape)}")
    return notes


def _extend_relic_mech_cols(state: dict[str, torch.Tensor], target_sd: dict[str, torch.Tensor]) -> list[str]:
    notes: list[str] = []
    for k in ("relic_mech.global_in.weight", "relic_mech.global_post.weight"):
        if k not in state or k not in target_sd:
            continue
        src = state[k]
        dst = target_sd[k]
        if src.shape == dst.shape:
            continue
        if src.ndim == 2 and dst.ndim == 2 and src.shape[0] == dst.shape[0] and dst.shape[1] > src.shape[1]:
            merged = torch.zeros_like(dst)
            merged[:, : src.shape[1]].copy_(src.to(dtype=dst.dtype))
            state[k] = merged
            notes.append(f"extended {k}: {tuple(src.shape)} -> {tuple(dst.shape)}")
    return notes


def _build_empty_optimizer_state(net: SpireNet, cfg: Any) -> dict[str, Any]:
    ppo = cfg.ppo
    if ppo.critic is not None:
        groups = critic_mod.optimizer_groups(
            net,
            ppo.weight_decay,
            ppo.critic.lr,
            public_inputs_v2_lr_mult=ppo.public_inputs_v2_lr_mult,
            fool_mech_lr_mult=ppo.fool_mech_lr_mult,
            crystal_mech_lr_mult=ppo.crystal_mech_lr_mult,
            class_deck_mech_lr_mult=ppo.class_deck_mech_lr_mult,
            ally_coop_v1_lr_mult=ppo.ally_coop_v1_lr_mult,
            specialist_v2_lr_mult=ppo.specialist_v2_lr_mult,
        )
    else:
        plan_lr_mult = ppo.plans.plan_lr_mult if ppo.plans.on else 1.0
        ctde_lr_mult = ppo.ctde_critic.lr_mult if ppo.ctde_critic is not None else 1.0
        groups = _param_groups(
            net,
            ppo.weight_decay,
            plan_lr_mult=plan_lr_mult,
            public_inputs_v2_lr_mult=ppo.public_inputs_v2_lr_mult,
            fool_mech_lr_mult=ppo.fool_mech_lr_mult,
            crystal_mech_lr_mult=ppo.crystal_mech_lr_mult,
            class_deck_mech_lr_mult=ppo.class_deck_mech_lr_mult,
            ally_coop_v1_lr_mult=ppo.ally_coop_v1_lr_mult,
            specialist_v2_lr_mult=ppo.specialist_v2_lr_mult,
            ctde_critic_lr_mult=ctde_lr_mult,
        )
    opt = torch.optim.AdamW(groups, lr=ppo.lr, betas=ppo.betas, eps=ppo.adam_eps, fused=False)
    for g in opt.param_groups:
        if not g.get("critic"):
            g["lr"] = float(ppo.lr * g.get("lr_mult", 1.0))
    return opt.state_dict()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True, help="Input migrated slim EMA checkpoint (.pt)")
    ap.add_argument("--out", required=True, help="Output full format=1 checkpoint (ckpt/latest.pt)")
    ap.add_argument("--run-config", required=True, help="Target train config JSON")
    ap.add_argument("--vocab", default=None, help="Override target vocab.json (default: from run config)")
    ap.add_argument("--catalog", default=None, help="Override target catalog.json (default: from run config)")
    ap.add_argument("--skip-verify", action="store_true", help="Skip CPU Learner.load self-verification")
    ap.add_argument("--preserve-counters", action="store_true", help="Preserve counters/ret_moments/model/ema from full checkpoint during in-place module upgrade")
    args = ap.parse_args()

    ck = torch.load(Path(args.inp), map_location="cpu", weights_only=True)
    ema_in: dict[str, torch.Tensor] = dict(ck["ema"])
    model_in: dict[str, torch.Tensor] = dict(ck["model"]) if (args.preserve_counters and "model" in ck) else ema_in
    extra_in: dict[str, Any] = dict(ck.get("extra") or {})

    cfg = load_config(args.run_config)
    if args.vocab is not None and args.catalog is not None:
        from spire.vocab import Catalog, Vocab

        vocab = Vocab.load(args.vocab)
        catalog = Catalog.load(args.catalog, vocab)
    else:
        vocab, catalog = load_vocab(cfg)

    tok = Tokenizer(vocab, cfg.tokenizer, native=False)
    mcfg: ModelConfig = cfg.model.config()
    net = SpireNet(tok.layout, mcfg, catalog)
    target_sd = net.state_dict()

    ext_notes = _extend_plan_rows(ema_in, target_sd) + _extend_relic_mech_cols(ema_in, target_sd)
    if model_in is not ema_in:
        _extend_plan_rows(model_in, target_sd)
        _extend_relic_mech_cols(model_in, target_sd)

    allowed_new_prefixes = (
        "silent_shiv_v1.",
        "synergy_draft_v1.",
        "ally_coop_v1.",
        "draw_top_select_v1.",
        "dominated_and_power_first_v1.",
        "enchant_select_v1.",
        "pile_forecast_v2.",
        "macro_obs_v1.pubrun_fix_v1.",
        "calc6r6_inputs_v1.",
        "ctde_critic_v1.",
    )
    merged_model: dict[str, torch.Tensor] = {}
    merged_ema: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    mismatched: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for k, dst in target_sd.items():
        if k in ema_in:
            src_e = ema_in[k]
            src_m = model_in.get(k, src_e)
            if src_e.shape != dst.shape or src_m.shape != dst.shape:
                mismatched.append((k, tuple(src_e.shape), tuple(dst.shape)))
                merged_model[k] = dst.clone()
                merged_ema[k] = dst.clone()
            else:
                merged_model[k] = src_m.to(dtype=dst.dtype).clone()
                merged_ema[k] = src_e.to(dtype=dst.dtype).clone()
        else:
            missing.append(k)
            merged_model[k] = dst.clone()
            merged_ema[k] = dst.clone()
    unexpected = sorted(k for k in ema_in if k not in target_sd)

    if mismatched:
        print(f"ERROR: shape mismatches: {mismatched}", file=sys.stderr)
        return 2
    bad_missing = [k for k in missing if not k.startswith(allowed_new_prefixes)]
    if bad_missing:
        print(f"ERROR: missing unexpected keys ({len(bad_missing)}): {bad_missing[:20]}", file=sys.stderr)
        return 3
    if unexpected:
        print(f"ERROR: unexpected keys in source ({len(unexpected)}): {unexpected[:20]}", file=sys.stderr)
        return 4
    for n in ext_notes:
        print("INFO:", n)

    rules_mode = cfg.tokenizer.rules_mode
    if args.preserve_counters and "counters" in ck:
        counters: dict[str, Any] = dict(ck["counters"])
        ret_moments: dict[str, Any] = dict(ck.get("ret_moments") or {"n": 0, "mean": 0.0, "m2": 0.0})
        rng_state: dict[str, Any] = dict(ck["rng"]) if "rng" in ck else {
            "torch": torch.get_rng_state(),
            "numpy": np.random.default_rng(cfg.seed).bit_generator.state,
        }
    else:
        counters = {
            "version": 0,
            "updates": 0,
            "samples_seen": 0,
            "ema_steps": 0,
            "negative_staleness_samples": 0,
        }
        if rules_mode != "mask":
            counters["rules"] = {"mode": rules_mode, "free_first_update": 0 if rules_mode == "free" else None}
        ret_moments = {"n": 0, "mean": 0.0, "m2": 0.0}
        rng_state = {
            "torch": torch.get_rng_state(),
            "numpy": np.random.default_rng(cfg.seed).bit_generator.state,
        }
    extra_out = checkpoint_extra(cfg, vocab, catalog)
    for k in ("vocab_migration_from", "vocab_migration_diff"):
        if k in extra_in:
            extra_out[k] = extra_in[k]

    net.load_state_dict(merged_model, strict=True)
    opt_state = _build_empty_optimizer_state(net, cfg)

    out_ck = {
        "format": 1,
        "config": cfg.ppo.to_dict(),
        "model": merged_model,
        "ema": merged_ema,
        "optimizer": opt_state,
        "counters": counters,
        "ret_moments": ret_moments,
        "rng": rng_state,
        "extra": extra_out,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, out_path)
    print(
        f"Wrote warm-start checkpoint: {out_path} "
        f"(total_keys={len(merged_model)}, copied={len(merged_model) - len(missing)}, new={len(missing)}, "
        f"unexpected={len(unexpected)}, updates={counters.get('updates')}, preserve={bool(args.preserve_counters)})"
    )

    if args.skip_verify:
        pass
    else:
        reloaded = torch.load(out_path, map_location="cpu", weights_only=True)
        assert reloaded["format"] == 1
        verify_net = SpireNet(tok.layout, mcfg, catalog)
        verify_learner = Learner(
            verify_net,
            tok,
            cfg.ppo,
            device=torch.device("cpu"),
            fast=False,
            plan_k=cfg.model.config().plan_slots,
        )
        loaded_extra = verify_learner.load(out_path, allow_config_change=True)
        assert loaded_extra["vocab_hash"] == vocab.hash
        assert loaded_extra["catalog_hash"] == (0 if catalog is None else catalog.hash)
        print("SELF-VERIFY OK: weights_only=True reload + CPU Learner.load() passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
