"""Frozen per-character SpireNet partner pool for decentralized 2P async-race runs.

Loads v0.115.0 migrated checkpoints listed in ``partner_pool_v01150.json``, freezes
all parameters in eval mode, and serves strictly local per-seat inference with zero
cross-seat state sharing or communication.
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from .cycle import CycleBan
from .model import GraphRunner, batch_fast_flags_from_samples, compile_spire_net
from .proto import Frame
from .removal import load_rule
from .schema import ResetFlag
from .tokenize import BatchShape, Sample, Tokenizer, batch_to
from .vocab import Vocab

DEFAULT_MANIFEST = Path("/home/colemak/projects/spire2advisor/checkpoints/partner_pool_v01150.json")
DEFAULT_VOCAB = Path("/home/colemak/projects/spire2advisor/spirenet-2p/host/vocab/vocab.json")
DEFAULT_CATALOG = Path("/home/colemak/projects/spire2advisor/spirenet-2p/host/vocab/catalog.json")
DEFAULT_REMOVAL_RATINGS = Path("/home/colemak/projects/spire2advisor/spirenet-2p/py/configs/removal-ratings-v01150.json")
EXTRA_TOKEN_BUCKETS: tuple[int, ...] = (512, 640, 768)
ASK_EVERY_SEAT_BIT = 1 << 6  # erratum H5 bit 6: each seat casts its own map/shared-event vote
_PARTNER_GRAPH_MAX_BATCH = 16
_PARTNER_EAGER_MAX_BATCH = 16
_PARTNER_MAX_GRAPHS_PER_CHAR = 16
_PARTNER_GRAPH_MIN_FREE_MB = 5120
_PARTNER_COARSE_TOKENS: tuple[int, ...] = (64, 192, 384, 512, 768)


def _coarse_partner_tokens(t: int) -> int:
    for b in _PARTNER_COARSE_TOKENS:
        if t <= b:
            return b
    return t


@dataclass(frozen=True)
class PartnerConfig:
    """Configuration for frozen per-character teammates in multi-seat async-race training."""

    manifest: str = ""
    main_character: str = "SILENT"
    temperature: float = 0.0
    randomize_seats: bool = True
    seat_view: bool = True
    device: str = ""
    use_bf16: bool = True
    seed: int = 20261225

    def __post_init__(self) -> None:
        assert isinstance(self.manifest, str), f"partner.manifest must be str, got {self.manifest!r}"
        assert isinstance(self.main_character, str) and bool(self.main_character.strip()), \
            f"partner.main_character must be non-empty str, got {self.main_character!r}"
        assert math.isfinite(self.temperature) and self.temperature >= 0.0, \
            f"partner.temperature must be finite >= 0, got {self.temperature!r}"
        assert isinstance(self.randomize_seats, bool), f"partner.randomize_seats must be bool"
        assert isinstance(self.seat_view, bool), f"partner.seat_view must be bool"
        assert isinstance(self.device, str), f"partner.device must be str"
        assert isinstance(self.use_bf16, bool), f"partner.use_bf16 must be bool"
        assert isinstance(self.seed, int) and not isinstance(self.seed, bool), f"partner.seed must be int"

    @property
    def on(self) -> bool:
        return bool(self.manifest)


def make_partner_cycle_ban(vocab: Vocab, removal_ratings: str | Path | None = None) -> CycleBan:
    """Build a per-seat ``CycleBan`` matching v2.2 checkpoints (free removal mode)."""
    removal = None
    if removal_ratings is not None:
        rp = Path(removal_ratings)
        if not rp.is_file():
            alt = DEFAULT_REMOVAL_RATINGS.parent / rp.name
            if alt.is_file():
                rp = alt
        if rp.is_file():
            removal = load_rule(vocab, rp)
    return CycleBan(
        vocab,
        commit_select=True,
        removal=removal,
        mode="free",
        mask_dominated_potion_discard=True,
        mask_reward_relic_before_card=True,
    )


def _extend_buckets(
    tok: Tokenizer,
    vocab: Vocab,
    extra: Sequence[int] = EXTRA_TOKEN_BUCKETS,
    *,
    allow_calc6r6: bool = False,
) -> Tokenizer:
    cur = tuple(tok.config.token_buckets)
    add = tuple(b for b in extra if b > max(cur))
    need_c6r6 = bool(allow_calc6r6 and not tok.config.calc6r6_inputs)
    if not add and not need_c6r6:
        return tok
    updates: dict[str, object] = {}
    if add:
        updates["token_buckets"] = cur + add
    if need_c6r6:
        updates["calc6r6_inputs"] = True
    cfg = dataclasses.replace(tok.config, **updates)
    return Tokenizer(vocab, cfg)


class PartnerPool:
    """Read-only pool of frozen per-character ``(SpireNet, Tokenizer)`` policies."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        *,
        characters: Sequence[str] | None = None,
        device: str = "cpu",
        use_bf16: bool | None = None,
        vocab_path: str | Path = DEFAULT_VOCAB,
        catalog_path: str | Path = DEFAULT_CATALOG,
        allow_calc6r6: bool = False,
        use_graphs: bool = True,
        max_graphs_per_char: int = _PARTNER_MAX_GRAPHS_PER_CHAR,
        graph_min_free_mb: int = _PARTNER_GRAPH_MIN_FREE_MB,
        compile_model: bool = False,
        graph_max_batch: int = _PARTNER_GRAPH_MAX_BATCH,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.vocab_path = Path(vocab_path)
        self.catalog_path = Path(catalog_path)
        self.device = torch.device(device)
        self.use_bf16 = (self.device.type == "cuda") if use_bf16 is None else bool(use_bf16)
        self.allow_calc6r6 = bool(allow_calc6r6)
        self.use_graphs = bool(use_graphs and self.device.type == "cuda")
        self.compile_model = bool(compile_model and self.device.type == "cuda")
        self.graph_max_batch = max(8, int(graph_max_batch))
        self.max_graphs_per_char = int(max_graphs_per_char)
        self.graph_min_free_mb = int(graph_min_free_mb)
        self.vocab = Vocab.load(self.vocab_path)

        raw_manifest: Mapping[str, dict] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        selected = list(raw_manifest.keys()) if characters is None else [c.upper() for c in characters]
        missing = [c for c in selected if c not in raw_manifest]
        if missing:
            raise ValueError(f"characters not found in {self.manifest_path}: {missing}")

        self.manifest = {c: dict(raw_manifest[c]) for c in selected}
        flags_set = {int(entry["actor_reset_flags"]) for entry in self.manifest.values()}
        if len(flags_set) != 1:
            raise ValueError(f"incompatible actor_reset_flags across partners: {flags_set}")
        self.reset_flags = next(iter(flags_set)) | (int(ResetFlag.CALC6R6_TRUTH) if self.allow_calc6r6 else 0)

        from .evalpanel import load_policy_net

        self._models: dict[str, tuple[torch.nn.Module, Tokenizer, int]] = {}
        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_graphs else None
        self._runners: dict[str, GraphRunner] = {}
        self._caps: dict[str, dict[tuple[int, int], BatchShape]] = {c: {} for c in selected} if self.use_graphs else {}
        graph_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        for char in selected:
            entry = self.manifest[char]
            ckpt_path = Path(entry["path"])
            net, tok, ver, _ = load_policy_net(
                ckpt_path,
                device=str(self.device),
                weights="ema",
                vocab_path=self.vocab_path,
                catalog_path=self.catalog_path,
            )
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            tok = _extend_buckets(tok, self.vocab, allow_calc6r6=self.allow_calc6r6)
            if self.compile_model:
                net = compile_spire_net(net).eval()
            self._models[char] = (net, tok, ver)
            if self.use_graphs:
                self._runners[char] = GraphRunner(
                    net,
                    tok,
                    max_graphs=self.max_graphs_per_char,
                    dtype=graph_dtype,
                    pool=self._graph_pool,
                    min_free_mb=self.graph_min_free_mb,
                )

    @property
    def characters(self) -> tuple[str, ...]:
        return tuple(self._models.keys())

    def tokenizer(self, char_name: str) -> Tokenizer:
        return self._models[char_name.upper()][1]

    def _grow_shape(self, key: str, runner: GraphRunner, sub_samples: Sequence[Sample]) -> BatchShape:
        nat = runner.shape_for(sub_samples)
        need = BatchShape(
            max(self.graph_max_batch, nat.batch),
            _coarse_partner_tokens(nat.tokens),
            nat.actions,
            nat.kids,
            nat.vars,
            nat.edges,
            nat.rows,
        )
        caps = self._caps[key]
        ck = (need.batch, need.tokens)
        cap = caps.get(ck)
        if cap is None or not cap.fits(need):
            if cap is not None:
                runner.drop_shape(cap)
            cap = need if cap is None else BatchShape(*(max(a, b) for a, b in zip(cap.astuple(), need.astuple())))
            caps[ck] = cap
        return cap

    def version(self, char_name: str) -> int:
        return self._models[char_name.upper()][2]

    def act(
        self,
        char_name: str,
        frame: Frame,
        *,
        cycle_ban: CycleBan | None = None,
        rng: np.random.Generator | None = None,
        temperature: float = 0.0,
    ) -> int:
        """Select one legal action index for ``char_name`` from its own SEAT-view frame."""
        action, _meta = self.act_with_meta(
            char_name,
            frame,
            cycle_ban=cycle_ban,
            rng=rng,
            temperature=temperature,
        )
        return action

    def act_with_meta(
        self,
        char_name: str,
        frame: Frame,
        *,
        cycle_ban: CycleBan | None = None,
        rng: np.random.Generator | None = None,
        temperature: float = 0.0,
    ) -> tuple[int, dict[str, float]]:
        """Select one legal action and return training-only partner evaluation metadata.

        On forced single-action frames (``n_actions == 1``), skips the forward pass and returns
        ``{"has_net": 0.0}``.
        """
        return self.act_batch_with_meta(
            char_name,
            (frame,),
            cycle_bans=(cycle_ban,),
            rng=rng,
            temperature=temperature,
            need_meta=True,
        )[0]

    def act_batch_with_meta(
        self,
        char_name: str,
        frames: Sequence[Frame],
        *,
        cycle_bans: Sequence[CycleBan | None] | None = None,
        rng: np.random.Generator | None = None,
        temperature: float = 0.0,
        need_meta: bool = True,
    ) -> list[tuple[int, dict[str, float]]]:
        """Batched per-character partner inference using bucket grouping and optional CUDA Graphs."""
        if not frames:
            return []
        key = char_name.upper()
        if key not in self._models:
            raise KeyError(f"character {char_name!r} is not loaded in PartnerPool ({self.characters})")
        if cycle_bans is not None and len(cycle_bans) != len(frames):
            raise ValueError(f"cycle_bans length {len(cycle_bans)} != frames length {len(frames)}")
        for fr in frames:
            if int(fr.n_actions) <= 0:
                raise ValueError(f"OBS frame has no legal actions (n_actions={int(fr.n_actions)})")

        net, tok, _ = self._models[key]
        runner = self._runners.get(key)
        enc = tok.encode_batch(frames, sort=False)
        samples = enc.samples()
        cbs: list[CycleBan | None] = list(cycle_bans) if cycle_bans is not None else [None] * len(frames)

        results: list[tuple[int, dict[str, float]] | None] = [None] * len(frames)
        active: list[int] = []
        for i, (fr, cb) in enumerate(zip(frames, cbs)):
            if cb is not None:
                cb.observe(fr, samples[i])
            if int(fr.n_actions) == 1:
                if cb is not None:
                    cb.record(fr, 0)
                results[i] = (0, {"has_net": 0.0})
            else:
                active.append(i)

        if not active:
            return [r for r in results if r is not None]

        buckets = tok.bucket_of(enc.n_tokens)
        by_bucket: dict[int, list[int]] = {}
        for i in active:
            bk = _coarse_partner_tokens(int(buckets[i])) if runner is not None else int(buckets[i])
            by_bucket.setdefault(bk, []).append(i)

        max_bs = self.graph_max_batch if runner is not None else _PARTNER_EAGER_MAX_BATCH
        gen = rng if rng is not None else np.random.default_rng()
        for bucket_indices in by_bucket.values():
            for off in range(0, len(bucket_indices), max_bs):
                chunk_idx = bucket_indices[off : off + max_bs]
                sub_samples = [samples[i] for i in chunk_idx]
                n = len(sub_samples)
                flags = batch_fast_flags_from_samples(sub_samples, tok.layout)

                out: Mapping[str, torch.Tensor] | None = None
                if runner is not None:
                    shape = self._grow_shape(key, runner, sub_samples)
                    batch_cpu = tok.collate(sub_samples, shape=shape)
                    try:
                        out = runner.run(batch_cpu, shape, n, clone=False, flags=flags)
                    except RuntimeError as e:
                        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
                            torch.cuda.empty_cache()
                            out = None
                        else:
                            raise

                if out is None:
                    batch = batch_to(tok.collate(sub_samples), self.device, non_blocking=False)
                    with torch.inference_mode():
                        if self.device.type == "cuda" and self.use_bf16:
                            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                                out = net(batch, flags=flags)
                        else:
                            out = net(batch, flags=flags)

                logits_np = out["logits"][:n].float().cpu().numpy()
                if need_meta:
                    scalars_np = (
                        torch.stack(
                            (
                                out["value"][:n].float(),
                                torch.sigmoid(out["pwin_logit"][:n].float()),
                                out["floors_pred"][:n].float(),
                                out["hp_pred"][:n].float(),
                            ),
                            dim=1,
                        )
                        .cpu()
                        .numpy()
                    )
                else:
                    scalars_np = None

                for r, orig_i in enumerate(chunk_idx):
                    fr = frames[orig_i]
                    cb = cbs[orig_i]
                    n_actions = int(fr.n_actions)
                    logits = logits_np[r, :n_actions].copy()
                    if not np.all(np.isfinite(logits)):
                        finite = np.isfinite(logits)
                        if not finite.any():
                            raise RuntimeError(f"non-finite logits for all {n_actions} legal actions ({key})")
                        logits = np.where(finite, logits, -1e30)

                    if cb is not None and cb.active_bans:
                        masked = logits.copy()
                        for b in cb.active_bans:
                            if 0 <= b < n_actions:
                                masked[b] = -np.inf
                        if np.any(np.isfinite(masked)):
                            logits = masked

                    norm_ent = 0.0
                    if need_meta:
                        finite_mask = np.isfinite(logits)
                        n_fin = int(finite_mask.sum())
                        if n_fin > 1:
                            z = np.where(finite_mask, logits - float(np.max(logits[finite_mask])), -np.inf)
                            ez = np.where(finite_mask, np.exp(z), 0.0)
                            ez_sum = float(ez.sum())
                            if np.isfinite(ez_sum) and ez_sum > 0.0:
                                p_ent = ez[finite_mask] / ez_sum
                                h_val = float(-np.sum(p_ent * np.log(np.maximum(p_ent, 1e-12))))
                                norm_ent = float(np.clip(h_val / math.log(float(n_fin)), 0.0, 1.0))

                    if temperature <= 0.0:
                        action = int(np.argmax(logits))
                    else:
                        scaled = logits / float(temperature)
                        scaled -= np.max(scaled)
                        probs = np.exp(scaled)
                        total = float(probs.sum())
                        if not np.isfinite(total) or total <= 0.0:
                            action = int(np.argmax(logits))
                        else:
                            probs /= total
                            action = int(gen.choice(n_actions, p=probs))

                    if cb is not None:
                        cb.record(fr, action)
                    if scalars_np is not None:
                        val_f = float(scalars_np[r, 0])
                        pwin_f = float(scalars_np[r, 1])
                        floors_f = float(scalars_np[r, 2])
                        hp_pred_f = float(scalars_np[r, 3])
                        meta = {
                            "has_net": 1.0,
                            "value": val_f if math.isfinite(val_f) else 0.0,
                            "pwin": pwin_f if math.isfinite(pwin_f) else 0.5,
                            "floors": floors_f if math.isfinite(floors_f) else 0.0,
                            "hp_pred": hp_pred_f if math.isfinite(hp_pred_f) else 0.0,
                            "norm_ent": norm_ent if math.isfinite(norm_ent) else 0.0,
                        }
                    else:
                        meta = {"has_net": 1.0}
                    results[orig_i] = (action, meta)

        return [r for r in results if r is not None]
