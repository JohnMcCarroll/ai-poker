from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
for _p in (str(_HERE), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_generator import (
    ID_TO_PHASE,
    PHASE_TO_ID,
    OpponentSpec,
    TreeRingBuffer,
    TreeTransition,
    generate_matchup_dataset,
)
from DQNBot import ACTION_DIM, CARD_GRID_DIM
from HybridPokerQNet import HybridPokerQNet


# ---------------------------------------------------------------------------
# Thread-safe Ring-Array Replay Buffer
# ---------------------------------------------------------------------------


class ThreadSafeTreeBuffer:
    def __init__(
        self,
        capacity: int = 100_000,
        feature_dim: int = CARD_GRID_DIM + 81,
        action_dim: int = ACTION_DIM,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.feature_dim = int(feature_dim)
        self.action_dim = int(action_dim)

        self._states = np.empty((self.capacity, self.feature_dim), dtype=np.float32)
        self._legal_masks = np.empty((self.capacity, self.action_dim), dtype=np.bool_)
        self._action_targets = np.empty((self.capacity, self.action_dim), dtype=np.float32)
        self._best_actions = np.empty((self.capacity,), dtype=np.int32)
        self._depths = np.empty((self.capacity,), dtype=np.int16)
        self._phases = np.empty((self.capacity,), dtype=np.uint8)
        self._hand_indices = np.empty((self.capacity,), dtype=np.int32)

        self._write_idx = 0
        self._size = 0
        self._lock = threading.Lock()
        self._total_added = 0

    def _append_unlocked(
        self,
        state: np.ndarray,
        legal_mask: np.ndarray,
        action_targets: np.ndarray,
        best_action: int,
        depth: int,
        phase_id: int,
        hand_idx: int,
    ) -> None:
        i = self._write_idx
        self._states[i] = state
        self._legal_masks[i] = legal_mask
        self._action_targets[i] = action_targets
        self._best_actions[i] = int(best_action)
        self._depths[i] = int(depth)
        self._phases[i] = int(phase_id)
        self._hand_indices[i] = int(hand_idx)

        self._write_idx = (i + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1
        self._total_added += 1

    def extend_ring(self, ring: TreeRingBuffer) -> int:
        """Ingest a TreeRingBuffer directly without materializing TreeTransition objects."""
        if ring is None or ring.size == 0:
            with self._lock:
                return self._size
        if ring.size < ring.capacity and ring.write_idx == ring.size:
            order = np.arange(ring.size)
        else:
            order = (np.arange(ring.size) + ring.write_idx) % ring.capacity

        with self._lock:
            for raw_idx in order:
                idx = int(raw_idx)
                self._append_unlocked(
                    state=ring.states[idx],
                    legal_mask=ring.legal_masks[idx],
                    action_targets=ring.action_targets[idx],
                    best_action=int(ring.best_actions[idx]),
                    depth=int(ring.depths[idx]),
                    phase_id=int(ring.phases[idx]),
                    hand_idx=int(ring.hand_indices[idx]),
                )
            return self._size

    def extend(self, records: Sequence[TreeTransition]) -> int:
        if not records:
            with self._lock:
                return self._size
        with self._lock:
            for rec in records:
                phase_id = PHASE_TO_ID.get(str(rec.phase or "preflop").lower(), 0)
                self._append_unlocked(
                    state=rec.state,
                    legal_mask=rec.legal_mask,
                    action_targets=rec.action_targets,
                    best_action=rec.best_action,
                    depth=rec.depth,
                    phase_id=phase_id,
                    hand_idx=rec.hand_idx,
                )
            return self._size

    def sample_arrays(
        self, batch_size: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        with self._lock:
            if self._size < batch_size:
                return None
            idx = np.random.choice(self._size, size=batch_size, replace=False)
            return (
                self._states[idx].copy(),
                self._legal_masks[idx].copy(),
                self._action_targets[idx].copy(),
            )

    def sample(self, batch_size: int) -> Optional[List[TreeTransition]]:
        sampled = self.sample_arrays(batch_size)
        if sampled is None:
            return None
        states, masks, targets = sampled
        return [
            TreeTransition(
                state=states[i],
                legal_mask=masks[i],
                action_targets=targets[i],
                best_action=int(np.argmax(targets[i])),
                depth=0,
                phase="preflop",
                opponent_name="",
                hand_idx=-1,
            )
            for i in range(batch_size)
        ]

    def export_ring_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._size < self.capacity and self._write_idx == self._size:
                order = np.arange(self._size)
            else:
                order = (np.arange(self._size) + self._write_idx) % self._size
            return {
                "capacity": self.capacity,
                "feature_dim": self.feature_dim,
                "action_dim": self.action_dim,
                "size": self._size,
                "total_added": self._total_added,
                "states": self._states[order].copy(),
                "legal_masks": self._legal_masks[order].copy(),
                "action_targets": self._action_targets[order].copy(),
                "best_actions": self._best_actions[order].copy(),
                "depths": self._depths[order].copy(),
                "phases": self._phases[order].copy(),
                "hand_indices": self._hand_indices[order].copy(),
            }

    def load_ring_state(self, ring_state: Dict[str, Any]) -> None:
        n = int(ring_state.get("size", 0))
        keep = min(n, self.capacity)
        with self._lock:
            self._write_idx = 0
            self._size = 0
            self._total_added = int(ring_state.get("total_added", n))
            if keep <= 0:
                return
            src_start = n - keep
            self._states[:keep] = ring_state["states"][src_start : src_start + keep]
            self._legal_masks[:keep] = ring_state["legal_masks"][src_start : src_start + keep]
            self._action_targets[:keep] = ring_state["action_targets"][src_start : src_start + keep]
            self._best_actions[:keep] = ring_state["best_actions"][src_start : src_start + keep]
            self._depths[:keep] = ring_state["depths"][src_start : src_start + keep]
            self._phases[:keep] = ring_state["phases"][src_start : src_start + keep]
            self._hand_indices[:keep] = ring_state["hand_indices"][src_start : src_start + keep]
            self._size = keep
            self._write_idx = keep % self.capacity

    def export_records(self) -> List[TreeTransition]:
        with self._lock:
            if self._size < self.capacity and self._write_idx == self._size:
                order = np.arange(self._size)
            else:
                order = (np.arange(self._size) + self._write_idx) % self._capacity if False else (np.arange(self._size) + self._write_idx) % max(self._size, 1)
            out: List[TreeTransition] = []
            for raw_idx in order:
                i = int(raw_idx)
                out.append(
                    TreeTransition(
                        state=self._states[i].copy(),
                        legal_mask=self._legal_masks[i].copy(),
                        action_targets=self._action_targets[i].copy(),
                        best_action=int(self._best_actions[i]),
                        depth=int(self._depths[i]),
                        phase=ID_TO_PHASE[int(self._phases[i]) % len(ID_TO_PHASE)],
                        opponent_name="",
                        hand_idx=int(self._hand_indices[i]),
                    )
                )
            return out

    def load_records(
        self, records: Sequence[TreeTransition], total_added: Optional[int] = None
    ) -> None:
        kept = records[-self.capacity :]
        with self._lock:
            self._write_idx = 0
            self._size = 0
            self._total_added = int(total_added) if total_added is not None else len(records)
            for rec in kept:
                phase_id = PHASE_TO_ID.get(str(rec.phase or "preflop").lower(), 0)
                self._append_unlocked(
                    state=rec.state,
                    legal_mask=rec.legal_mask,
                    action_targets=rec.action_targets,
                    best_action=rec.best_action,
                    depth=rec.depth,
                    phase_id=phase_id,
                    hand_idx=rec.hand_idx,
                )
                self._total_added -= 1
            if total_added is not None:
                self._total_added = int(total_added)

    def __len__(self) -> int:
        with self._lock:
            return self._size

    @property
    def total_added(self) -> int:
        with self._lock:
            return self._total_added


# ---------------------------------------------------------------------------
# Shared Opponent Pool
# ---------------------------------------------------------------------------


class OpponentPool:
    def __init__(
        self,
        initial_specs: Sequence[OpponentSpec],
        max_snapshots: int = 32,
        anchor_prob: float = 0.25,
    ) -> None:
        self._lock = threading.Lock()
        self._anchors: List[OpponentSpec] = list(initial_specs)
        self._snapshots: List[OpponentSpec] = []
        self.max_snapshots = int(max_snapshots)
        self.anchor_prob = float(anchor_prob)

    def add_snapshot(self, spec: OpponentSpec) -> None:
        with self._lock:
            self._snapshots.append(spec)
            if self.max_snapshots > 0 and len(self._snapshots) > self.max_snapshots:
                overflow = len(self._snapshots) - self.max_snapshots
                del self._snapshots[1 : 1 + overflow]

    def snapshot_list(self) -> List[OpponentSpec]:
        with self._lock:
            return list(self._anchors) + list(self._snapshots)

    def export_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "anchors": [spec.__dict__.copy() for spec in self._anchors],
                "snapshots": [spec.__dict__.copy() for spec in self._snapshots],
                "max_snapshots": self.max_snapshots,
                "anchor_prob": self.anchor_prob,
            }

    def load_state(self, state: Dict[str, Any]) -> None:
        with self._lock:
            anchors = state.get("anchors")
            snapshots = state.get("snapshots")
            if anchors is not None:
                self._anchors = [OpponentSpec(**d) for d in anchors]
            if snapshots is not None:
                self._snapshots = [OpponentSpec(**d) for d in snapshots]
            if "max_snapshots" in state:
                self.max_snapshots = int(state["max_snapshots"])
            if "anchor_prob" in state:
                self.anchor_prob = float(state["anchor_prob"])

    def sample_weighted(self, rng: random.Random) -> List[OpponentSpec]:
        with self._lock:
            if not self._snapshots:
                return list(self._anchors)
            if not self._anchors:
                return list(self._snapshots)
            if rng.random() < self.anchor_prob:
                return list(self._anchors)
            return list(self._snapshots)

    @property
    def num_snapshots(self) -> int:
        with self._lock:
            return len(self._snapshots)

    @property
    def num_anchors(self) -> int:
        with self._lock:
            return len(self._anchors)


# ---------------------------------------------------------------------------
# Config & Coordinator
# ---------------------------------------------------------------------------


DEFAULT_GEN_WORKERS = min(os.cpu_count() or 8, 16)


@dataclass
class CoordinatorConfig:
    tabular_dim: int = 81
    action_dim: int = ACTION_DIM
    hidden_dims: Tuple[int, ...] = (128, 128)
    include_card_grid: bool = True
    hands_per_matchup: int = 500
    batch_size: int = 128
    buffer_capacity: int = 100_000
    min_buffer_to_train: int = 512
    target_train_steps: int = 0
    updates_per_hand: float = 2.0
    max_update_debt: float = 64.0
    log_interval: int = 25
    snapshot_interval: int = 100
    checkpoint_interval: int = 500
    save_buffer_in_checkpoint: bool = True
    max_pool_snapshots: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    reward_clip_bb: float = 100.0
    strategy: str = "bellman_max"
    tau: float = 0.5
    max_depth: int = 6
    max_nodes_per_hand: int = 256
    generator_workers: int = DEFAULT_GEN_WORKERS
    inflight_batches: int = 4
    start_stack: int = 10000
    small_blind: int = 50
    big_blind: int = 100
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir: Path = Path("runs/coord_self_play")
    resume_from: Optional[Path] = None
    resume_latest: bool = False


class SelfPlayCoordinator:
    def __init__(self, cfg: CoordinatorConfig, initial_pool: Sequence[OpponentSpec]) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.rng = random.Random(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = self.cfg.output_dir / "snapshots"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.cfg.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.cfg.output_dir / "metrics.jsonl"

        feat_dim = (CARD_GRID_DIM if cfg.include_card_grid else 0) + cfg.tabular_dim
        self.buffer = ThreadSafeTreeBuffer(
            capacity=cfg.buffer_capacity,
            feature_dim=feat_dim,
            action_dim=cfg.action_dim,
        )
        self.pool = OpponentPool(initial_specs=initial_pool, max_snapshots=cfg.max_pool_snapshots)

        self.model = HybridPokerQNet(
            tabular_dim=cfg.tabular_dim,
            action_dim=cfg.action_dim,
            hidden_dims=list(cfg.hidden_dims),
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.criterion = nn.SmoothL1Loss(reduction="none")

        self._stop_event = threading.Event()
        self._gen_counter = 0
        self._gen_lock = threading.Lock()
        self.train_steps = 0
        self._completed_matchups = 0
        self._last_opp_name: str = "-"
        self._streamed_hands = 0
        self._update_budget: float = 0.0
        self._last_checkpoint_step: int = 0

        ckpt_path = self._resolve_resume_checkpoint()
        if ckpt_path is not None:
            self._load_checkpoint(ckpt_path)

    def _resolve_resume_checkpoint(self) -> Optional[Path]:
        if self.cfg.resume_from is not None:
            return self.cfg.resume_from
        if self.cfg.resume_latest:
            latest = self.checkpoint_dir / "latest.pt"
            if latest.exists():
                return latest
            ckpts = sorted(self.checkpoint_dir.glob("ckpt_step_*.pt"))
            if ckpts:
                return ckpts[-1]
        return None

    def _atomic_torch_save(self, payload: Dict[str, Any], dest: Path) -> None:
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, dest)

    def _save_checkpoint(self, step: int, losses: Optional[List[float]] = None) -> Path:
        ckpt_path = self.checkpoint_dir / f"ckpt_step_{step:06d}.pt"
        payload: Dict[str, Any] = {
            "step": step,
            "cfg": {
                "tabular_dim": self.cfg.tabular_dim,
                "action_dim": self.cfg.action_dim,
                "hidden_dims": list(self.cfg.hidden_dims),
                "include_card_grid": self.cfg.include_card_grid,
                "updates_per_hand": self.cfg.updates_per_hand,
            },
            "model_state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "opponent_pool": self.pool.export_state(),
            "counters": {
                "gen_counter": self._gen_counter,
                "completed_matchups": self._completed_matchups,
                "streamed_hands": self._streamed_hands,
                "update_budget": self._update_budget,
                "last_opp_name": self._last_opp_name,
                "buffer_total_added": self.buffer.total_added,
            },
            "rng_state": {
                "python": random.getstate(),
                "coord_rng": self.rng.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "recent_losses": (losses or [])[-500:],
        }
        if self.cfg.save_buffer_in_checkpoint:
            payload["buffer_ring"] = self.buffer.export_ring_state()

        self._atomic_torch_save(payload, ckpt_path)
        self._atomic_torch_save(payload, self.checkpoint_dir / "latest.pt")
        self._last_checkpoint_step = step
        return ckpt_path

    def _load_checkpoint(self, ckpt_path: Path) -> None:
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])

        if "opponent_pool" in payload:
            self.pool.load_state(payload["opponent_pool"])

        counters = payload.get("counters", {})
        self.train_steps = int(payload.get("step", 0))
        self._gen_counter = int(counters.get("gen_counter", 0))
        self._completed_matchups = int(counters.get("completed_matchups", 0))
        self._streamed_hands = int(counters.get("streamed_hands", 0))
        self._update_budget = float(counters.get("update_budget", 0.0))
        self._last_opp_name = str(counters.get("last_opp_name", "-"))
        self._last_checkpoint_step = self.train_steps

        if "buffer_ring" in payload:
            self.buffer.load_ring_state(payload["buffer_ring"])
        elif "buffer_records" in payload:
            self.buffer.load_records(
                payload["buffer_records"],
                total_added=counters.get("buffer_total_added"),
            )

        rng_state = payload.get("rng_state") or {}
        if "python" in rng_state:
            random.setstate(rng_state["python"])
        if "coord_rng" in rng_state:
            self.rng.setstate(rng_state["coord_rng"])
        if "numpy" in rng_state:
            np.random.set_state(rng_state["numpy"])
        if "torch" in rng_state:
            torch.set_rng_state(rng_state["torch"])
        if rng_state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng_state["cuda"])

        print(
            f"[Resume] Loaded {ckpt_path} at step={self.train_steps} "
            f"buf={len(self.buffer)} streamed_hands={self._streamed_hands} "
            f"budget={self._update_budget:.1f} snaps={self.pool.num_snapshots}"
        )

    def _append_metrics(self, row: Dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def _on_hand_ring(
        self,
        opp_spec: OpponentSpec,
        hand_idx: int,
        hand_ring: TreeRingBuffer,
    ) -> None:
        if hand_ring is None or hand_ring.size == 0:
            return
        self.buffer.extend_ring(hand_ring)
        with self._gen_lock:
            self._streamed_hands += 1
            self._last_opp_name = opp_spec.name
            if self.cfg.updates_per_hand > 0:
                self._update_budget = min(
                    self.cfg.max_update_debt,
                    self._update_budget + self.cfg.updates_per_hand,
                )

    def _on_hand_records(
        self,
        opp_spec: OpponentSpec,
        hand_idx: int,
        hand_records: List[TreeTransition],
    ) -> None:
        if not hand_records:
            return
        self.buffer.extend(hand_records)
        with self._gen_lock:
            self._streamed_hands += 1
            self._last_opp_name = opp_spec.name
            if self.cfg.updates_per_hand > 0:
                self._update_budget = min(
                    self.cfg.max_update_debt,
                    self._update_budget + self.cfg.updates_per_hand,
                )

    def _submit_generation_job(
        self, executor: ThreadPoolExecutor
    ) -> Future[Tuple[OpponentSpec, List[TreeTransition]]]:
        with self._gen_lock:
            self._gen_counter += 1
            job_id = self._gen_counter
            job_seed = self.rng.randint(0, 2**31 - 1)

        active_pool = self.pool.sample_weighted(self.rng)
        cfg = self.cfg
        pool_names = [s.name for s in active_pool]
        print(
            f"[Gen] job={job_id} queued hands={cfg.hands_per_matchup} "
            f"workers={cfg.generator_workers} strategy={cfg.strategy} "
            f"pool_sample={pool_names[:4]}{'...' if len(pool_names) > 4 else ''} seed={job_seed}"
        )

        return executor.submit(
            generate_matchup_dataset,
            pool=active_pool,
            hands_per_matchup=cfg.hands_per_matchup,
            start_stack=cfg.start_stack,
            small_blind=cfg.small_blind,
            big_blind=cfg.big_blind,
            state_dim=cfg.tabular_dim,
            action_dim=cfg.action_dim,
            include_card_grid=cfg.include_card_grid,
            strategy_name=cfg.strategy,
            tau=cfg.tau,
            max_depth=cfg.max_depth,
            max_nodes_per_hand=cfg.max_nodes_per_hand,
            workers=cfg.generator_workers,
            seed=job_seed,
            on_hand_records=self._on_hand_records,
            on_hand_ring=self._on_hand_ring,
            retain_records=False,
        )

    def _snapshot_model_to_pool(self, step: int) -> Path:
        ckpt_path = self.snapshot_dir / f"policy_step_{step:06d}.pt"
        cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        payload = {
            "step": step,
            "tabular_dim": self.cfg.tabular_dim,
            "action_dim": self.cfg.action_dim,
            "hidden_dims": list(self.cfg.hidden_dims),
            "include_card_grid": self.cfg.include_card_grid,
            "model_state_dict": cpu_state,
        }
        self._atomic_torch_save(payload, ckpt_path)
        snap_name = f"PolicySnap_{step:06d}"
        self.pool.add_snapshot(
            OpponentSpec(
                name=snap_name,
                kind="checkpoint",
                checkpoint_path=str(ckpt_path),
            )
        )
        return ckpt_path

    def _can_train_step(self) -> bool:
        if len(self.buffer) < self.cfg.min_buffer_to_train:
            return False
        if self.cfg.updates_per_hand <= 0:
            return True
        with self._gen_lock:
            return self._update_budget >= 1.0

    def _train_one_step(self) -> Optional[Tuple[float, float, float, float]]:
        sampled = self.buffer.sample_arrays(self.cfg.batch_size)
        if sampled is None:
            return None
        states, masks, targets = sampled

        if self.cfg.reward_clip_bb is not None:
            targets = np.clip(targets, -self.cfg.reward_clip_bb, self.cfg.reward_clip_bb)

        valid_targets = targets[masks]
        target_mean = float(valid_targets.mean()) if valid_targets.size else 0.0
        target_std = float(valid_targets.std()) if valid_targets.size else 0.0

        states_t = torch.from_numpy(states).to(self.device, non_blocking=True)
        masks_t = torch.from_numpy(masks).to(self.device, non_blocking=True)
        targets_t = torch.from_numpy(targets).to(self.device, non_blocking=True)

        expected_dim = (CARD_GRID_DIM if self.cfg.include_card_grid else 0) + self.cfg.tabular_dim
        if states_t.shape[1] != expected_dim:
            raise ValueError(f"State dim mismatch: got {states_t.shape[1]}, expected {expected_dim}")

        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        self.model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            q_preds = self.model(states_t)
            per_entry_loss = self.criterion(q_preds, targets_t)
            masked_loss = per_entry_loss * masks_t.float()
            denom = masks_t.float().sum().clamp_min(1.0)
            loss = masked_loss.sum() / denom

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = 0.0
        if self.cfg.max_grad_norm > 0:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm).item()
            )
        self.optimizer.step()

        if self.cfg.updates_per_hand > 0:
            with self._gen_lock:
                self._update_budget = max(0.0, self._update_budget - 1.0)

        self.train_steps += 1
        return float(loss.detach().item()), grad_norm, target_mean, target_std

    def _drain_completed_futures(self, futures: List[Future]) -> List[Future]:
        still_running: List[Future] = []
        for fut in futures:
            if fut.done():
                try:
                    opp_spec, retained_records = fut.result()
                    self._completed_matchups += 1
                    self._last_opp_name = opp_spec.name
                    buf_len = len(self.buffer)
                    fill_pct = 100.0 * buf_len / max(self.cfg.buffer_capacity, 1)
                    print(
                        f"[Gen #{self._completed_matchups}] DONE opp={opp_spec.name} "
                        f"retained={len(retained_records)} buf={buf_len}/{self.cfg.buffer_capacity} "
                        f"({fill_pct:.1f}%) total_added={self.buffer.total_added} "
                        f"streamed_hands={self._streamed_hands} budget={self._update_budget:.1f}"
                    )
                except Exception as exc:
                    print(f"[Gen][WARN] Matchup generation failed: {exc}")
            else:
                still_running.append(fut)
        return still_running

    def _should_continue(self) -> bool:
        if self._stop_event.is_set():
            return False
        if self.cfg.target_train_steps <= 0:
            return True
        return self.train_steps < self.cfg.target_train_steps

    def run(self) -> Path:
        start_time = time.monotonic()
        last_log_time = start_time
        last_log_step = self.train_steps
        losses: List[float] = []
        grad_norms: List[float] = []
        inflight: List[Future] = []

        target_label = "INF" if self.cfg.target_train_steps <= 0 else str(self.cfg.target_train_steps)
        print(
            f"[Coord] Starting on device={self.device} target_steps={target_label} "
            f"updates_per_hand={self.cfg.updates_per_hand} workers={self.cfg.generator_workers} "
            f"inflight={self.cfg.inflight_batches} batch={self.cfg.batch_size} "
            f"ckpt_every={self.cfg.checkpoint_interval} anchors={self.pool.num_anchors}"
        )

        with ThreadPoolExecutor(max_workers=max(1, self.cfg.inflight_batches)) as gen_executor:
            for _ in range(self.cfg.inflight_batches):
                inflight.append(self._submit_generation_job(gen_executor))

            try:
                while self._should_continue():
                    inflight = self._drain_completed_futures(inflight)
                    while len(inflight) < self.cfg.inflight_batches:
                        inflight.append(self._submit_generation_job(gen_executor))

                    if not self._can_train_step():
                        elapsed = time.monotonic() - start_time
                        reason = (
                            f"buf={len(self.buffer)}/{self.cfg.min_buffer_to_train}"
                            if len(self.buffer) < self.cfg.min_buffer_to_train
                            else f"budget={self._update_budget:.2f}/1.0 (hands={self._streamed_hands})"
                        )
                        print(
                            f"[Wait] Pacing learner ({reason}) inflight={len(inflight)} "
                            f"elapsed={elapsed:.1f}s",
                            end="\r",
                        )
                        time.sleep(0.25)
                        continue

                    metrics = self._train_one_step()
                    if metrics is not None:
                        loss_val, grad_norm, t_mean, t_std = metrics
                        losses.append(loss_val)
                        grad_norms.append(grad_norm)

                        if self.train_steps % self.cfg.log_interval == 0:
                            now = time.monotonic()
                            dt = max(now - last_log_time, 1e-6)
                            sps = (self.train_steps - last_log_step) / dt
                            elapsed = now - start_time
                            win = min(self.cfg.log_interval, len(losses))
                            avg_loss = float(np.mean(losses[-win:]))
                            avg_grad = float(np.mean(grad_norms[-win:]))
                            pct_str = (
                                "inf"
                                if self.cfg.target_train_steps <= 0
                                else f"{100.0 * self.train_steps / self.cfg.target_train_steps:.1f}%"
                            )
                            print(
                                f"[Train] step={self.train_steps}/{target_label} ({pct_str}) "
                                f"loss={avg_loss:.4f} grad={avg_grad:.3f} "
                                f"target={t_mean:+.2f}±{t_std:.2f}BB "
                                f"buf={len(self.buffer)} hands={self._streamed_hands} "
                                f"budget={self._update_budget:.1f} "
                                f"pool={self.pool.num_anchors}+{self.pool.num_snapshots} "
                                f"last_opp={self._last_opp_name} speed={sps:.1f} step/s elapsed={elapsed:.1f}s"
                            )
                            self._append_metrics(
                                {
                                    "ts": time.time(),
                                    "step": self.train_steps,
                                    "loss": avg_loss,
                                    "grad_norm": avg_grad,
                                    "target_mean_bb": t_mean,
                                    "target_std_bb": t_std,
                                    "buffer_size": len(self.buffer),
                                    "streamed_hands": self._streamed_hands,
                                    "update_budget": self._update_budget,
                                    "pool_snapshots": self.pool.num_snapshots,
                                    "last_opp": self._last_opp_name,
                                    "steps_per_sec": sps,
                                }
                            )
                            last_log_time = now
                            last_log_step = self.train_steps

                        if self.cfg.snapshot_interval > 0 and self.train_steps % self.cfg.snapshot_interval == 0:
                            snap_path = self._snapshot_model_to_pool(self.train_steps)
                            print(
                                f"[Pool] Snapshot saved at step={self.train_steps} -> {snap_path.name} "
                                f"(total_snaps={self.pool.num_snapshots})"
                            )

                        if (
                            self.cfg.checkpoint_interval > 0
                            and self.train_steps % self.cfg.checkpoint_interval == 0
                            and self.train_steps != self._last_checkpoint_step
                        ):
                            ckpt_path = self._save_checkpoint(self.train_steps, losses)
                            print(f"[Ckpt] Saved full checkpoint -> {ckpt_path.name}")
            except KeyboardInterrupt:
                print("\n[Coord] Interrupted; saving final checkpoint and stopping cleanly...")
                self._save_checkpoint(self.train_steps, losses)
            finally:
                self._stop_event.set()
                for fut in inflight:
                    fut.cancel()

        final_path = self.cfg.output_dir / "final_policy.pt"
        self._atomic_torch_save(
            {
                "step": self.train_steps,
                "tabular_dim": self.cfg.tabular_dim,
                "action_dim": self.cfg.action_dim,
                "hidden_dims": list(self.cfg.hidden_dims),
                "include_card_grid": self.cfg.include_card_grid,
                "model_state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                "losses": losses,
            },
            final_path,
        )
        total_elapsed = time.monotonic() - start_time
        print(
            f"[Coord] Finished step={self.train_steps} in {total_elapsed:.1f}s "
            f"matchups={self._completed_matchups} hands={self._streamed_hands} "
            f"total_recs={self.buffer.total_added} -> {final_path}"
        )
        return final_path


def parse_args() -> CoordinatorConfig:
    updates_per_hand = 2.0
    hands_per_matchup = 200
    num_workers = 12
    inflight = 1
    max_depth = 6
    max_nodes = 256
    train_steps = 1000

    p = argparse.ArgumentParser(description="Coordinate parallel tree-target generation and DQN/QNet training.")
    p.add_argument("--tabular-dim", type=int, default=81)
    p.add_argument("--action-dim", type=int, default=ACTION_DIM)
    p.add_argument("--no-card-grid", action="store_true")
    p.add_argument("--hands-per-matchup", type=int, default=hands_per_matchup)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-capacity", type=int, default=500_000)
    p.add_argument("--min-buffer", type=int, default=512)
    p.add_argument("--train-steps", type=int, default=train_steps, help="<= 0 runs indefinitely")
    p.add_argument("--updates-per-hand", type=float, default=updates_per_hand, help="Model updates budgeted per streamed hand")
    p.add_argument("--max-update-debt", type=float, default=64.0)
    p.add_argument("--snapshot-interval", type=int, default=int(updates_per_hand * hands_per_matchup))
    p.add_argument("--checkpoint-interval", type=int, default=int(updates_per_hand * hands_per_matchup))
    p.add_argument("--no-save-buffer", action="store_true", help="Omit replay buffer from checkpoints")
    p.add_argument("--max-snapshots", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--strategy", default="bellman_max", choices=["bellman_max", "softmax", "mean"])
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--max-depth", type=int, default=max_depth)
    p.add_argument("--max-nodes", type=int, default=max_nodes)
    p.add_argument("--workers", type=int, default=num_workers)
    p.add_argument("--inflight", type=int, default=inflight)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("runs/coord_self_play"))
    p.add_argument("--resume", type=Path, default=None, help="Path to checkpoint .pt file")
    p.add_argument("--resume-latest", action="store_true", help="Resume from latest checkpoint in output-dir")
    args = p.parse_args()

    return CoordinatorConfig(
        tabular_dim=args.tabular_dim,
        action_dim=args.action_dim,
        include_card_grid=not args.no_card_grid,
        hands_per_matchup=args.hands_per_matchup,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        min_buffer_to_train=args.min_buffer,
        target_train_steps=args.train_steps,
        updates_per_hand=args.updates_per_hand,
        max_update_debt=args.max_update_debt,
        snapshot_interval=args.snapshot_interval,
        checkpoint_interval=args.checkpoint_interval,
        save_buffer_in_checkpoint=not args.no_save_buffer,
        max_pool_snapshots=args.max_snapshots,
        lr=args.lr,
        strategy=args.strategy,
        tau=args.tau,
        max_depth=args.max_depth,
        max_nodes_per_hand=args.max_nodes,
        generator_workers=args.workers,
        inflight_batches=args.inflight,
        seed=args.seed,
        output_dir=args.output_dir,
        resume_from=args.resume,
        resume_latest=args.resume_latest,
    )


def main() -> None:
    cfg = parse_args()
    initial_pool = [
        OpponentSpec(name="CallingBot", kind="rule"),
        OpponentSpec(name="ABCBot", kind="rule"),
        OpponentSpec(name="ManiacBot", kind="rule"),
        OpponentSpec(name="RandomBot", kind="rule"),
    ]
    coord = SelfPlayCoordinator(cfg=cfg, initial_pool=initial_pool)
    coord.run()


if __name__ == "__main__":
    import cProfile
    import pstats
    profiler = cProfile.Profile()
    profiler.enable()

    main()

    profiler.disable()

    stats = pstats.Stats(profiler).sort_stats("cumtime")
    stats.print_stats(100)