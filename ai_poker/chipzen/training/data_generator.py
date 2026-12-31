from __future__ import annotations

import argparse
import copy
import gc
import os
import pickle
import random
import sys
import time
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
for _p in (str(_HERE), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from chipzen import Action

from ChipzenEnv import ChipzenPokerEnv, make_heads_up_holdem_env
from DQNBot import (
    ACTION_DIM,
    CARD_GRID_DIM,
    OpponentStatsTracker,
    action_index_to_chipzen,
    compute_valid_action_mask,
    game_state_to_features,
)
from HybridPokerQNet import HybridPokerQNet
from RuleBots import ABCBot, CallingBot, ManiacBot, RandomBot

# Cap reraises per street in tree search to prevent runaway betting wars.
RERAISE_PER_STREET: int = 4
RAISE_ACTION_START_IDX: int = 3


@dataclass
class _NodeBudget:
    """Per-hand node budget for checkpoint (PolicySnap) tree search."""
    remaining: int
    max_depth: int

    def can_expand(self, depth: int) -> bool:
        return self.remaining > 0 and depth < self.max_depth

    def consume(self, n: int = 1) -> int:
        used = min(max(0, n), self.remaining)
        self.remaining -= used
        return used


def _filter_reraise_cap(
    candidate_actions: Sequence[int],
    street_raises: int,
    max_reraises_per_street: int = RERAISE_PER_STREET,
    raise_start_idx: int = RAISE_ACTION_START_IDX,
) -> List[int]:
    """Drop raise/reraise actions once street_raises reaches the per-street cap."""
    actions = list(candidate_actions)
    if max_reraises_per_street < 0 or street_raises < max_reraises_per_street:
        return actions
    filtered = [a for a in actions if a < raise_start_idx]
    return filtered if filtered else actions


def _extract_street_raises(state: Any, fallback: int = 0) -> int:
    """Best-effort extraction of current-street raise count from state."""
    for attr in ("street_raises", "raises_this_street", "num_raises"):
        val = getattr(state, attr, None)
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            return max(0, int(val))
    return max(0, int(fallback))


def _estimate_leaf_value_bb(
    policy: _BatchedCheckpointPolicy,
    state: Any,
    payouts: Sequence[float],
    hero_seat: int,
    big_blind: float,
) -> float:
    """Fast non-recursive leaf estimate when node budget is exhausted."""
    if state is None:
        hp = float(payouts[hero_seat]) if hero_seat < len(payouts) else 0.0
        return hp / max(big_blind, 1e-6)

    # Prefer a batched Q-max estimate if available; otherwise fall back to pot/payout proxy.
    model = getattr(policy, "model", None)
    if model is not None:
        try:
            feat = game_state_to_features(
                state,
                state_dim=policy.state_dim,
                hand_history=[],
                recent_k=8,
                opp_stats=None,
                include_card_grid=policy.include_card_grid,
            )
            mask = compute_valid_action_mask(state, action_dim=policy.action_dim)
            with torch.inference_mode():
                x = torch.from_numpy(feat).unsqueeze(0).to(policy.device)
                q = model(x).float().squeeze(0).cpu().numpy()
            legal_q = q[mask]
            if legal_q.size > 0:
                return float(np.max(legal_q))
        except Exception:
            pass

    hp = float(payouts[hero_seat]) if hero_seat < len(payouts) else 0.0
    return hp / max(big_blind, 1e-6)


def _prioritize_actions(
    policy: _BatchedCheckpointPolicy,
    state: Any,
    candidate_actions: Sequence[int],
    is_root: bool,
) -> List[int]:
    """Order actions by Q-value descending so tight budgets hit top branches first."""
    if len(candidate_actions) <= 1 or is_root:
        return list(candidate_actions)
    model = getattr(policy, "model", None)
    if model is None:
        return list(candidate_actions)
    try:
        feat = game_state_to_features(
            state,
            state_dim=policy.state_dim,
            hand_history=[],
            recent_k=8,
            opp_stats=None,
            include_card_grid=policy.include_card_grid,
        )
        with torch.inference_mode():
            x = torch.from_numpy(feat).unsqueeze(0).to(policy.device)
            q = model(x).float().squeeze(0).cpu().numpy()
        return sorted(candidate_actions, key=lambda a: float(q[a]) if a < len(q) else -1e9, reverse=True)
    except Exception:
        return list(candidate_actions)

def _sample_hero_q_biased_action(
    policy: _BatchedCheckpointPolicy,
    state: Any,
    temperature: float = 1.0,
    q_clip: float = 50.0,
    rng: Optional[random.Random] = None,
) -> int:
    """Sample a legal hero action biased toward higher Q-values using the existing policy network."""
    mask = compute_valid_action_mask(state, action_dim=policy.action_dim)
    valid_indices = np.flatnonzero(mask)
    if valid_indices.size == 0:
        return 0
    if valid_indices.size == 1:
        return int(valid_indices[0])

    model = getattr(policy, "model", None)
    if model is None:
        return int((rng or random).choice(valid_indices.tolist()))

    feat = game_state_to_features(
        state,
        state_dim=policy.state_dim,
        hand_history=[],
        recent_k=8,
        opp_stats=None,
        include_card_grid=policy.include_card_grid,
    )
    with torch.inference_mode():
        x = torch.from_numpy(feat).unsqueeze(0).to(policy.device)
        q = model(x).float().squeeze(0).cpu().numpy()

    legal_q = np.clip(q[valid_indices], -q_clip, q_clip)
    scaled = (legal_q - np.max(legal_q)) / max(float(temperature), 1e-4)
    probs = np.exp(scaled)
    probs /= np.sum(probs)

    if rng is not None:
        # Deterministic sampling using Python's random.Random
        r = rng.random()
        cdf = np.cumsum(probs)
        idx = int(np.searchsorted(cdf, r, side="right"))
        idx = min(idx, len(valid_indices) - 1)
        return int(valid_indices[idx])
    return int(np.random.choice(valid_indices, p=probs))

def _walk_to_target_street(
    scratch_env: ChipzenPokerEnv,
    root_snap: DealerSnapshot,
    hero_seat: int,
    policy: _BatchedCheckpointPolicy,
    target_street_id: int,
    hero_temperature: float = 1.0,
    q_clip: float = 50.0,
    max_walk_steps: int = 64,
    rng: Optional[random.Random] = None,
) -> DealerSnapshot:
    """
    Advance the hand to target_street_id using:
      - Q-biased random sampling for hero
      - Greedy argmax (policy.decide_batch) for opponent

    If the hand ends or goes all-in before reaching target_street_id,
    returns the root snapshot of the street where that occurred.
    """
    if target_street_id <= 0 or all(root_snap.done) or root_snap.state is None:
        return root_snap

    restore_dealer_snapshot(scratch_env, root_snap)
    curr_snap = root_snap

    init_phase = str(getattr(curr_snap.state, "phase", "preflop")).lower()
    curr_street_id = _phase_to_id(init_phase)
    last_street_root_snap = curr_snap

    for _ in range(max_walk_steps):
        if all(curr_snap.done) or curr_snap.state is None:
            # Hand terminated early (fold / all-in runout).
            # Return the root of the street where it happened so planning starts there.
            return last_street_root_snap

        phase = str(getattr(curr_snap.state, "phase", "preflop")).lower()
        phase_id = _phase_to_id(phase)

        if phase_id != curr_street_id:
            curr_street_id = phase_id
            last_street_root_snap = curr_snap

        if curr_street_id >= target_street_id:
            return curr_snap

        actor = int(curr_snap.obs.get("action", -1))
        if actor < 0:
            # No active actor (e.g., all-in runout dealing board cards).
            return last_street_root_snap

        if actor == hero_seat:
            act_idx = _sample_hero_q_biased_action(
                policy=policy,
                state=curr_snap.state,
                temperature=hero_temperature,
                q_clip=q_clip,
                rng=rng,
            )
        else:
            # Greedy opponent selection reusing the existing batched policy
            act_idx = policy.decide_batch([curr_snap.state])[0]

        cz_act = action_index_to_chipzen(
            act_idx, curr_snap.state, action_dim=policy.action_dim
        )
        obs, state, payouts, done = scratch_env.step_action(cz_act)
        done_list = list(done) if isinstance(done, (list, tuple)) else [bool(done)]
        payouts_list = (
            list(payouts) if isinstance(payouts, (list, tuple)) else [float(payouts)]
        )
        next_snap = capture_dealer_snapshot(
            scratch_env, obs, state, done_list, payouts_list
        )

        # Detect all-in termination: if the step ended the hand or left no valid actor
        # before reaching target_street, fall back to this street's root snapshot.
        if all(done_list) or state is None or int(next_snap.obs.get("action", -1)) < 0:
            return last_street_root_snap

        curr_snap = next_snap

    return last_street_root_snap

# ---------------------------------------------------------------------------
# Data records, Ring Arrays & callbacks
# ---------------------------------------------------------------------------

PHASE_TO_ID: Dict[str, int] = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
ID_TO_PHASE: Tuple[str, ...] = ("preflop", "flop", "turn", "river")


@dataclass
class TreeTransition:
    state: np.ndarray               # (CARD_GRID_DIM + state_dim,) or (state_dim,)
    legal_mask: np.ndarray          # (ACTION_DIM,) bool
    action_targets: np.ndarray      # (ACTION_DIM,) float32
    best_action: int
    depth: int
    phase: str
    opponent_name: str
    hand_idx: int


class TreeRingBuffer:
    """Preallocated Structure-of-Arrays ring buffer for TreeTransition records."""

    def __init__(
        self,
        capacity: int,
        feature_dim: int,
        action_dim: int = ACTION_DIM,
        opponent_name: str = "",
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.feature_dim = int(feature_dim)
        self.action_dim = int(action_dim)
        self.opponent_name = opponent_name

        self.states = np.empty((self.capacity, self.feature_dim), dtype=np.float32)
        self.legal_masks = np.empty((self.capacity, self.action_dim), dtype=np.bool_)
        self.action_targets = np.empty((self.capacity, self.action_dim), dtype=np.float32)
        self.best_actions = np.empty((self.capacity,), dtype=np.int32)
        self.depths = np.empty((self.capacity,), dtype=np.int16)
        self.phases = np.empty((self.capacity,), dtype=np.uint8)
        self.hand_indices = np.empty((self.capacity,), dtype=np.int32)

        self.write_idx = 0
        self.size = 0
        self.total_written = 0

    def append(
        self,
        state: np.ndarray,
        legal_mask: np.ndarray,
        action_targets: np.ndarray,
        best_action: int,
        depth: int,
        phase: str,
        hand_idx: int,
    ) -> None:
        i = self.write_idx
        self.states[i] = state
        self.legal_masks[i] = legal_mask
        self.action_targets[i] = action_targets
        self.best_actions[i] = int(best_action)
        self.depths[i] = int(depth)
        self.phases[i] = PHASE_TO_ID.get(str(phase or "preflop").lower(), 0)
        self.hand_indices[i] = int(hand_idx)

        self.write_idx = (i + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1
        self.total_written += 1

    def extend_from_ring(self, other: "TreeRingBuffer") -> None:
        if other.size == 0:
            return
        if other.size < other.capacity and other.write_idx == other.size:
            segments = [(0, other.size)]
        else:
            start = other.write_idx
            first = min(other.size, other.capacity - start)
            second = other.size - first
            segments = [(start, start + first)]
            if second > 0:
                segments.append((0, second))

        for seg_start, seg_end in segments:
            n = seg_end - seg_start
            if n <= 0:
                continue
            dst_start = self.write_idx
            first_dst = min(n, self.capacity - dst_start)
            second_dst = n - first_dst

            for src_off, dst_off, count in (
                (0, dst_start, first_dst),
                (first_dst, 0, second_dst),
            ):
                if count <= 0:
                    continue
                s0 = seg_start + src_off
                s1 = s0 + count
                d0 = dst_off
                d1 = d0 + count
                self.states[d0:d1] = other.states[s0:s1]
                self.legal_masks[d0:d1] = other.legal_masks[s0:s1]
                self.action_targets[d0:d1] = other.action_targets[s0:s1]
                self.best_actions[d0:d1] = other.best_actions[s0:s1]
                self.depths[d0:d1] = other.depths[s0:s1]
                self.phases[d0:d1] = other.phases[s0:s1]
                self.hand_indices[d0:d1] = other.hand_indices[s0:s1]

            self.write_idx = (self.write_idx + n) % self.capacity
            self.size = min(self.capacity, self.size + n)
            self.total_written += n

    def to_transitions(self, opponent_name: Optional[str] = None) -> List[TreeTransition]:
        opp = opponent_name if opponent_name is not None else self.opponent_name
        if self.size == 0:
            return []
        if self.size < self.capacity and self.write_idx == self.size:
            order = np.arange(self.size)
        else:
            order = (np.arange(self.size) + self.write_idx) % self.capacity

        out: List[TreeTransition] = []
        for idx in order:
            i = int(idx)
            out.append(
                TreeTransition(
                    state=self.states[i].copy(),
                    legal_mask=self.legal_masks[i].copy(),
                    action_targets=self.action_targets[i].copy(),
                    best_action=int(self.best_actions[i]),
                    depth=int(self.depths[i]),
                    phase=ID_TO_PHASE[int(self.phases[i]) % len(ID_TO_PHASE)],
                    opponent_name=opp,
                    hand_idx=int(self.hand_indices[i]),
                )
            )
        return out

    def __len__(self) -> int:
        return self.size


OnHandRecordsCallback = Callable[["OpponentSpec", int, List[TreeTransition]], None]
OnHandRingCallback = Callable[["OpponentSpec", int, TreeRingBuffer], None]


# ---------------------------------------------------------------------------
# Backup Strategy Pattern
# ---------------------------------------------------------------------------


class BackupStrategy(ABC):
    """Computes node value V(s) from per-action backed-up Q values."""

    @abstractmethod
    def reduce_node_value(
        self,
        action_q: Dict[int, float],
        valid_mask: np.ndarray,
    ) -> float:
        raise NotImplementedError


class BellmanMaxBackup(BackupStrategy):
    def reduce_node_value(
        self,
        action_q: Dict[int, float],
        valid_mask: np.ndarray,
    ) -> float:
        vals = [q for a, q in action_q.items() if a < len(valid_mask) and valid_mask[a]]
        return float(max(vals)) if vals else 0.0


class SoftmaxBackup(BackupStrategy):
    def __init__(self, tau: float = 0.5) -> None:
        self.tau = max(float(tau), 1e-4)

    def reduce_node_value(
        self,
        action_q: Dict[int, float],
        valid_mask: np.ndarray,
    ) -> float:
        vals = np.array(
            [q for a, q in action_q.items() if a < len(valid_mask) and valid_mask[a]],
            dtype=np.float64,
        )
        if vals.size == 0:
            return 0.0
        scaled = (vals - np.max(vals)) / self.tau
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        return float(np.sum(probs * vals))


class ExpectimaxMeanBackup(BackupStrategy):
    def reduce_node_value(
        self,
        action_q: Dict[int, float],
        valid_mask: np.ndarray,
    ) -> float:
        vals = [q for a, q in action_q.items() if a < len(valid_mask) and valid_mask[a]]
        return float(np.mean(vals)) if vals else 0.0


def build_backup_strategy(name: str, tau: float = 0.5) -> BackupStrategy:
    key = name.strip().lower()
    if key in {"bellman_max", "max", "bellman"}:
        return BellmanMaxBackup()
    if key in {"softmax", "boltzmann"}:
        return SoftmaxBackup(tau=tau)
    if key in {"mean", "expectimax_mean"}:
        return ExpectimaxMeanBackup()
    raise ValueError(f"Unknown backup strategy: {name}")


# ---------------------------------------------------------------------------
# Opponent Pool & Batched Checkpoint Model
# ---------------------------------------------------------------------------


@dataclass
class OpponentSpec:
    name: str
    kind: str  # "rule" | "checkpoint"
    seed: Optional[int] = None
    checkpoint_path: Optional[str] = None


def _state_fingerprint(state: Any) -> Any:
    if state is None:
        return None
    phase = getattr(state, "phase", None)
    pot = getattr(state, "pot", None)
    board = getattr(state, "board", None) or getattr(state, "community_cards", None)
    hole = getattr(state, "hole_cards", None)
    stacks = getattr(state, "stacks", None)
    bets = getattr(state, "bets", None)
    to_act = getattr(state, "action", None) or getattr(state, "actor", None)
    try:
        return (
            phase,
            to_act,
            pot,
            tuple(board) if isinstance(board, (list, tuple)) else board,
            tuple(hole) if isinstance(hole, (list, tuple)) else hole,
            tuple(stacks) if isinstance(stacks, (list, tuple)) else stacks,
            tuple(bets) if isinstance(bets, (list, tuple)) else bets,
        )
    except TypeError:
        return id(state)


class _BatchedCheckpointPolicy:
    """Batched inference wrapper around a saved HybridPokerQNet snapshot."""

    def __init__(
        self,
        checkpoint_path: str,
        state_dim: int,
        action_dim: int,
        include_card_grid: bool,
        device: Optional[torch.device] = None,
    ) -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        hidden_dims = list(ckpt.get("hidden_dims") or [128, 128])
        ckpt_tab_dim = int(ckpt.get("tabular_dim", state_dim))
        ckpt_act_dim = int(ckpt.get("action_dim", action_dim))
        self.include_card_grid = bool(ckpt.get("include_card_grid", include_card_grid))
        self.state_dim = ckpt_tab_dim
        self.action_dim = ckpt_act_dim
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = HybridPokerQNet(
            tabular_dim=ckpt_tab_dim,
            action_dim=ckpt_act_dim,
            hidden_dims=hidden_dims,
        ).to(self.device)
        state_dict = ckpt.get("model_state_dict") or ckpt
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()
        self._cache: Dict[Any, int] = {}

    def decide_batch(
        self,
        states: Sequence[Any],
        chunk_size: int = 512,
    ) -> List[int]:
        n = len(states)
        if n == 0:
            return []

        results: List[int] = [0] * n
        unique_keys: List[Any] = []
        unique_states: List[Any] = []
        key_to_positions: Dict[Any, List[int]] = {}

        for i, st in enumerate(states):
            key = _state_fingerprint(st)
            cached = self._cache.get(key)
            if cached is not None:
                results[i] = cached
                continue
            if key not in key_to_positions:
                key_to_positions[key] = [i]
                unique_keys.append(key)
                unique_states.append(st)
            else:
                key_to_positions[key].append(i)

        if not unique_states:
            return results

        feats = np.asarray(
            [
                game_state_to_features(
                    st,
                    state_dim=self.state_dim,
                    hand_history=[],
                    recent_k=8,
                    opp_stats=None,
                    include_card_grid=self.include_card_grid,
                )
                for st in unique_states
            ],
            dtype=np.float32,
        )
        masks = np.asarray(
            [compute_valid_action_mask(st, action_dim=self.action_dim) for st in unique_states],
            dtype=bool,
        )

        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        chunk = max(1, int(chunk_size))
        unique_best: List[int] = []

        with torch.inference_mode():
            for start in range(0, len(unique_states), chunk):
                end = min(start + chunk, len(unique_states))
                x = torch.from_numpy(feats[start:end]).to(self.device, non_blocking=True)
                m_t = torch.from_numpy(masks[start:end]).to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    q_vals = self.model(x).float()
                masked_q = torch.where(m_t, q_vals, torch.full_like(q_vals, -1e9))
                best = torch.argmax(masked_q, dim=1).cpu().numpy()
                unique_best.extend(int(v) for v in best)

        if len(self._cache) > 16_384:
            self._cache.clear()

        for key, act_idx in zip(unique_keys, unique_best):
            self._cache[key] = act_idx
            for pos in key_to_positions[key]:
                results[pos] = act_idx

        return results

    def decide(self, state: Any) -> Action:
        idx = self.decide_batch([state])[0]
        return action_index_to_chipzen(idx, state, action_dim=self.action_dim)


def _make_rule_opponent(spec: OpponentSpec, hand_seed: int) -> Any:
    if spec.name == "CallingBot":
        return CallingBot()
    if spec.name == "ABCBot":
        return ABCBot()
    if spec.name == "RandomBot":
        return RandomBot(seed=hand_seed)
    if spec.name == "ManiacBot":
        return ManiacBot(seed=hand_seed)
    raise ValueError(f"Unsupported rule opponent: {spec.name}")


def _phase_to_id(phase: Any) -> int:
    return PHASE_TO_ID.get(str(phase or "preflop").lower(), 0)


def _soft_capped_actions(
    state: Any,
    valid_mask: np.ndarray,
    action_dim: int,
    is_root_of_street: bool,
) -> List[int]:
    valid_indices = [i for i in range(action_dim) if valid_mask[i]]
    if not valid_indices:
        return []
    if is_root_of_street:
        return valid_indices

    allowed: List[int] = []
    if 0 in valid_indices:
        allowed.append(0)
    if 1 in valid_indices:
        allowed.append(1)
    if 2 in valid_indices:
        allowed.append(2)

    raise_indices = [i for i in valid_indices if i >= 3]
    if raise_indices:
        allowed.append(raise_indices[0])
        if raise_indices[-1] != raise_indices[0]:
            allowed.append(raise_indices[-1])

    return list(dict.fromkeys(allowed))


# ---------------------------------------------------------------------------
# Dealer Snapshot Pooling (B_dealer_snap_pooled_env)
# ---------------------------------------------------------------------------

DEALER_ATTRS: Tuple[str, ...] = (
    "deck",
    "cards",
    "board",
    "community_cards",
    "stacks",
    "button",
    "pot",
    "bets",
    "folded",
    "all_in",
    "street",
    "phase",
    "action_history",
    "action",
    "active",
    "largest_raise",
    "pot_commits",
    "street_commits",
    "street_option",
    "street_raises",
    "hole_cards",
    "history",
)


def _fast_clone_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    if isinstance(val, list):
        return [_fast_clone_value(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_fast_clone_value(x) for x in val)
    if isinstance(val, dict):
        return {k: _fast_clone_value(v) for k, v in val.items()}
    if isinstance(val, set):
        return {_fast_clone_value(x) for x in val}
    if isinstance(val, np.ndarray):
        return val.copy()
    return copy.deepcopy(val)


@dataclass
class DealerSnapshot:
    attrs: Dict[str, Any]
    obs: Dict[str, Any]
    state: Any
    done: Tuple[bool, ...]
    payouts: Tuple[float, ...]


def capture_dealer_snapshot(
    cz_env: ChipzenPokerEnv,
    obs: Dict[str, Any],
    state: Any,
    done: Sequence[bool],
    payouts: Sequence[float],
) -> DealerSnapshot:
    dealer = getattr(cz_env, "dealer", None)
    attrs: Dict[str, Any] = {}
    if dealer is not None:
        for attr in DEALER_ATTRS:
            if hasattr(dealer, attr):
                val = getattr(dealer, attr)
                if not callable(val):
                    attrs[attr] = _fast_clone_value(val)
    obs_copy = {k: _fast_clone_value(v) for k, v in obs.items()}
    return DealerSnapshot(
        attrs=attrs,
        obs=obs_copy,
        state=_fast_clone_value(state),
        done=tuple(bool(x) for x in done),
        payouts=tuple(float(x) for x in payouts),
    )


def restore_dealer_snapshot(scratch_env: ChipzenPokerEnv, snap: DealerSnapshot) -> None:
    dealer = getattr(scratch_env, "dealer", None)
    if dealer is not None:
        for attr, val in snap.attrs.items():
            if hasattr(dealer, attr):
                try:
                    setattr(dealer, attr, _fast_clone_value(val))
                except Exception:
                    pass
    if hasattr(scratch_env, "_last_obs"):
        try:
            scratch_env._last_obs = _fast_clone_value(snap.obs)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Child-Batched Semi Depth-First Search (Checkpoint Opponents)
# ---------------------------------------------------------------------------


@dataclass
class _FrontierChild:
    act_idx: int
    snap: DealerSnapshot
    steps_taken: int = 0
    finished: bool = False


def _advance_frontier_opponents_batched(
    scratch_env: ChipzenPokerEnv,
    frontier: List[_FrontierChild],
    hero_seat: int,
    policy: _BatchedCheckpointPolicy,
    max_opp_steps: int = 64,
    opp_step_batch_size: int = 256,
    batch_chunk_size: int = 512,
) -> None:
    """Advance all frontier children in lockstep waves, batching opponent decisions."""
    cap = max(1, int(opp_step_batch_size))
    for _ in range(max_opp_steps):
        pending: List[_FrontierChild] = []
        pending_states: List[Any] = []

        for child in frontier:
            if child.finished or child.steps_taken >= max_opp_steps:
                child.finished = True
                continue
            snap = child.snap
            if all(snap.done) or snap.state is None:
                child.finished = True
                continue
            actor = int(snap.obs.get("action", -1))
            if actor < 0 or actor == hero_seat:
                child.finished = True
                continue
            pending.append(child)
            pending_states.append(snap.state)
            if len(pending) >= cap:
                break

        if not pending:
            break

        act_indices = policy.decide_batch(pending_states, chunk_size=batch_chunk_size)
        for child, act_idx in zip(pending, act_indices):
            restore_dealer_snapshot(scratch_env, child.snap)
            opp_action = action_index_to_chipzen(
                act_idx, child.snap.state, action_dim=policy.action_dim
            )
            obs, state, payouts, done = scratch_env.step_action(opp_action)
            done_list = list(done) if isinstance(done, (list, tuple)) else [bool(done)]
            payouts_list = list(payouts) if isinstance(payouts, (list, tuple)) else [float(payouts)]
            child.snap = capture_dealer_snapshot(scratch_env, obs, state, done_list, payouts_list)
            child.steps_taken += 1
            if all(done_list) or state is None:
                child.finished = True


def _plan_hand_semi_dfs_checkpoint(
    hand_idx: int,
    scratch_env: ChipzenPokerEnv,
    root_snap: DealerSnapshot,
    hero_seat: int,
    opp_stats_readonly: OpponentStatsTracker,
    policy: _BatchedCheckpointPolicy,
    strategy: BackupStrategy,
    big_blind: float,
    state_dim: int,
    action_dim: int,
    include_card_grid: bool,
    max_depth: int,
    max_nodes_per_hand: int,
    record_all_nodes: bool,
    ring_out: TreeRingBuffer,
    child_batch_size: int = 64,
    opp_step_batch_size: int = 256,
    batch_chunk_size: int = 512,
    max_opp_steps: int = 64,
    target_street_id: Optional[int] = None,
    walk_in_temperature: float = 1.0,
    rng: Optional[random.Random] = None,
) -> float:
    """Budgeted semi-DFS (NOT exhaustive) for checkpoint opponents."""
    budget = _NodeBudget(
        remaining=max(1, int(max_nodes_per_hand)),
        max_depth=max(1, int(max_depth)),
    )

    # Uniformly pick a starting street if not explicitly provided
    chosen_street_id = (
        int(target_street_id)
        if target_street_id is not None
        else (rng or random).randrange(len(ID_TO_PHASE))
    )

    # Walk through earlier streets before handing off to tree search
    walk_res = _walk_to_target_street(
        scratch_env=scratch_env,
        root_snap=root_snap,
        hero_seat=hero_seat,
        policy=policy,
        target_street_id=chosen_street_id,
        hero_temperature=walk_in_temperature,
        rng=rng,
    )
    if isinstance(walk_res, DealerSnapshot):
        start_snap = walk_res
        hit_early_terminal = False
    else:
        start_snap = walk_res.snap
        hit_early_terminal = bool(getattr(walk_res, "hit_early_terminal", False))

    restore_dealer_snapshot(scratch_env, start_snap)
    if hit_early_terminal:
        # Preserve the pre-shove/street-root decision node so hero's actions can be branched
        advanced_root = start_snap
    else:
        root_frontier = [_FrontierChild(act_idx=-1, snap=start_snap)]
        _advance_frontier_opponents_batched(
            scratch_env=scratch_env,
            frontier=root_frontier,
            hero_seat=hero_seat,
            policy=policy,
            max_opp_steps=max_opp_steps,
            opp_step_batch_size=opp_step_batch_size,
            batch_chunk_size=batch_chunk_size,
        )
        advanced_root = root_frontier[0].snap

    if all(advanced_root.done) or advanced_root.state is None:
        hp = (
            float(advanced_root.payouts[hero_seat])
            if hero_seat < len(advanced_root.payouts)
            else 0.0
        )
        return hp / max(big_blind, 1e-6)

    root_raises = _extract_street_raises(advanced_root.state, fallback=0)

    root_val, tied_paths = _dfs_recurse_child_batched(
        hand_idx=hand_idx,
        scratch_env=scratch_env,
        node_snap=advanced_root,
        hero_seat=hero_seat,
        opp_stats_readonly=opp_stats_readonly,
        policy=policy,
        strategy=strategy,
        big_blind=big_blind,
        state_dim=state_dim,
        action_dim=action_dim,
        include_card_grid=include_card_grid,
        street_root_phase=None,
        street_raises=root_raises,
        depth=0,
        budget=budget,
        max_depth=max_depth,
        record_all_nodes=record_all_nodes,
        ring_out=ring_out,
        child_batch_size=child_batch_size,
        opp_step_batch_size=opp_step_batch_size,
        batch_chunk_size=batch_chunk_size,
        max_opp_steps=max_opp_steps,
    )

    seen_keys = set()
    for path in tied_paths:
        for rec in path:
            key = (rec.depth, rec.best_action, rec.state.tobytes())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            _append_pending_record(ring_out, rec, hand_idx=hand_idx)

    return root_val


@dataclass
class _PendingRecord:
    state: np.ndarray
    legal_mask: np.ndarray
    action_targets: np.ndarray
    best_action: int
    depth: int
    phase: str


def _append_pending_record(
    ring_out: TreeRingBuffer,
    rec: _PendingRecord,
    hand_idx: int,
) -> None:
    ring_out.append(
        state=rec.state,
        legal_mask=rec.legal_mask,
        action_targets=rec.action_targets,
        best_action=int(rec.best_action),
        depth=int(rec.depth),
        phase=rec.phase,
        hand_idx=int(hand_idx),
    )

def _collect_tied_best_paths(
    my_rec: _PendingRecord,
    action_q: Dict[int, float],
    child_paths_by_action: Dict[int, List[List[_PendingRecord]]],
    tie_tol: float = 1e-6,
    max_paths: int = 16,
) -> Tuple[int, List[List[_PendingRecord]]]:
    """Return (primary_best_action, all_tied_best_paths) rooted at my_rec."""
    best_val = max(action_q.values())
    tied_actions = [
        act_idx
        for act_idx, q_val in action_q.items()
        if q_val >= best_val - tie_tol
    ]
    tied_actions.sort()
    primary_best = tied_actions[0]

    paths: List[List[_PendingRecord]] = []
    for act_idx in tied_actions:
        sub_paths = child_paths_by_action.get(act_idx)
        if not sub_paths:
            sub_paths = [[]]
        for sub_path in sub_paths:
            paths.append([my_rec] + sub_path)
            if len(paths) >= max_paths:
                return primary_best, paths

    return primary_best, paths


def _dfs_recurse_child_batched(
    hand_idx: int,
    scratch_env: ChipzenPokerEnv,
    node_snap: DealerSnapshot,
    hero_seat: int,
    opp_stats_readonly: OpponentStatsTracker,
    policy: _BatchedCheckpointPolicy,
    strategy: BackupStrategy,
    big_blind: float,
    state_dim: int,
    action_dim: int,
    include_card_grid: bool,
    street_root_phase: Optional[str],
    street_raises: int,
    depth: int,
    budget: _NodeBudget,
    max_depth: int,
    record_all_nodes: bool,
    ring_out: TreeRingBuffer,
    child_batch_size: int,
    opp_step_batch_size: int,
    batch_chunk_size: int,
    max_opp_steps: int,
    tie_tol: float = 1e-6,
    max_tied_paths: int = 16,
) -> Tuple[float, List[List[_PendingRecord]]]:
    done = node_snap.done
    state = node_snap.state
    payouts = node_snap.payouts

    if all(done) or state is None or not budget.can_expand(depth):
        return _estimate_leaf_value_bb(policy, state, payouts, hero_seat, big_blind), []

    phase = str(getattr(state, "phase", "preflop")).lower()
    is_root_of_street = street_root_phase != phase
    current_street_raises = (
        _extract_street_raises(state, fallback=0)
        if is_root_of_street
        else _extract_street_raises(state, fallback=street_raises)
    )

    valid_mask = compute_valid_action_mask(state, action_dim=action_dim)
    candidate_actions = _soft_capped_actions(
        state=state,
        valid_mask=valid_mask,
        action_dim=action_dim,
        is_root_of_street=is_root_of_street,
    )
    candidate_actions = _filter_reraise_cap(
        candidate_actions=candidate_actions,
        street_raises=current_street_raises,
        max_reraises_per_street=RERAISE_PER_STREET,
        raise_start_idx=RAISE_ACTION_START_IDX,
    )
    if not candidate_actions:
        return _estimate_leaf_value_bb(policy, state, payouts, hero_seat, big_blind), []

    candidate_actions = _prioritize_actions(
        policy=policy,
        state=state,
        candidate_actions=candidate_actions,
        is_root=(depth == 0),
    )

    action_q: Dict[int, float] = {}
    child_paths_by_action: Dict[int, List[List[_PendingRecord]]] = {}
    batch_cap = max(1, int(child_batch_size))

    for start in range(0, len(candidate_actions), batch_cap):
        chunk_actions = candidate_actions[start : start + batch_cap]
        frontier: List[_FrontierChild] = []

        for act_idx in chunk_actions:
            if budget.remaining <= 0:
                if depth == 0:
                    action_q[act_idx] = _estimate_leaf_value_bb(
                        policy, state, payouts, hero_seat, big_blind
                    )
                    child_paths_by_action[act_idx] = [[]]
                continue

            budget.consume(1)
            restore_dealer_snapshot(scratch_env, node_snap)
            cz_act = action_index_to_chipzen(act_idx, state, action_dim=action_dim)
            b_obs, b_state, b_payouts, b_done = scratch_env.step_action(cz_act)
            b_done_list = list(b_done) if isinstance(b_done, (list, tuple)) else [bool(b_done)]
            b_payouts_list = (
                list(b_payouts) if isinstance(b_payouts, (list, tuple)) else [float(b_payouts)]
            )
            child_snap = capture_dealer_snapshot(
                scratch_env, b_obs, b_state, b_done_list, b_payouts_list
            )
            finished = all(b_done_list) or b_state is None
            frontier.append(_FrontierChild(act_idx=act_idx, snap=child_snap, finished=finished))

        if not frontier:
            continue

        _advance_frontier_opponents_batched(
            scratch_env=scratch_env,
            frontier=frontier,
            hero_seat=hero_seat,
            policy=policy,
            max_opp_steps=max_opp_steps,
            opp_step_batch_size=opp_step_batch_size,
            batch_chunk_size=batch_chunk_size,
        )

        for child in frontier:
            c_snap = child.snap
            is_raise_action = child.act_idx >= RAISE_ACTION_START_IDX
            next_street_raises = current_street_raises + (1 if is_raise_action else 0)
            if c_snap.state is not None:
                c_phase = str(getattr(c_snap.state, "phase", phase)).lower()
                if c_phase != phase:
                    next_street_raises = _extract_street_raises(c_snap.state, fallback=0)
                else:
                    next_street_raises = _extract_street_raises(
                        c_snap.state, fallback=next_street_raises
                    )

            if all(c_snap.done) or c_snap.state is None or not budget.can_expand(depth + 1):
                action_q[child.act_idx] = _estimate_leaf_value_bb(
                    policy, c_snap.state, c_snap.payouts, hero_seat, big_blind
                )
                child_paths_by_action[child.act_idx] = [[]]
            else:
                c_val, c_paths = _dfs_recurse_child_batched(
                    hand_idx=hand_idx,
                    scratch_env=scratch_env,
                    node_snap=c_snap,
                    hero_seat=hero_seat,
                    opp_stats_readonly=opp_stats_readonly,
                    policy=policy,
                    strategy=strategy,
                    big_blind=big_blind,
                    state_dim=state_dim,
                    action_dim=action_dim,
                    include_card_grid=include_card_grid,
                    street_root_phase=phase,
                    street_raises=next_street_raises,
                    depth=depth + 1,
                    budget=budget,
                    max_depth=max_depth,
                    record_all_nodes=record_all_nodes,
                    ring_out=ring_out,
                    child_batch_size=child_batch_size,
                    opp_step_batch_size=opp_step_batch_size,
                    batch_chunk_size=batch_chunk_size,
                    max_opp_steps=max_opp_steps,
                    tie_tol=tie_tol,
                    max_tied_paths=max_tied_paths,
                )
                action_q[child.act_idx] = c_val
                child_paths_by_action[child.act_idx] = c_paths if c_paths else [[]]

            child.snap = None  # type: ignore[assignment]
        frontier.clear()

    if not action_q:
        return _estimate_leaf_value_bb(policy, state, payouts, hero_seat, big_blind), []

    feat = game_state_to_features(
        state,
        state_dim=state_dim,
        hand_history=[],
        recent_k=8,
        opp_stats=opp_stats_readonly,
        include_card_grid=include_card_grid,
    )
    targets = np.zeros(action_dim, dtype=np.float32)
    for idx, q_val in action_q.items():
        if 0 <= idx < action_dim:
            targets[idx] = float(q_val)

    legal_mask_bool = valid_mask.astype(np.bool_)
    best_val = max(action_q.values())
    tied_best_actions = [
        act_idx for act_idx, q_val in action_q.items() if q_val >= best_val - tie_tol
    ]
    primary_best = min(tied_best_actions)

    my_rec = _PendingRecord(
        state=feat,
        legal_mask=legal_mask_bool,
        action_targets=targets,
        best_action=int(primary_best),
        depth=depth,
        phase=phase,
    )

    _, tied_paths = _collect_tied_best_paths(
        my_rec=my_rec,
        action_q=action_q,
        child_paths_by_action=child_paths_by_action,
        tie_tol=tie_tol,
        max_paths=max_tied_paths,
    )

    if record_all_nodes and depth > 0:
        _append_pending_record(ring_out, my_rec, hand_idx=hand_idx)

    return strategy.reduce_node_value(action_q, valid_mask), tied_paths


# ---------------------------------------------------------------------------
# Rule-Opponent Hand Worker (DealerSnapshot + Pooled Scratch Env)
# ---------------------------------------------------------------------------


def _run_rule_hand_worker(args: Tuple[Any, ...]) -> Tuple[int, List[TreeTransition]]:
    (
        hand_idx,
        hand_seed,
        opp_spec,
        start_stack,
        small_blind,
        big_blind,
        state_dim,
        action_dim,
        include_card_grid,
        strategy_name,
        tau,
        max_depth,
        initial_opp_counters,
        record_all_nodes,
        ring_capacity,
    ) = args

    random.seed(hand_seed)
    np.random.seed(hand_seed)

    strategy = build_backup_strategy(strategy_name, tau=tau)
    opp_bot = _make_rule_opponent(opp_spec, hand_seed=hand_seed)

    opp_stats = OpponentStatsTracker()
    opp_stats.counters.update(initial_opp_counters)
    opp_stats.start_new_hand()

    scratch_env = make_heads_up_holdem_env(
        start_stack=start_stack,
        small_blind=small_blind,
        big_blind=big_blind,
    )
    if hasattr(scratch_env.dealer, "stacks"):
        scratch_env.dealer.stacks = [start_stack for _ in scratch_env.dealer.stacks]
    if hasattr(scratch_env.dealer, "button") and hasattr(scratch_env.dealer, "num_players"):
        scratch_env.dealer.button = hand_idx % scratch_env.dealer.num_players

    hero_seat = hand_idx % 2
    obs, state = scratch_env.reset()
    done = [False] * len(obs.get("stacks", [True, True]))
    payouts = [0.0] * len(done)
    opp_stats_readonly = copy.deepcopy(opp_stats)

    feat_dim = (CARD_GRID_DIM if include_card_grid else 0) + state_dim
    ring = TreeRingBuffer(
        capacity=ring_capacity,
        feature_dim=feat_dim,
        action_dim=action_dim,
        opponent_name=opp_spec.name,
    )

    def _plan_rule_dfs(
        o: Dict[str, Any],
        s: Any,
        d: List[bool],
        p: List[float],
        street_root: Optional[str],
        depth: int,
    ) -> float:
        steps = 0
        rng_opp = random.Random(hand_seed + depth * 997)
        while not all(d) and steps < 64:
            actor = int(o.get("action", -1))
            if actor < 0 or s is None or actor == hero_seat:
                break
            if hasattr(opp_bot, "rng"):
                opp_bot.rng = random.Random(rng_opp.randint(0, 2**31 - 1))
            act = opp_bot.decide(s)
            o, s, p, d = scratch_env.step_action(act)
            d = list(d) if isinstance(d, (list, tuple)) else [bool(d)]
            p = list(p) if isinstance(p, (list, tuple)) else [float(p)]
            steps += 1

        if all(d) or s is None or depth >= max_depth:
            hp = float(p[hero_seat]) if hero_seat < len(p) else 0.0
            return hp / max(float(big_blind), 1e-6)

        phase = str(getattr(s, "phase", "preflop")).lower()
        is_root = street_root != phase
        vmask = compute_valid_action_mask(s, action_dim=action_dim)
        cands = _soft_capped_actions(s, vmask, action_dim, is_root)
        if not cands:
            hp = float(p[hero_seat]) if hero_seat < len(p) else 0.0
            return hp / max(float(big_blind), 1e-6)

        parent_snap = capture_dealer_snapshot(scratch_env, o, s, d, p)
        aq: Dict[int, float] = {}
        for a_idx in cands:
            restore_dealer_snapshot(scratch_env, parent_snap)
            cz_act = action_index_to_chipzen(a_idx, parent_snap.state, action_dim=action_dim)
            bo, bs, bp, bd = scratch_env.step_action(cz_act)
            bd_list = list(bd) if isinstance(bd, (list, tuple)) else [bool(bd)]
            bp_list = list(bp) if isinstance(bp, (list, tuple)) else [float(bp)]
            if all(bd_list) or bs is None:
                aq[a_idx] = (float(bp_list[hero_seat]) if hero_seat < len(bp_list) else 0.0) / max(float(big_blind), 1e-6)
            else:
                aq[a_idx] = _plan_rule_dfs(bo, bs, bd_list, bp_list, phase, depth + 1)

        if record_all_nodes or depth == 0:
            feat = game_state_to_features(
                parent_snap.state,
                state_dim=state_dim,
                hand_history=[],
                recent_k=8,
                opp_stats=opp_stats_readonly,
                include_card_grid=include_card_grid,
            )
            targets = np.zeros(action_dim, dtype=np.float32)
            for idx, q_val in aq.items():
                targets[idx] = float(q_val)
            best_a = max(aq.items(), key=lambda kv: kv[1])[0]
            ring.append(
                state=feat,
                legal_mask=vmask.astype(np.bool_),
                action_targets=targets,
                best_action=int(best_a),
                depth=depth,
                phase=phase,
                hand_idx=hand_idx,
            )

        val = strategy.reduce_node_value(aq, vmask)
        del parent_snap
        return val

    _plan_rule_dfs(dict(obs), _fast_clone_value(state), list(done), list(payouts), None, 0)
    return hand_idx, ring.to_transitions(opp_spec.name)


# ---------------------------------------------------------------------------
# Matchup Orchestrator
# ---------------------------------------------------------------------------


def generate_matchup_dataset(
    pool: Sequence[OpponentSpec],
    hands_per_matchup: int = 500,
    start_stack: int = 10000,
    small_blind: int = 50,
    big_blind: int = 100,
    state_dim: int = 81,
    action_dim: int = ACTION_DIM,
    include_card_grid: bool = True,
    strategy_name: str = "bellman_max",
    tau: float = 0.5,
    max_depth: int = 6,
    max_nodes_per_hand: int = 256,
    workers: Optional[int] = None,
    seed: int = 42,
    on_hand_records: Optional[OnHandRecordsCallback] = None,
    retain_records: bool = True,
    record_all_nodes: bool = False,
    batch_hands: int = 16,
    batch_chunk_size: int = 512,
    child_batch_size: int = 64,
    opp_step_batch_size: int = 256,
    max_opp_steps: int = 64,
    checkpoint_device: str = "cpu",
    ring_capacity_per_hand: int = 4096,
    on_hand_ring: Optional[OnHandRingCallback] = None,
) -> Tuple[OpponentSpec, List[TreeTransition]]:
    rng = random.Random(seed)
    opp_spec = rng.choice(list(pool))
    hand_seeds = [rng.randint(0, 2**31 - 1) for _ in range(hands_per_matchup)]

    base_tracker = OpponentStatsTracker()
    initial_counters = dict(base_tracker.counters)
    strategy = build_backup_strategy(strategy_name, tau=tau)

    feat_dim = (CARD_GRID_DIM if include_card_grid else 0) + state_dim
    retained_ring = (
        TreeRingBuffer(
            capacity=max(1, hands_per_matchup * ring_capacity_per_hand),
            feature_dim=feat_dim,
            action_dim=action_dim,
            opponent_name=opp_spec.name,
        )
        if retain_records
        else None
    )

    t0 = time.monotonic()
    completed = 0
    total_streamed = 0
    progress_step = max(1, hands_per_matchup // 5)

    print(
        f"[DataGen] START opp={opp_spec.name} kind={opp_spec.kind} hands={hands_per_matchup} "
        f"strategy={strategy_name} record_all_nodes={record_all_nodes} "
        f"max_depth={max_depth} child_batch={child_batch_size} opp_batch={opp_step_batch_size} "
        f"ckpt_dev={checkpoint_device if opp_spec.kind == 'checkpoint' else 'rule'} "
        f"mode=B_dealer_snap_pooled_env+ChildBatchedDFS seed={seed}"
    )

    def _consume_hand(
        hand_idx: int,
        hand_ring: Optional[TreeRingBuffer] = None,
        hand_records: Optional[List[TreeTransition]] = None,
    ) -> None:
        nonlocal completed, total_streamed
        completed += 1

        if hand_ring is not None:
            rec_count = hand_ring.size
            total_streamed += rec_count
            if on_hand_ring is not None and rec_count > 0:
                on_hand_ring(opp_spec, hand_idx, hand_ring)
            if retained_ring is not None and rec_count > 0:
                retained_ring.extend_from_ring(hand_ring)
            if on_hand_records is not None and rec_count > 0:
                materialized = (
                    hand_records
                    if hand_records is not None
                    else hand_ring.to_transitions(opp_spec.name)
                )
                on_hand_records(opp_spec, hand_idx, materialized)
        else:
            records = hand_records or []
            total_streamed += len(records)
            if on_hand_records is not None and records:
                on_hand_records(opp_spec, hand_idx, records)
            if retained_ring is not None and records:
                for rec in records:
                    retained_ring.append(
                        state=rec.state,
                        legal_mask=rec.legal_mask,
                        action_targets=rec.action_targets,
                        best_action=rec.best_action,
                        depth=rec.depth,
                        phase=rec.phase,
                        hand_idx=rec.hand_idx,
                    )

        if completed % progress_step == 0 or completed == hands_per_matchup:
            dt = max(time.monotonic() - t0, 1e-6)
            print(
                f"[DataGen] opp={opp_spec.name} {completed}/{hands_per_matchup} hands "
                f"recs={total_streamed} rate={completed / dt:.1f} hand/s"
            )

    if opp_spec.kind == "checkpoint" and opp_spec.checkpoint_path:
        if on_hand_ring is None and on_hand_records is None and not retain_records:
            raise ValueError("At least one of on_hand_ring, on_hand_records, or retain_records must be enabled.")
        ckpt_dev = torch.device(checkpoint_device)
        if ckpt_dev.type == "cpu" and workers:
            torch.set_num_threads(max(1, min(int(workers), os.cpu_count() or 1)))
        policy = _BatchedCheckpointPolicy(
            checkpoint_path=opp_spec.checkpoint_path,
            state_dim=state_dim,
            action_dim=action_dim,
            include_card_grid=include_card_grid,
            device=ckpt_dev,
        )
        scratch_env = make_heads_up_holdem_env(
            start_stack=start_stack,
            small_blind=small_blind,
            big_blind=big_blind,
        )
        for chunk_start in range(0, hands_per_matchup, max(1, batch_hands)):
            chunk_ids = list(range(chunk_start, min(chunk_start + batch_hands, hands_per_matchup)))
            for h in chunk_ids:
                h_seed = hand_seeds[h]
                random.seed(h_seed)
                np.random.seed(h_seed)

                tracker = OpponentStatsTracker()
                tracker.counters.update(initial_counters)
                tracker.start_new_hand()
                stats_readonly = copy.deepcopy(tracker)

                if hasattr(scratch_env.dealer, "stacks"):
                    scratch_env.dealer.stacks = [start_stack for _ in scratch_env.dealer.stacks]
                if hasattr(scratch_env.dealer, "button") and hasattr(scratch_env.dealer, "num_players"):
                    scratch_env.dealer.button = h % scratch_env.dealer.num_players

                hero_seat = h % 2
                obs, state = scratch_env.reset()
                done = [False] * len(obs.get("stacks", [True, True]))
                payouts = [0.0] * len(done)
                root_snap = capture_dealer_snapshot(scratch_env, obs, state, done, payouts)

                hand_ring = TreeRingBuffer(
                    capacity=ring_capacity_per_hand,
                    feature_dim=feat_dim,
                    action_dim=action_dim,
                    opponent_name=opp_spec.name,
                )
                _plan_hand_semi_dfs_checkpoint(
                    hand_idx=h,
                    scratch_env=scratch_env,
                    root_snap=root_snap,
                    hero_seat=hero_seat,
                    opp_stats_readonly=stats_readonly,
                    policy=policy,
                    strategy=strategy,
                    big_blind=float(big_blind),
                    state_dim=state_dim,
                    action_dim=action_dim,
                    include_card_grid=include_card_grid,
                    max_depth=max_depth,
                    max_nodes_per_hand=max_nodes_per_hand,
                    record_all_nodes=record_all_nodes,
                    ring_out=hand_ring,
                    child_batch_size=child_batch_size,
                    opp_step_batch_size=opp_step_batch_size,
                    batch_chunk_size=batch_chunk_size,
                    max_opp_steps=max_opp_steps,
                )
                del root_snap
                _consume_hand(h, hand_ring=hand_ring)
                del hand_ring
            gc.collect()
    else:
        max_workers = workers or min(os.cpu_count() or 1, 8)
        tasks = [
            (
                idx,
                hand_seeds[idx],
                opp_spec,
                start_stack,
                small_blind,
                big_blind,
                state_dim,
                action_dim,
                include_card_grid,
                strategy_name,
                tau,
                max_depth,
                initial_counters,
                record_all_nodes,
                ring_capacity_per_hand,
            )
            for idx in range(hands_per_matchup)
        ]
        if max_workers <= 1:
            for t in tasks:
                h_idx, h_records = _run_rule_hand_worker(t)
                _consume_hand(h_idx, hand_records=h_records)
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(_run_rule_hand_worker, t) for t in tasks]
                for fut in as_completed(futures):
                    h_idx, h_records = fut.result()
                    _consume_hand(h_idx, hand_records=h_records)

    all_records = retained_ring.to_transitions(opp_spec.name) if retained_ring is not None else []
    if retain_records:
        all_records.sort(key=lambda r: (r.hand_idx, r.depth))

    elapsed = time.monotonic() - t0
    print(
        f"[DataGen] DONE opp={opp_spec.name} hands={hands_per_matchup} "
        f"streamed_recs={total_streamed} retained={len(all_records)} elapsed={elapsed:.1f}s"
    )
    return opp_spec, all_records


def main() -> None:
    

    parser = argparse.ArgumentParser(description="Generate tree-backed Q-target dataset.")
    parser.add_argument("--hands", type=int, default=500, help="Hands per selected opponent matchup")
    parser.add_argument("--stack", type=int, default=10000)
    parser.add_argument("--sb", type=int, default=50)
    parser.add_argument("--bb", type=int, default=100)
    parser.add_argument("--state-dim", type=int, default=81)
    parser.add_argument("--action-dim", type=int, default=ACTION_DIM)
    parser.add_argument("--no-card-grid", action="store_true")
    parser.add_argument("--strategy", default="bellman_max", choices=["bellman_max", "softmax", "mean"])
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--max-nodes-per-hand", type=int, default=256, help="Kept for CLI compatibility; no truncation")
    parser.add_argument("--batch-hands", type=int, default=16)
    parser.add_argument("--batch-chunk-size", type=int, default=1024)
    parser.add_argument("--child-batch-size", type=int, default=64, help="Max children stepped per DFS frontier batch")
    parser.add_argument("--opp-step-batch-size", type=int, default=512, help="Max opponent decisions per GPU wave")
    parser.add_argument("--max-opp-steps", type=int, default=64)
    parser.add_argument("--checkpoint-device", type=str, default="cpu", help="Device for PolicySnap planning (cpu or cuda)")
    parser.add_argument("--ring-capacity-per-hand", type=int, default=4096)
    parser.add_argument("--root-only", action="store_true", help="Record only depth=0 root transitions")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-stochastic-rules", action="store_true")
    parser.add_argument("--output", default="tree_targets_500h.pkl")
    args = parser.parse_args()

    pool: List[OpponentSpec] = [
        OpponentSpec(name="CallingBot", kind="rule"),
        OpponentSpec(name="ABCBot", kind="rule"),
    ]
    if args.include_stochastic_rules:
        pool.extend([
            OpponentSpec(name="RandomBot", kind="rule"),
            OpponentSpec(name="ManiacBot", kind="rule"),
        ])

    opp_spec, records = generate_matchup_dataset(
        pool=pool,
        hands_per_matchup=args.hands,
        start_stack=args.stack,
        small_blind=args.sb,
        big_blind=args.bb,
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        include_card_grid=not args.no_card_grid,
        strategy_name=args.strategy,
        tau=args.tau,
        max_depth=args.max_depth,
        max_nodes_per_hand=args.max_nodes_per_hand,
        workers=args.workers,
        seed=args.seed,
        record_all_nodes=not args.root_only,
        batch_hands=args.batch_hands,
        batch_chunk_size=args.batch_chunk_size,
        child_batch_size=args.child_batch_size,
        opp_step_batch_size=args.opp_step_batch_size,
        max_opp_steps=args.max_opp_steps,
        checkpoint_device=args.checkpoint_device,
        ring_capacity_per_hand=args.ring_capacity_per_hand,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "opponent": opp_spec.name,
        "strategy": args.strategy,
        "hands": args.hands,
        "action_dim": args.action_dim,
        "state_dim": args.state_dim,
        "include_card_grid": not args.no_card_grid,
        "card_grid_dim": CARD_GRID_DIM,
        "record_all_nodes": not args.root_only,
        "records": records,
    }
    with out_path.open("wb") as f:
        pickle.dump(payload, f)

    print(
        f"Selected opponent={opp_spec.name}, strategy={args.strategy}, "
        f"hands={args.hands}, transitions={len(records)} -> {out_path}"
    )


if __name__ == "__main__":
    main()