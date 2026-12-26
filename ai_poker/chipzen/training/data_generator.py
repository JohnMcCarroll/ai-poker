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
            indices = np.arange(other.size)
        else:
            start = other.write_idx
            indices = (np.arange(other.size) + start) % other.capacity

        for idx in indices:
            self.append(
                state=other.states[idx],
                legal_mask=other.legal_masks[idx],
                action_targets=other.action_targets[idx],
                best_action=int(other.best_actions[idx]),
                depth=int(other.depths[idx]),
                phase=ID_TO_PHASE[int(other.phases[idx]) % len(ID_TO_PHASE)],
                hand_idx=int(other.hand_indices[idx]),
            )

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

    def decide_batch(
        self,
        states: Sequence[Any],
        chunk_size: int = 512,
    ) -> List[int]:
        if not states:
            return []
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
                for st in states
            ],
            dtype=np.float32,
        )
        masks = np.asarray(
            [compute_valid_action_mask(st, action_dim=self.action_dim) for st in states],
            dtype=bool,
        )

        best_indices: List[int] = []
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.inference_mode():
            for start in range(0, len(states), chunk_size):
                end = min(start + chunk_size, len(states))
                x = torch.from_numpy(feats[start:end]).to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    q_vals = self.model(x).float().cpu().numpy()
                m = masks[start:end]
                masked_q = np.where(m, q_vals, -1e9)
                best_indices.extend(int(i) for i in np.argmax(masked_q, axis=1))
        return best_indices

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
                    attrs[attr] = copy.deepcopy(val)
    obs_copy = {
        k: (copy.deepcopy(v) if isinstance(v, (list, dict, tuple, set)) else v)
        for k, v in obs.items()
    }
    return DealerSnapshot(
        attrs=attrs,
        obs=obs_copy,
        state=copy.deepcopy(state),
        done=tuple(bool(x) for x in done),
        payouts=tuple(float(x) for x in payouts),
    )


def restore_dealer_snapshot(scratch_env: ChipzenPokerEnv, snap: DealerSnapshot) -> None:
    dealer = getattr(scratch_env, "dealer", None)
    if dealer is not None:
        for attr, val in snap.attrs.items():
            if hasattr(dealer, attr):
                try:
                    setattr(dealer, attr, copy.deepcopy(val))
                except Exception:
                    pass
    if hasattr(scratch_env, "_last_obs"):
        try:
            scratch_env._last_obs = copy.deepcopy(snap.obs)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Semi Depth-First Exhaustive Tree Search (Batched Checkpoint Opponents)
# ---------------------------------------------------------------------------


def _advance_opponent_dfs(
    scratch_env: ChipzenPokerEnv,
    obs: Dict[str, Any],
    state: Any,
    done: List[bool],
    payouts: List[float],
    hero_seat: int,
    policy: _BatchedCheckpointPolicy,
    max_steps: int = 64,
) -> Tuple[Dict[str, Any], Any, List[bool], List[float]]:
    steps = 0
    while not all(done) and steps < max_steps:
        actor = int(obs.get("action", -1))
        if actor < 0 or state is None or actor == hero_seat:
            break
        act_idx = policy.decide_batch([state], chunk_size=1)[0]
        opp_action = action_index_to_chipzen(act_idx, state, action_dim=policy.action_dim)
        obs, state, payouts, done = scratch_env.step_action(opp_action)
        done = list(done) if isinstance(done, (list, tuple)) else [bool(done)]
        payouts = list(payouts) if isinstance(payouts, (list, tuple)) else [float(payouts)]
        steps += 1
    return obs, state, done, payouts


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
    record_all_nodes: bool,
    ring_out: TreeRingBuffer,
    pending_checkpoint_nodes: Optional[List[Tuple[DealerSnapshot, int, Optional[str]]]] = None,
) -> float:
    """Exhaustive semi-DFS over a hand using DealerSnapshot + pooled scratch_env.

    If `pending_checkpoint_nodes` is provided, collects frontier nodes at the
    current depth for a batched opponent pass before recursing into children.
    """
    restore_dealer_snapshot(scratch_env, root_snap)
    obs, state, done, payouts = _advance_opponent_dfs(
        scratch_env=scratch_env,
        obs=dict(root_snap.obs),
        state=copy.deepcopy(root_snap.state),
        done=list(root_snap.done),
        payouts=list(root_snap.payouts),
        hero_seat=hero_seat,
        policy=policy,
    )

    if all(done) or state is None or root_snap.obs is None:
        hp = float(payouts[hero_seat]) if hero_seat < len(payouts) else 0.0
        return hp / max(big_blind, 1e-6)

    depth = int(root_snap.obs.get("_depth", 0)) if False else 0
    return _dfs_recurse(
        hand_idx=hand_idx,
        scratch_env=scratch_env,
        obs=obs,
        state=state,
        done=done,
        payouts=payouts,
        hero_seat=hero_seat,
        opp_stats_readonly=opp_stats_readonly,
        policy=policy,
        strategy=strategy,
        big_blind=big_blind,
        state_dim=state_dim,
        action_dim=action_dim,
        include_card_grid=include_card_grid,
        street_root_phase=None,
        depth=depth,
        max_depth=max_depth,
        record_all_nodes=record_all_nodes,
        ring_out=ring_out,
    )


def _dfs_recurse(
    hand_idx: int,
    scratch_env: ChipzenPokerEnv,
    obs: Dict[str, Any],
    state: Any,
    done: List[bool],
    payouts: List[float],
    hero_seat: int,
    opp_stats_readonly: OpponentStatsTracker,
    policy: _BatchedCheckpointPolicy,
    strategy: BackupStrategy,
    big_blind: float,
    state_dim: int,
    action_dim: int,
    include_card_grid: bool,
    street_root_phase: Optional[str],
    depth: int,
    max_depth: int,
    record_all_nodes: bool,
    ring_out: TreeRingBuffer,
) -> float:
    if all(done) or state is None or depth >= max_depth:
        hp = float(payouts[hero_seat]) if hero_seat < len(payouts) else 0.0
        return hp / max(big_blind, 1e-6)

    phase = str(getattr(state, "phase", "preflop")).lower()
    is_root_of_street = street_root_phase != phase
    valid_mask = compute_valid_action_mask(state, action_dim=action_dim)
    candidate_actions = _soft_capped_actions(
        state=state,
        valid_mask=valid_mask,
        action_dim=action_dim,
        is_root_of_street=is_root_of_street,
    )
    if not candidate_actions:
        hp = float(payouts[hero_seat]) if hero_seat < len(payouts) else 0.0
        return hp / max(big_blind, 1e-6)

    # Capture compact snapshot once before branching; eagerly discard after loop.
    parent_snap = capture_dealer_snapshot(scratch_env, obs, state, done, payouts)
    action_q: Dict[int, float] = {}

    for act_idx in candidate_actions:
        restore_dealer_snapshot(scratch_env, parent_snap)
        cz_act = action_index_to_chipzen(act_idx, parent_snap.state, action_dim=action_dim)
        b_obs, b_state, b_payouts, b_done = scratch_env.step_action(cz_act)
        b_done_list = list(b_done) if isinstance(b_done, (list, tuple)) else [bool(b_done)]
        b_payouts_list = list(b_payouts) if isinstance(b_payouts, (list, tuple)) else [float(b_payouts)]

        if all(b_done_list) or b_state is None:
            hp = float(b_payouts_list[hero_seat]) if hero_seat < len(b_payouts_list) else 0.0
            action_q[act_idx] = hp / max(big_blind, 1e-6)
            continue

        b_obs, b_state, b_done_list, b_payouts_list = _advance_opponent_dfs(
            scratch_env=scratch_env,
            obs=b_obs,
            state=b_state,
            done=b_done_list,
            payouts=b_payouts_list,
            hero_seat=hero_seat,
            policy=policy,
        )
        action_q[act_idx] = _dfs_recurse(
            hand_idx=hand_idx,
            scratch_env=scratch_env,
            obs=b_obs,
            state=b_state,
            done=b_done_list,
            payouts=b_payouts_list,
            hero_seat=hero_seat,
            opp_stats_readonly=opp_stats_readonly,
            policy=policy,
            strategy=strategy,
            big_blind=big_blind,
            state_dim=state_dim,
            action_dim=action_dim,
            include_card_grid=include_card_grid,
            street_root_phase=phase,
            depth=depth + 1,
            max_depth=max_depth,
            record_all_nodes=record_all_nodes,
            ring_out=ring_out,
        )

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
        for idx, q_val in action_q.items():
            targets[idx] = float(q_val)
        best_action = max(action_q.items(), key=lambda kv: kv[1])[0]
        ring_out.append(
            state=feat,
            legal_mask=valid_mask.astype(np.bool_),
            action_targets=targets,
            best_action=int(best_action),
            depth=depth,
            phase=phase,
            hand_idx=hand_idx,
        )

    # Explicitly release snapshot references before returning up the DFS stack.
    del parent_snap
    return strategy.reduce_node_value(action_q, valid_mask)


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

    _plan_rule_dfs(dict(obs), copy.deepcopy(state), list(done), list(payouts), None, 0)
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
    record_all_nodes: bool = True,
    batch_hands: int = 16,
    batch_chunk_size: int = 512,
    ring_capacity_per_hand: int = 4096,
    on_hand_ring: Optional[Callable[[OpponentSpec, int, TreeRingBuffer], None]] = None,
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
        f"max_depth={max_depth} mode=B_dealer_snap_pooled_env+DFS seed={seed}"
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
        policy = _BatchedCheckpointPolicy(
            checkpoint_path=opp_spec.checkpoint_path,
            state_dim=state_dim,
            action_dim=action_dim,
            include_card_grid=include_card_grid,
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
                    record_all_nodes=record_all_nodes,
                    ring_out=hand_ring,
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
    parser.add_argument("--batch-chunk-size", type=int, default=512)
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