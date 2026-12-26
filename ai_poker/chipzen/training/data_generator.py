from __future__ import annotations

import argparse
import copy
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
# Data records & callbacks
# ---------------------------------------------------------------------------


@dataclass
class TreeTransition:
    state: np.ndarray               # (CARD_GRID_DIM + state_dim,) or (state_dim,)
    legal_mask: np.ndarray          # (ACTION_DIM,) bool
    action_targets: np.ndarray      # (ACTION_DIM,) float32 (NaN/0 for illegal)
    best_action: int
    depth: int
    phase: str
    opponent_name: str
    hand_idx: int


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
# Opponent Pool & Helpers
# ---------------------------------------------------------------------------


@dataclass
class OpponentSpec:
    name: str
    kind: str  # "rule" | "checkpoint"
    seed: Optional[int] = None
    checkpoint_path: Optional[str] = None


class _CheckpointPolicyOpponent:
    """Lightweight CPU wrapper around a saved HybridPokerQNet snapshot."""

    def __init__(
        self,
        checkpoint_path: str,
        state_dim: int,
        action_dim: int,
        include_card_grid: bool,
    ) -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        hidden_dims = list(ckpt.get("hidden_dims") or [128, 128])
        ckpt_tab_dim = int(ckpt.get("tabular_dim", state_dim))
        ckpt_act_dim = int(ckpt.get("action_dim", action_dim))
        self.include_card_grid = bool(ckpt.get("include_card_grid", include_card_grid))
        self.state_dim = ckpt_tab_dim
        self.action_dim = ckpt_act_dim

        self.model = HybridPokerQNet(
            tabular_dim=ckpt_tab_dim,
            action_dim=ckpt_act_dim,
            hidden_dims=hidden_dims,
        )
        state_dict = ckpt.get("model_state_dict") or ckpt
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

    def decide(self, state: Any) -> Action:
        feat = game_state_to_features(
            state,
            state_dim=self.state_dim,
            hand_history=[],
            recent_k=8,
            opp_stats=None,
            include_card_grid=self.include_card_grid,
        )
        mask = compute_valid_action_mask(state, action_dim=self.action_dim)
        with torch.no_grad():
            x = torch.from_numpy(feat).unsqueeze(0)
            q_vals = self.model(x).squeeze(0).numpy()
        masked_q = np.where(mask, q_vals, -1e9)
        best_idx = int(np.argmax(masked_q))
        return action_index_to_chipzen(best_idx, state, action_dim=self.action_dim)


def _make_opponent(
    spec: OpponentSpec,
    hand_seed: int,
    state_dim: int = 81,
    action_dim: int = ACTION_DIM,
    include_card_grid: bool = True,
) -> Any:
    if spec.kind == "checkpoint" and spec.checkpoint_path:
        return _CheckpointPolicyOpponent(
            checkpoint_path=spec.checkpoint_path,
            state_dim=state_dim,
            action_dim=action_dim,
            include_card_grid=include_card_grid,
        )
    if spec.name == "CallingBot":
        return CallingBot()
    if spec.name == "ABCBot":
        return ABCBot()
    if spec.name == "RandomBot":
        return RandomBot(seed=hand_seed)
    if spec.name == "ManiacBot":
        return ManiacBot(seed=hand_seed)
    raise ValueError(f"Unsupported opponent: name={spec.name}, kind={spec.kind}")


def _action_kind(action: Action) -> str:
    raw = (
        getattr(action, "kind", None)
        or getattr(action, "action", None)
        or getattr(action, "type", None)
        or str(action)
    )
    return str(raw).lower().removeprefix("actionkind.").removeprefix("action.")


def _phase_to_id(phase: Any) -> int:
    p = str(phase or "preflop").lower()
    return {"preflop": 0, "flop": 1, "turn": 2, "river": 3}.get(p, 0)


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

    # Soft cap after root decision on a street: {fold, check/call, min_raise, jam}
    allowed: List[int] = []
    if 0 in valid_indices:
        allowed.append(0)  # fold
    if 1 in valid_indices:
        allowed.append(1)  # check
    if 2 in valid_indices:
        allowed.append(2)  # call

    raise_indices = [i for i in valid_indices if i >= 3]
    if raise_indices:
        allowed.append(raise_indices[0])           # min_raise bucket
        if raise_indices[-1] != raise_indices[0]:
            allowed.append(raise_indices[-1])      # jam / largest raise bucket

    return list(dict.fromkeys(allowed))


def _clone_env_for_branch(cz_env: ChipzenPokerEnv) -> ChipzenPokerEnv:
    """Deep-copy env & dealer so deck order and remaining board cards stay identical."""
    try:
        return copy.deepcopy(cz_env)
    except Exception:
        cloned = make_heads_up_holdem_env(
            start_stack=int(cz_env.dealer.stacks[0]),
            small_blind=50,
            big_blind=100,
        )
        dealer = getattr(cz_env, "dealer", None)
        c_dealer = getattr(cloned, "dealer", None)
        if dealer is not None and c_dealer is not None:
            for attr in ("deck", "cards", "board", "community_cards", "stacks", "button", "pot"):
                if hasattr(dealer, attr) and hasattr(c_dealer, attr):
                    try:
                        setattr(c_dealer, attr, copy.deepcopy(getattr(dealer, attr)))
                    except Exception:
                        pass
        return cloned


def _advance_until_hero_or_terminal(
    cz_env: ChipzenPokerEnv,
    obs: Dict[str, Any],
    state: Any,
    done: List[bool],
    payouts: List[float],
    hero_seat: int,
    opp_bot: Any,
    opp_rng: random.Random,
    max_steps: int = 64,
) -> Tuple[Dict[str, Any], Any, List[bool], List[float]]:
    """Advance deterministic/sampled opponent turns without mutating opp_stats."""
    steps = 0
    while not all(done) and steps < max_steps:
        actor = int(obs.get("action", -1))
        if actor < 0 or state is None:
            break
        if actor == hero_seat:
            return obs, state, done, payouts

        if hasattr(opp_bot, "rng"):
            opp_bot.rng = random.Random(opp_rng.randint(0, 2**31 - 1))
        opp_action = opp_bot.decide(state)
        obs, state, payouts, done = cz_env.step_action(opp_action)
        steps += 1
    return obs, state, done, payouts


def _plan_node(
    cz_env: ChipzenPokerEnv,
    obs: Dict[str, Any],
    state: Any,
    done: List[bool],
    payouts: List[float],
    hero_seat: int,
    big_blind: float,
    opp_spec: OpponentSpec,
    opp_bot: Any,
    hand_seed: int,
    opp_stats_readonly: OpponentStatsTracker,
    strategy: BackupStrategy,
    state_dim: int,
    action_dim: int,
    include_card_grid: bool,
    street_root_phase: Optional[str],
    depth: int,
    max_depth: int,
    collected_records: List[TreeTransition],
    hand_idx: int,
    node_budget: List[int],
    record_all_nodes: bool = True,
) -> float:
    obs, state, done, payouts = _advance_until_hero_or_terminal(
        cz_env=cz_env,
        obs=obs,
        state=state,
        done=done,
        payouts=payouts,
        hero_seat=hero_seat,
        opp_bot=opp_bot,
        opp_rng=random.Random(hand_seed + depth * 997),
    )

    if all(done) or state is None or depth >= max_depth or node_budget[0] <= 0:
        hero_payout = float(payouts[hero_seat]) if hero_seat < len(payouts) else 0.0
        return hero_payout / max(big_blind, 1e-6)

    node_budget[0] -= 1
    phase = str(getattr(state, "phase", "preflop")).lower()
    is_root_of_street = street_root_phase != phase
    next_street_root_phase = phase

    valid_mask = compute_valid_action_mask(state, action_dim=action_dim)
    candidate_actions = _soft_capped_actions(
        state=state,
        valid_mask=valid_mask,
        action_dim=action_dim,
        is_root_of_street=is_root_of_street,
    )
    if not candidate_actions:
        hero_payout = float(payouts[hero_seat]) if hero_seat < len(payouts) else 0.0
        return hero_payout / max(big_blind, 1e-6)

    action_q: Dict[int, float] = {}
    for act_idx in candidate_actions:
        branch_env = _clone_env_for_branch(cz_env)
        chipzen_action = action_index_to_chipzen(act_idx, state, action_dim=action_dim)
        b_obs, b_state, b_payouts, b_done = branch_env.step_action(chipzen_action)
        b_done_list = list(b_done) if isinstance(b_done, (list, tuple)) else [bool(b_done)]

        if all(b_done_list) or b_state is None:
            p_val = float(b_payouts[hero_seat]) if hero_seat < len(b_payouts) else 0.0
            action_q[act_idx] = p_val / max(big_blind, 1e-6)
        else:
            action_q[act_idx] = _plan_node(
                cz_env=branch_env,
                obs=b_obs,
                state=b_state,
                done=b_done_list,
                payouts=list(b_payouts),
                hero_seat=hero_seat,
                big_blind=big_blind,
                opp_spec=opp_spec,
                opp_bot=opp_bot,
                hand_seed=hand_seed,
                opp_stats_readonly=opp_stats_readonly,
                strategy=strategy,
                state_dim=state_dim,
                action_dim=action_dim,
                include_card_grid=include_card_grid,
                street_root_phase=next_street_root_phase,
                depth=depth + 1,
                max_depth=max_depth,
                collected_records=collected_records,
                hand_idx=hand_idx,
                node_budget=node_budget,
                record_all_nodes=record_all_nodes,
            )

    node_val = strategy.reduce_node_value(action_q, valid_mask)

    if record_all_nodes or depth == 0:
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
            targets[idx] = float(q_val)
        best_action = max(action_q.items(), key=lambda kv: kv[1])[0]
        collected_records.append(
            TreeTransition(
                state=feat,
                legal_mask=valid_mask.astype(np.bool_),
                action_targets=targets,
                best_action=int(best_action),
                depth=depth,
                phase=phase,
                opponent_name=opp_spec.name,
                hand_idx=hand_idx,
            )
        )

    return node_val


# ---------------------------------------------------------------------------
# Hand Worker (Random-Line Stats + Planned Targets)
# ---------------------------------------------------------------------------


def _run_single_hand_worker(args: Tuple[Any, ...]) -> Tuple[int, List[TreeTransition]]:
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
        max_nodes_per_hand,
        initial_opp_counters,
        record_all_nodes,
    ) = args

    random.seed(hand_seed)
    np.random.seed(hand_seed)

    strategy = build_backup_strategy(strategy_name, tau=tau)
    opp_bot = _make_opponent(
        opp_spec,
        hand_seed=hand_seed,
        state_dim=state_dim,
        action_dim=action_dim,
        include_card_grid=include_card_grid,
    )

    opp_stats = OpponentStatsTracker()
    opp_stats.counters.update(initial_opp_counters)
    opp_stats.start_new_hand()

    cz_env = make_heads_up_holdem_env(
        start_stack=start_stack,
        small_blind=small_blind,
        big_blind=big_blind,
    )
    if hasattr(cz_env.dealer, "stacks"):
        cz_env.dealer.stacks = [start_stack for _ in cz_env.dealer.stacks]
    if hasattr(cz_env.dealer, "button") and hasattr(cz_env.dealer, "num_players"):
        cz_env.dealer.button = hand_idx % cz_env.dealer.num_players

    hero_seat = hand_idx % 2
    obs, state = cz_env.reset()
    done = [False] * len(obs.get("stacks", [True, True]))
    payouts = [0.0] * len(done)

    # Read-only snapshot of opp_stats for all nodes in this hand's planning tree.
    opp_stats_readonly = copy.deepcopy(opp_stats)

    # 1. Plan from the initial root decision point on the preserved deck.
    records: List[TreeTransition] = []
    root_env = _clone_env_for_branch(cz_env)
    node_budget = [max_nodes_per_hand]
    _plan_node(
        cz_env=root_env,
        obs=dict(obs),
        state=copy.deepcopy(state),
        done=list(done),
        payouts=list(payouts),
        hero_seat=hero_seat,
        big_blind=float(big_blind),
        opp_spec=opp_spec,
        opp_bot=opp_bot,
        hand_seed=hand_seed,
        opp_stats_readonly=opp_stats_readonly,
        strategy=strategy,
        state_dim=state_dim,
        action_dim=action_dim,
        include_card_grid=include_card_grid,
        street_root_phase=None,
        depth=0,
        max_depth=max_depth,
        collected_records=records,
        hand_idx=hand_idx,
        node_budget=node_budget,
        record_all_nodes=record_all_nodes,
    )

    # 2. Walk one random valid line through the actual hand to update opp_stats.
    line_rng = random.Random(hand_seed ^ 0x5A5A5A)
    prev_phase = str(getattr(state, "phase", "preflop")).lower() if state is not None else "preflop"

    while not all(done):
        actor = int(obs.get("action", -1))
        if actor < 0 or state is None:
            break
        cur_phase = str(getattr(state, "phase", prev_phase)).lower()
        if cur_phase != prev_phase:
            opp_stats.on_street_change(_phase_to_id(cur_phase))
            prev_phase = cur_phase

        if actor == hero_seat:
            mask = compute_valid_action_mask(state, action_dim=action_dim)
            valid = [i for i in range(action_dim) if mask[i]]
            chosen_idx = line_rng.choice(valid) if valid else 1
            act = action_index_to_chipzen(chosen_idx, state, action_dim=action_dim)
        else:
            if hasattr(opp_bot, "rng"):
                opp_bot.rng = random.Random(line_rng.randint(0, 2**31 - 1))
            act = opp_bot.decide(state)
            kind = _action_kind(act)
            to_call = int(getattr(state, "to_call", 0) or 0)
            phase_id = _phase_to_id(cur_phase)
            if kind in {"raise", "bet", "all_in", "allin"}:
                opp_stats.record_opponent_action(
                    phase_id=phase_id,
                    action_type="raise" if to_call > 0 else "bet",
                    facing_open_raise=(phase_id == 0 and to_call > 0),
                )
            elif kind == "call" and to_call > 0:
                opp_stats.record_opponent_action(phase_id=phase_id, action_type="call")

        obs, state, payouts, done = cz_env.step_action(act)

    board_final = obs.get("community_cards", []) or []
    reached_showdown = len(board_final) == 5 and all(s > 0 for s in (obs.get("stacks") or [1, 1]))
    opp_payout = float(payouts[1 - hero_seat]) if len(payouts) > 1 else 0.0
    opp_stats.record_hand_outcome(reached_showdown=reached_showdown, opp_won_hand=(opp_payout > 0))

    return hand_idx, records


# ---------------------------------------------------------------------------
# Matchup Orchestrator (Per-Hand Streaming)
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
) -> Tuple[OpponentSpec, List[TreeTransition]]:
    rng = random.Random(seed)
    opp_spec = rng.choice(list(pool))
    hand_seeds = [rng.randint(0, 2**31 - 1) for _ in range(hands_per_matchup)]

    base_tracker = OpponentStatsTracker()
    initial_counters = dict(base_tracker.counters)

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
            max_nodes_per_hand,
            initial_counters,
            record_all_nodes,
        )
        for idx in range(hands_per_matchup)
    ]

    max_workers = workers or min(os.cpu_count() or 1, 8)
    all_records: List[TreeTransition] = []
    t0 = time.monotonic()
    completed = 0
    total_streamed = 0
    progress_step = max(1, hands_per_matchup // 5)

    print(
        f"[DataGen] START opp={opp_spec.name} kind={opp_spec.kind} hands={hands_per_matchup} "
        f"strategy={strategy_name} record_all_nodes={record_all_nodes} "
        f"workers={max_workers} max_depth={max_depth} seed={seed}"
    )

    def _consume_hand(hand_idx: int, hand_records: List[TreeTransition]) -> None:
        nonlocal completed, total_streamed
        completed += 1
        total_streamed += len(hand_records)
        if on_hand_records is not None and hand_records:
            on_hand_records(opp_spec, hand_idx, hand_records)
        if retain_records:
            all_records.extend(hand_records)
        if completed % progress_step == 0 or completed == hands_per_matchup:
            dt = max(time.monotonic() - t0, 1e-6)
            print(
                f"[DataGen] opp={opp_spec.name} {completed}/{hands_per_matchup} hands "
                f"recs={total_streamed} rate={completed / dt:.1f} hand/s"
            )

    if max_workers <= 1:
        for t in tasks:
            h_idx, h_records = _run_single_hand_worker(t)
            _consume_hand(h_idx, h_records)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_run_single_hand_worker, t) for t in tasks]
            for fut in as_completed(futures):
                h_idx, h_records = fut.result()
                _consume_hand(h_idx, h_records)

    if retain_records:
        all_records.sort(key=lambda r: (r.hand_idx, r.depth))

    elapsed = time.monotonic() - t0
    print(
        f"[DataGen] DONE opp={opp_spec.name} hands={hands_per_matchup} "
        f"streamed_recs={total_streamed} retained={len(all_records)} elapsed={elapsed:.1f}s"
    )
    return opp_spec, all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tree-backed Q-target dataset in parallel.")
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
    parser.add_argument("--max-nodes-per-hand", type=int, default=256)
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