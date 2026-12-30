from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from chipzen import Action, GameState

from ChipzenEnv import ChipzenPokerEnv, _format_card, make_heads_up_holdem_env
from DQNBot import (
    ACTION_DIM,
    CARD_GRID_DIM,
    ChipzenDQNBot,
    OpponentStatsTracker,
    encode_card_grid,
    game_state_to_features,
    load_poker_net,
)
from RuleBots import ABCBot, CallingBot, ManiacBot, RandomBot

from HybridPokerQNet import HybridPokerQNet


_ACTION_BUCKETS: List[Tuple[str, range]] = [
    ("fold (0)", range(0, 1)),
    ("check (1)", range(1, 2)),
    ("call (2)", range(2, 3)),
    ("10% bet (3)", range(3, 4)),
    ("33% bet (4)", range(4, 5)),
    ("50% bet (5)", range(5, 6)),
    ("67% bet (6)", range(6, 7)),
    ("100% pot (7)", range(7, 8)),
    ("133% pot (8)", range(8, 9)),
    ("150% pot (9)", range(9, 10)),
    ("200% pot (10)", range(10, 11)),
    ("300% pot (11)", range(11, 12)),
    ("500% pot (12)", range(12, 13)),
]


@dataclass
class MatchStats:
    opponent_name: str
    hands: int = 0
    total_profit_chips: float = 0.0
    total_profit_bb: float = 0.0
    wins: int = 0
    losses: int = 0
    ties: int = 0
    # Model playstyle counters
    decisions: int = 0
    preflop_opportunities: int = 0
    vpip_hands: int = 0
    pfr_hands: int = 0
    bets_or_raises: int = 0
    calls: int = 0
    checks: int = 0
    folds: int = 0
    showdowns: int = 0
    showdown_wins: int = 0
    _hand_vpip: bool = False
    _hand_pfr: bool = False

    def start_hand(self) -> None:
        self._hand_vpip = False
        self._hand_pfr = False

    def record_action(self, action: Action, state: GameState) -> None:
        self.decisions += 1
        phase = str(getattr(state, "phase", "preflop")).lower()
        to_call = int(
            getattr(state, "to_call", None)
            if getattr(state, "to_call", None) is not None
            else (getattr(state, "call_amount", 0) or 0)
        )

        kind_raw = (
            getattr(action, "kind", None)
            or getattr(action, "action", None)
            or getattr(action, "type", None)
            or str(action)
        )
        kind = str(kind_raw).lower().removeprefix("actionkind.").removeprefix("action.")

        if phase == "preflop":
            self.preflop_opportunities += 1

        if kind == "fold":
            self.folds += 1
        elif kind == "check" or (kind == "call" and to_call == 0):
            self.checks += 1
        elif kind == "call":
            self.calls += 1
            if phase == "preflop":
                self._hand_vpip = True
        elif kind in {"raise", "bet", "all_in", "allin"}:
            self.bets_or_raises += 1
            if phase == "preflop":
                self._hand_vpip = True
                self._hand_pfr = True

    def finish_hand(
        self,
        payout_chips: float,
        big_blind: float,
        reached_showdown: bool = False,
    ) -> None:
        self.hands += 1
        profit_bb = float(payout_chips) / max(float(big_blind), 1e-6)
        self.total_profit_chips += float(payout_chips)
        self.total_profit_bb += profit_bb

        if payout_chips > 0:
            self.wins += 1
        elif payout_chips < 0:
            self.losses += 1
        else:
            self.ties += 1

        if self._hand_vpip:
            self.vpip_hands += 1
        if self._hand_pfr:
            self.pfr_hands += 1
        if reached_showdown:
            self.showdowns += 1
            if payout_chips > 0:
                self.showdown_wins += 1

    @property
    def bb_per_100(self) -> float:
        return (self.total_profit_bb / self.hands) * 100.0 if self.hands else 0.0

    @property
    def win_rate(self) -> float:
        return self.wins / self.hands if self.hands else 0.0

    @property
    def vpip(self) -> float:
        return self.vpip_hands / self.hands if self.hands else 0.0

    @property
    def pfr(self) -> float:
        return self.pfr_hands / self.hands if self.hands else 0.0

    @property
    def af(self) -> float:
        return self.bets_or_raises / self.calls if self.calls > 0 else float(self.bets_or_raises)

    @property
    def wtsd(self) -> float:
        return self.showdowns / self.hands if self.hands else 0.0

    @property
    def w_sd(self) -> float:
        return self.showdown_wins / self.showdowns if self.showdowns > 0 else 0.0


def _merge_stats(name: str, parts: List[MatchStats]) -> MatchStats:
    total = MatchStats(opponent_name=name)
    for m in parts:
        total.hands += m.hands
        total.total_profit_chips += m.total_profit_chips
        total.total_profit_bb += m.total_profit_bb
        total.wins += m.wins
        total.losses += m.losses
        total.ties += m.ties
        total.decisions += m.decisions
        total.preflop_opportunities += m.preflop_opportunities
        total.vpip_hands += m.vpip_hands
        total.pfr_hands += m.pfr_hands
        total.bets_or_raises += m.bets_or_raises
        total.calls += m.calls
        total.checks += m.checks
        total.folds += m.folds
        total.showdowns += m.showdowns
        total.showdown_wins += m.showdown_wins
    return total


def _print_stats_table(results: List[MatchStats], total: MatchStats) -> None:
    print("\n" + "=" * 118)
    print("BENCHMARK RESULTS (PER RULEBOT & TOTAL)")
    print("=" * 118)
    header = (
        f"{'Opponent':<12} | {'Hands':>5} | {'BB/100':>8} | {'Net BB':>9} | "
        f"{'Win%':>6} | {'VPIP%':>6} | {'PFR%':>6} | {'AF':>5} | "
        f"{'WTSD%':>6} | {'W$SD%':>6} | {'F/K/C/R':>19}"
    )
    print(header)
    print("-" * 118)

    for m in results + [total]:
        fkcr = f"{m.folds}/{m.checks}/{m.calls}/{m.bets_or_raises}"
        print(
            f"{m.opponent_name:<12} | {m.hands:5d} | {m.bb_per_100:+8.2f} | {m.total_profit_bb:+9.1f} | "
            f"{m.win_rate * 100:5.1f}% | {m.vpip * 100:5.1f}% | {m.pfr * 100:5.1f}% | {m.af:5.2f} | "
            f"{m.wtsd * 100:5.1f}% | {m.w_sd * 100:5.1f}% | {fkcr:>19}"
        )
    print("=" * 118)


def _reset_stacks_cleanly(cz_env: ChipzenPokerEnv, start_stack: int) -> None:
    dealer = getattr(cz_env, "dealer", None)
    if dealer is not None and hasattr(dealer, "stacks"):
        dealer.stacks = [start_stack for _ in dealer.stacks]
    env = getattr(cz_env, "env", None)
    if env is not None and hasattr(env, "reset"):
        try:
            env.reset(reset_stacks=True)
        except TypeError:
            pass


def benchmark_matchup(
    model_bot: ChipzenDQNBot,
    opponent_name: str,
    num_hands: int,
    start_stack: int,
    small_blind: int,
    big_blind: int,
    hand_seeds: List[int],
    agent_seats: List[int],
) -> MatchStats:
    cz_env = make_heads_up_holdem_env(
        start_stack=start_stack,
        small_blind=small_blind,
        big_blind=big_blind,
    )
    stats = MatchStats(opponent_name=opponent_name)

    for idx in range(num_hands):
        seed = hand_seeds[idx]
        agent_seat = agent_seats[idx]
        opp_seat = 1 - agent_seat

        _reset_stacks_cleanly(cz_env, start_stack)
        if hasattr(cz_env.dealer, "button") and hasattr(cz_env.dealer, "num_players"):
            cz_env.dealer.button = idx % cz_env.dealer.num_players

        if opponent_name == "RandomBot":
            opp_bot: Any = RandomBot(seed=seed)
        elif opponent_name == "CallingBot":
            opp_bot = CallingBot()
        elif opponent_name == "ManiacBot":
            opp_bot = ManiacBot(seed=seed)
        elif opponent_name == "ABCBot":
            opp_bot = ABCBot()
        else:
            raise ValueError(f"Unknown opponent: {opponent_name}")

        model_bot.reset_hand_history()
        stats.start_hand()

        obs, state = cz_env.reset()
        done = [False] * len(obs.get("stacks", [True, True]))
        payouts = [0] * len(done)

        while not all(done):
            acting_seat = obs.get("action", -1)
            if acting_seat < 0 or state is None:
                break

            if acting_seat == agent_seat:
                action = model_bot.decide(state)
                stats.record_action(action, state)
            else:
                if opponent_name == "RandomBot":
                    opp_bot.rng = random.Random(seed + stats.decisions)
                action = opp_bot.decide(state)

            obs, state, payouts, done = cz_env.step_action(action)

        board_final = obs.get("community_cards", []) or []
        reached_showdown = len(board_final) == 5 and all(s > 0 for s in (obs.get("stacks") or [1, 1]))
        agent_payout = payouts[agent_seat] if agent_seat < len(payouts) else 0.0
        stats.finish_hand(agent_payout, big_blind=big_blind, reached_showdown=reached_showdown)

    return stats


@dataclass
class ProbeState:
    hole_cards: List[str]
    board: List[str]
    phase: str
    pot: int
    to_call: int
    min_raise: int
    max_raise: int
    your_stack: int
    opponent_stacks: List[int]
    valid_actions: List[str]


@dataclass
class QProbeScenario:
    title: str
    profile_name: str
    state: ProbeState
    opp_stats: OpponentStatsTracker


def _make_opp_tracker(profile: str) -> OpponentStatsTracker:
    tracker = OpponentStatsTracker()
    s = tracker.counters
    s["num_hands"] = 100.0
    s["saw_flop_hands"] = 60.0
    s["3bet_opportunities"] = 25.0
    s["cbet_opportunities"] = 30.0
    s["agg_calls"] = 20.0

    profile = profile.upper()
    if profile == "NIT":
        s["vpip_hands"] = 12.0
        s["pfr_hands"] = 10.0
        s["3bet_hands"] = 1.0
        s["wtsd_hands"] = 18.0
        s["wtsd_win_hands"] = 11.0
        s["wwsf_hands"] = 22.0
        s["agg_bets"] = 12.0
        s["agg_raises"] = 6.0
        s["cbet_hands"] = 18.0
    elif profile == "MANIAC":
        s["vpip_hands"] = 85.0
        s["pfr_hands"] = 65.0
        s["3bet_hands"] = 12.0
        s["wtsd_hands"] = 48.0
        s["wtsd_win_hands"] = 18.0
        s["wwsf_hands"] = 36.0
        s["agg_bets"] = 85.0
        s["agg_raises"] = 55.0
        s["cbet_hands"] = 28.0
    elif profile == "CALLING_STATION":
        s["vpip_hands"] = 78.0
        s["pfr_hands"] = 14.0
        s["3bet_hands"] = 2.0
        s["wtsd_hands"] = 55.0
        s["wtsd_win_hands"] = 20.0
        s["wwsf_hands"] = 25.0
        s["agg_bets"] = 15.0
        s["agg_raises"] = 5.0
        s["agg_calls"] = 90.0
        s["cbet_hands"] = 15.0
    else:  # TAG
        s["vpip_hands"] = 24.0
        s["pfr_hands"] = 20.0
        s["3bet_hands"] = 3.0
        s["wtsd_hands"] = 28.0
        s["wtsd_win_hands"] = 15.0
        s["wwsf_hands"] = 30.0
        s["agg_bets"] = 36.0
        s["agg_raises"] = 18.0
        s["cbet_hands"] = 22.0
    return tracker


def _build_probe_scenarios() -> List[QProbeScenario]:
    return [
        QProbeScenario(
            title="AA preflop open on BTN vs TAG",
            profile_name="TAG",
            state=ProbeState(
                hole_cards=["As", "Ah"],
                board=[],
                phase="preflop",
                pot=150,
                to_call=50,
                min_raise=200,
                max_raise=10000,
                your_stack=9950,
                opponent_stacks=[9900],
                valid_actions=["fold", "call", "raise"],
            ),
            opp_stats=_make_opp_tracker("TAG"),
        ),
        QProbeScenario(
            title="72o facing 3-bet from a NIT preflop",
            profile_name="NIT",
            state=ProbeState(
                hole_cards=["7c", "2d"],
                board=[],
                phase="preflop",
                pot=1200,
                to_call=900,
                min_raise=2400,
                max_raise=10000,
                your_stack=9100,
                opponent_stacks=[9100],
                valid_actions=["fold", "call", "raise"],
            ),
            opp_stats=_make_opp_tracker("NIT"),
        ),
        QProbeScenario(
            title="Facing NIT 3-bet on Turn with top pair",
            profile_name="NIT",
            state=ProbeState(
                hole_cards=["Kh", "Qd"],
                board=["Ks", "8c", "3d", "4h"],
                phase="turn",
                pot=2400,
                to_call=1600,
                min_raise=3200,
                max_raise=8800,
                your_stack=8800,
                opponent_stacks=[8800],
                valid_actions=["fold", "call", "raise"],
            ),
            opp_stats=_make_opp_tracker("NIT"),
        ),
        QProbeScenario(
            title="Nut flush facing pot bet on River vs MANIAC",
            profile_name="MANIAC",
            state=ProbeState(
                hole_cards=["As", "Ks"],
                board=["Qs", "9s", "4s", "2d", "7c"],
                phase="river",
                pot=3000,
                to_call=3000,
                min_raise=6000,
                max_raise=8500,
                your_stack=8500,
                opponent_stacks=[8500],
                valid_actions=["fold", "call", "raise"],
            ),
            opp_stats=_make_opp_tracker("MANIAC"),
        ),
        QProbeScenario(
            title="7-high air facing pot bet on River vs CALLING_STATION",
            profile_name="CALLING_STATION",
            state=ProbeState(
                hole_cards=["7c", "2h"],
                board=["Kd", "9s", "5c", "Jh", "3d"],
                phase="river",
                pot=2000,
                to_call=2000,
                min_raise=4000,
                max_raise=9000,
                your_stack=9000,
                opponent_stacks=[9000],
                valid_actions=["fold", "call", "raise"],
            ),
            opp_stats=_make_opp_tracker("CALLING_STATION"),
        ),
    ]


def _render_card_ascii(hole: List[str], board: List[str]) -> str:
    h_str = " ".join(f"[{_format_card(c)}]" for c in hole) if hole else "[none]"
    b_str = " ".join(f"[{_format_card(c)}]" for c in board) if board else "[preflop / empty]"
    return f"  Hand:  {h_str}\n  Board: {b_str}"


def evaluate_q_values(
    model: nn.Module,
    state_dim: int,
    action_dim: int,
    include_card_grid: bool,
    device: torch.device,
) -> None:
    print("\n" + "=" * 88)
    print("CANONICAL Q-VALUE DIAGNOSTICS")
    print("=" * 88)

    model.eval()
    scenarios = _build_probe_scenarios()

    for sc in scenarios:
        feat = game_state_to_features(
            sc.state,  # type: ignore[arg-type]
            state_dim=state_dim,
            hand_history=[],
            recent_k=8,
            opp_stats=sc.opp_stats,
            include_card_grid=include_card_grid,
        )
        tensor = torch.from_numpy(feat).unsqueeze(0).to(device)
        with torch.no_grad():
            q_vals = model(tensor).squeeze(0).detach().cpu().numpy()

        best_idx = int(np.argmax(q_vals))
        print(f"\nSpot: {sc.title} (Opp={sc.profile_name}, Pot={sc.state.pot}, ToCall={sc.state.to_call})")
        print(_render_card_ascii(sc.state.hole_cards, sc.state.board))

        bucket_parts: List[str] = []
        for label, idx_range in _ACTION_BUCKETS:
            indices = [i for i in idx_range if i < action_dim]
            if not indices:
                continue
            vals = q_vals[indices]
            max_i = indices[int(np.argmax(vals))]
            max_v = float(np.max(vals))
            marker = "*" if max_i == best_idx else ""
            bucket_parts.append(f"{label}: {max_v:+.3f}{marker}")

        print("  Q-summary: " + " | ".join(bucket_parts[:6]))
        print("             " + " | ".join(bucket_parts[6:]))
        print(f"  Argmax action_idx={best_idx} (Q={q_vals[best_idx]:+.3f})")

def _seed_everything(seed: int, deterministic_torch: bool = False) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def _infer_tabular_dim_from_state_dict(
    state_dict: Dict[str, Any],
    fallback: int = 81,
) -> int:
    """Infer tabular_dim from HybridPokerQNet's first linear/MLP weight tensor if present."""
    # for key in (
    #     "tabular_net.0.weight",
    #     "mlp.0.weight",
    #     "trunk.0.weight",
    #     "fc1.weight",
    # ):
    #     tensor = state_dict.get(key)
    #     if isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
    #         return int(tensor.shape[1])
    # for key, tensor in state_dict.items():
    #     if key.endswith(".weight") and isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
    #         # First 2D weight in a hybrid net is often [hidden, card_grid + tabular] or [hidden, tabular]
    #         in_features = int(tensor.shape[1])
    #         if in_features > CARD_GRID_DIM:
    #             return in_features - CARD_GRID_DIM
    #         return in_features
    return int(fallback)


def _load_checkpoint_model(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[nn.Module, int, int, bool, str]:
    """Load either legacy load_poker_net checkpoints or newer HybridPokerQNet snapshots."""
    ckpt = torch.load(checkpoint_path, map_location=str(device), weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected checkpoint format in {checkpoint_path}: {type(ckpt)}")

    raw_state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    has_wrapped_weights = isinstance(raw_state_dict, dict)
    state_dict: Dict[str, Any] = raw_state_dict if has_wrapped_weights else ckpt

    model_type = str(ckpt.get("model_type", "")).lower().strip()
    is_hybrid_ckpt = (
        model_type == "hybrid"
        or bool(ckpt.get("include_card_grid", False))
        or "hidden_dims" in ckpt
        or (has_wrapped_weights and "state_dim" not in ckpt)
    )

    action_dim = int(ckpt.get("action_dim", ACTION_DIM))
    include_card_grid = bool(ckpt.get("include_card_grid", is_hybrid_ckpt))

    if "tabular_dim" in ckpt:
        state_dim = int(ckpt["tabular_dim"])
        print('in ckpt')
    elif "state_dim" in ckpt:
        raw_state_dim = int(ckpt["state_dim"])
        state_dim = max(1, raw_state_dim - CARD_GRID_DIM) if include_card_grid and raw_state_dim > CARD_GRID_DIM else raw_state_dim
        print('state dim in ckpt')
    else:
        state_dim = _infer_tabular_dim_from_state_dict(state_dict, fallback=81)
        print('we infer')

    if is_hybrid_ckpt:
        hidden_dims = list(ckpt.get("hidden_dims") or [128, 128])
        model = HybridPokerQNet(
            tabular_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
        ).to(device)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(
                f"[warn] HybridPokerQNet load_state_dict: "
                f"missing={len(missing)}, unexpected={len(unexpected)}"
            )
        model.eval()
        return model, state_dim, action_dim, include_card_grid, "hybrid"

    # Legacy checkpoints only
    model, loaded_ckpt = load_poker_net(checkpoint_path, map_location=str(device), device=device)
    model_type = str(loaded_ckpt.get("model_type", "mlp")).lower().strip()
    state_dim = int(loaded_ckpt.get("tabular_dim", state_dim))
    action_dim = int(loaded_ckpt.get("action_dim", action_dim))
    include_card_grid = bool(loaded_ckpt.get("include_card_grid", model_type == "hybrid"))
    model.eval()
    return model, state_dim, action_dim, include_card_grid, model_type


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark saved DQN poker checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--hands", type=int, default=2500, help="Hands per RuleBot (default: 2500)")
    parser.add_argument("--stack", type=int, default=10000, help="Starting stack per hand (default: 10000)")
    parser.add_argument("--sb", type=int, default=50, help="Small blind (default: 50)")
    parser.add_argument("--bb", type=int, default=100, help="Big blind (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="Master seed for identical 2,500-hand suite")
    parser.add_argument("--device", default=None, help="Override device (cpu or cuda)")
    args = parser.parse_args()

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # model, ckpt = load_poker_net(args.checkpoint, map_location=str(device), device=device)
    model, state_dim, action_dim, include_card_grid, model_type = _load_checkpoint_model(
        args.checkpoint,
        device=device,
    )
    print(
        f"Loaded {args.checkpoint} "
        f"(type={model_type}, state_dim={state_dim}, action_dim={action_dim}, "
        f"include_card_grid={include_card_grid}, device={device})"
    )
    # model_type = str(ckpt.get("model_type", "mlp")).lower().strip()
    # include_card_grid = model_type == "hybrid"
    # state_dim = int(ckpt.get("tabular_dim", 81))
    # print(ckpt.keys())
    # action_dim = int(ckpt.get("action_dim", ACTION_DIM))

    _seed_everything(args.seed, False)
    rng = random.Random(args.seed)
    hand_seeds = [rng.randint(0, 2**31 - 1) for _ in range(args.hands)]
    agent_seats = [idx % 2 for idx in range(args.hands)]

    opponents = ["RandomBot", "CallingBot", "ManiacBot", "ABCBot"]
    per_opp_stats: List[MatchStats] = []

    print(f"Loaded {args.checkpoint} (type={model_type}, state_dim={state_dim}, device={device})")

    for opp_name in opponents:
        bot = ChipzenDQNBot(
            model=model,
            state_dim=state_dim,
            action_dim=action_dim,
            use_epsilon=False,
            epsilon=0.0,
            device=device,
            include_card_grid=include_card_grid,
        )
        stats = benchmark_matchup(
            model_bot=bot,
            opponent_name=opp_name,
            num_hands=args.hands,
            start_stack=args.stack,
            small_blind=args.sb,
            big_blind=args.bb,
            hand_seeds=hand_seeds,
            agent_seats=agent_seats,
        )
        per_opp_stats.append(stats)

    total_stats = _merge_stats("TOTAL", per_opp_stats)
    _print_stats_table(per_opp_stats, total_stats)

    evaluate_q_values(
        model=model,
        state_dim=state_dim,
        action_dim=action_dim,
        include_card_grid=include_card_grid,
        device=device,
    )


if __name__ == "__main__":
    main()