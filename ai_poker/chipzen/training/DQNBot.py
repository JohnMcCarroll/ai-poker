from __future__ import annotations

import random
import numpy as np
import torch
import torch.nn as nn
from chipzen import Action, Bot, GameState
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from HybridPokerQNet import HybridPokerQNet
from RuleBots import chipzen_action_to_index


_PHASE_TO_ID = {
    "preflop": 0,
    "flop": 1,
    "turn": 2,
    "river": 3,
}

_PHASE_TO_NUM = {
    "preflop": 0.0,
    "flop": 0.33,
    "turn": 0.67,
    "river": 1.0,
}

_RANK_TO_NUM = {
    "2": 2 / 14.0,
    "3": 3 / 14.0,
    "4": 4 / 14.0,
    "5": 5 / 14.0,
    "6": 6 / 14.0,
    "7": 7 / 14.0,
    "8": 8 / 14.0,
    "9": 9 / 14.0,
    "T": 10 / 14.0,
    "10": 10 / 14.0,
    "J": 11 / 14.0,
    "Q": 12 / 14.0,
    "K": 13 / 14.0,
    "A": 14 / 14.0,
}

_SUIT_TO_NUM = {
    "c": 0.25,
    "d": 0.50,
    "h": 0.75,
    "s": 1.00,
}

_PHASE_TO_ID = {
    "preflop": 0,
    "flop": 1,
    "turn": 2,
    "river": 3,
}

# Action codes for numeric NN encoding
ACT_BLIND = 0
ACT_CHECK = 1
ACT_CALL = 2
ACT_BET_RAISE = 3

# NN size
INPUT_DIM = 81
ACTION_DIM = 13
HIDDEN_DIMS = [128]*5

from collections import Counter


_RANK_STR_TO_INT = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}

CARD_GRID_SHAPE = (6, 4, 14)
CARD_GRID_DIM = 6 * 4 * 14  # 336

_SUIT_TO_ROW = {"c": 0, "d": 1, "h": 2, "s": 3}


import numpy as np

def compute_valid_action_mask(state: Any, action_dim: int = 13) -> np.ndarray:
    """Boolean mask of shape (action_dim,) for legal discrete indices in `state`."""
    mask = np.zeros(action_dim, dtype=bool)

    to_call = int(getattr(state, "to_call", 0) or 0)
    min_raise = int(getattr(state, "min_raise", 0) or 0)
    max_raise = int(getattr(state, "max_raise", 0) or 0)
    valid_actions = {str(a).lower() for a in (getattr(state, "valid_actions", None) or [])}

    can_fold = to_call > 0 and ("fold" in valid_actions or not valid_actions)
    can_check = ("check" in valid_actions) or (to_call == 0) or not valid_actions
    can_call = ("call" in valid_actions) or (to_call == 0) or not valid_actions
    can_raise = (max_raise > max(to_call, min_raise - 1)) and (
        ("raise" in valid_actions) or ("bet" in valid_actions) or not valid_actions
    )

    if can_fold:
        mask[0] = True
    if can_check:
        mask[1] = True
    if can_call:
        mask[2] = True
    if can_raise:
        mask[3:action_dim] = True

    # Safety net: never return an all-False mask
    if not mask.any():
        mask[1:3] = True
    return mask

def encode_card_grid(hole: List[Any], board: List[Any]) -> np.ndarray:
    """Encode hole and board cards into a (6, 4, 14) binary float32 tensor.

    Channels:
      0: hole cards (up to 2)
      1: flop cards (board[0:3])
      2: turn card  (board[3:4])
      3: river card (board[4:5])
      4: all visible cards (hole + board)
      5: board-only cards (flop + turn + river)
    Rank axis (14): index 0 = Ace-low, indices 1..12 = 2..K, index 13 = Ace-high.
    """
    grid = np.zeros(CARD_GRID_SHAPE, dtype=np.float32)

    def _place(channel: int, cards: List[Any]) -> None:
        for card in cards:
            r_int, s_char = _card_rank_suit_ints(card)
            row = _SUIT_TO_ROW.get(s_char, -1)
            if r_int < 2 or row < 0:
                continue
            col = r_int - 1  # '2' -> 1, ..., 'K' -> 12, 'A' -> 13
            grid[channel, row, col] = 1.0
            if r_int == 14:
                grid[channel, row, 0] = 1.0  # Ace-low wrap for wheel straights

    _place(0, hole[:2])
    _place(1, board[:3])
    _place(2, board[3:4])
    _place(3, board[4:5])

    grid[4] = np.maximum.reduce([grid[0], grid[1], grid[2], grid[3]])
    grid[5] = np.maximum.reduce([grid[1], grid[2], grid[3]])
    return grid


def _card_rank_suit_ints(card: Any) -> Tuple[int, str]:
    """Return (rank_int_2_to_14, suit_char_lower) or (0, '') if invalid/empty."""
    if card is None:
        return 0, ""

    rank_attr = getattr(card, "rank", None)
    suit_attr = getattr(card, "suit", None)
    if rank_attr is not None and suit_attr is not None:
        r_int = _RANK_STR_TO_INT.get(str(rank_attr).upper(), 0)
        s_str = str(suit_attr).strip().lower()[:1]
        return r_int, s_str

    text = str(card).strip()
    if len(text) >= 2:
        r_part = text[:-1].upper()
        s_part = text[-1].lower()
        r_int = _RANK_STR_TO_INT.get(r_part, _RANK_STR_TO_INT.get(text[0].upper(), 0))
        return r_int, s_part

    return 0, ""


def _has_five_card_straight(ranks: List[int]) -> bool:
    """Return True if `ranks` contains 5 consecutive ranks (Ace=14 also counts as 1)."""
    unique_ranks = set(r for r in ranks if r > 0)
    if 14 in unique_ranks:
        unique_ranks.add(1)
    if len(unique_ranks) < 5:
        return False

    ordered = sorted(unique_ranks)
    streak = 1
    for i in range(1, len(ordered)):
        if ordered[i] == ordered[i - 1] + 1:
            streak += 1
            if streak >= 5:
                return True
        else:
            streak = 1
    return False


def _has_straight_draw_type(ranks: List[int], draw_kind: str) -> bool:
    """Detect open-ended straight draw ('oesd') or gutshot straight draw ('gutshot').

    A straight draw looks for a 5-rank window containing at least 4 distinct ranks
    that does not already complete a 5-card straight.
    """
    if _has_five_card_straight(ranks):
        return False

    unique_ranks = set(r for r in ranks if r > 0)
    if 14 in unique_ranks:
        unique_ranks.add(1)
    if len(unique_ranks) < 4:
        return False

    # Check every 5-rank window [start, start+1, start+2, start+3, start+4]
    # Note: for Ace-high (10-J-Q-K-A), window is 10..14; for wheel (A-2-3-4-5), window is 1..5
    for start in range(1, 11):
        window = {start, start + 1, start + 2, start + 3, start + 4}
        present = sorted(r for r in unique_ranks if r in window)
        if len(present) < 4:
            continue

        # Take up to 4 cards in this window
        four = present[:4]
        span = four[-1] - four[0]
        is_consecutive_four = (len(four) == 4 and span == 3)

        if draw_kind == "oesd":
            # Open-ended requires 4 consecutive ranks where both ends (four[0]-1 and four[-1]+1)
            # are valid straight endpoints (not anchored at rank 1 wheel bottom or rank 14 Broadway top)
            if is_consecutive_four and four[0] > 1 and four[-1] < 14:
                return True
        elif draw_kind == "gutshot":
            # 4 cards inside a 5-rank span that are not 4 consecutive ranks (one internal gap)
            # or edge 4-card draws (like A-2-3-4 or J-Q-K-A which only have 1 out)
            if len(four) == 4 and span == 4 and not is_consecutive_four:
                return True

    return False


def compute_hand_strength_features(hole: List[Any], board: List[Any]) -> List[float]:
    """Compute 12 binary hand-strength and draw features from hole and board cards.

    Order:
      0: has_pair
      1: has_top_pair
      2: has_two_pair
      3: has_set
      4: has_straight
      5: has_flush
      6: has_full_house
      7: has_quads
      8: has_straight_flush
      9: has_flush_draw
      10: has_open_straight_draw
      11: has_gut_straight_draw
    """
    hole_parsed = [_card_rank_suit_ints(c) for c in (hole or [])]
    board_parsed = [_card_rank_suit_ints(c) for c in (board or [])]

    hole_valid = [(r, s) for r, s in hole_parsed if r > 0]
    board_valid = [(r, s) for r, s in board_parsed if r > 0]
    all_valid = hole_valid + board_valid

    if not all_valid:
        return [0.0] * 12

    all_ranks = [r for r, _ in all_valid]
    board_ranks = [r for r, _ in board_valid]
    hole_ranks = {r for r, _ in hole_valid}
    rank_counts = Counter(all_ranks)

    pair_ranks = [r for r, cnt in rank_counts.items() if cnt >= 2]
    trips_ranks = [r for r, cnt in rank_counts.items() if cnt >= 3]
    quads_ranks = [r for r, cnt in rank_counts.items() if cnt >= 4]

    has_pair = 1.0 if len(pair_ranks) >= 1 else 0.0
    has_two_pair = 1.0 if len(pair_ranks) >= 2 else 0.0
    has_set = 1.0 if len(trips_ranks) >= 1 else 0.0
    has_quads = 1.0 if len(quads_ranks) >= 1 else 0.0

    # Top pair: highest board rank paired with a hole card (and at least 2 of that rank total)
    top_board_rank = max(board_ranks) if board_ranks else 0
    has_top_pair = (
        1.0
        if (top_board_rank > 0 and top_board_rank in hole_ranks and rank_counts[top_board_rank] >= 2)
        else 0.0
    )

    has_straight = 1.0 if _has_five_card_straight(all_ranks) else 0.0

    # Suit grouping for flush & flush draw
    by_suit: Dict[str, List[int]] = {}
    for r, s in all_valid:
        if s:
            by_suit.setdefault(s, []).append(r)

    max_suit_len = max((len(rs) for rs in by_suit.values()), default=0)
    has_flush = 1.0 if max_suit_len >= 5 else 0.0

    has_straight_flush = 0.0
    for rs in by_suit.values():
        if len(rs) >= 5 and _has_five_card_straight(rs):
            has_straight_flush = 1.0
            break

    # Full house: at least one 3-of-a-kind rank and another rank with >= 2 cards
    has_full_house = 0.0
    for tr in trips_ranks:
        if any(r != tr and cnt >= 2 for r, cnt in rank_counts.items()):
            has_full_house = 1.0
            break

    has_flush_draw = 1.0 if (has_flush == 0.0 and max_suit_len == 4) else 0.0
    has_open_straight_draw = 1.0 if _has_straight_draw_type(all_ranks, "oesd") else 0.0
    has_gut_straight_draw = 1.0 if _has_straight_draw_type(all_ranks, "gutshot") else 0.0

    return [
        has_pair,
        has_top_pair,
        has_two_pair,
        has_set,
        has_straight,
        has_flush,
        has_full_house,
        has_quads,
        has_straight_flush,
        has_flush_draw,
        has_open_straight_draw,
        has_gut_straight_draw,
    ]


class ConfigurablePokerNet(nn.Module):
    """Feed-forward Q-network for discrete poker actions."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Optional[List[int]] = None,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]

        layers: List[nn.Module] = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        # layers.append(nn.Softmax(output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def load_poker_net(
    checkpoint_path: str, 
    map_location: str = "cpu", 
    device: str | torch.device = "cpu"
    ) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a saved ConfigurablePokerNet or HybridPokerQNet checkpoint and metadata."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    model_type = str(checkpoint.get("model_type", "hybrid")).lower().strip()
    action_dim = int(checkpoint.get("action_dim", ACTION_DIM))
    hidden_dims = checkpoint.get("hidden_dims", HIDDEN_DIMS)

    if model_type == "hybrid":
        tabular_dim = int(checkpoint.get("tabular_dim", int(checkpoint["state_dim"]) - CARD_GRID_DIM))
        model: nn.Module = HybridPokerQNet(
            tabular_dim=tabular_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
        )
    else:
        model = ConfigurablePokerNet(
            input_dim=int(checkpoint["state_dim"]),
            output_dim=action_dim,
            hidden_dims=hidden_dims,
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, checkpoint


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning `default` when denominator is zero."""
    if denominator is None or float(denominator) == 0.0:
        return float(default)
    return float(numerator) / float(denominator)


@dataclass
class OpponentStatsTracker:
    """Tracks cumulative opponent poker counters across hands and computes normalized stats."""

    counters: Dict[str, float] = field(
        default_factory=lambda: {
            "num_hands": 0.0,
            "vpip_hands": 0.0,
            "vpip_marked_this_hand": 0.0,
            "pfr_hands": 0.0,
            "pfr_marked_this_hand": 0.0,
            "3bet_hands": 0.0,
            "3bet_opportunities": 0.0,
            "3bet_opp_marked_this_hand": 0.0,
            "3bet_marked_this_hand": 0.0,
            "wtsd_hands": 0.0,
            "wtsd_marked_this_hand": 0.0,
            "wtsd_win_hands": 0.0,
            "wwsf_hands": 0.0,
            "wwsf_marked_this_hand": 0.0,
            "saw_flop_hands": 0.0,
            "saw_flop_marked_this_hand": 0.0,
            "agg_bets": 0.0,
            "agg_raises": 0.0,
            "agg_calls": 0.0,
            "cbet_hands": 0.0,
            "cbet_opportunities": 0.0,
            "cbet_opp_marked_this_hand": 0.0,
            "cbet_marked_this_hand": 0.0,
            "donk_hands": 0.0,
            "donk_opportunities": 0.0,
            "donk_opp_marked_this_hand": 0.0,
            "donk_marked_this_hand": 0.0,
            "checkraise_hands": 0.0,
            "checkraise_opportunities": 0.0,
            "checkraise_opp_marked_this_hand": 0.0,
            "checkraise_marked_this_hand": 0.0,
            # Per-hand helper flags
            "opp_checked_this_street": 0.0,
            "opp_was_pfr_raiser": 0.0,
            "opp_was_last_agg_this_street": 0.0,
            "last_street_idx": -1.0,
        }
    )

    def reset_all(self) -> None:
        """Reset all cumulative and per-hand opponent counters."""
        self.__init__()

    def start_new_hand(self) -> None:
        """Increment hand count and clear per-hand flags for a new hand."""
        s = self.counters
        s["num_hands"] += 1.0
        for key in (
            "vpip_marked_this_hand",
            "pfr_marked_this_hand",
            "3bet_opp_marked_this_hand",
            "3bet_marked_this_hand",
            "wtsd_marked_this_hand",
            "wwsf_marked_this_hand",
            "saw_flop_marked_this_hand",
            "cbet_opp_marked_this_hand",
            "cbet_marked_this_hand",
            "donk_opp_marked_this_hand",
            "donk_marked_this_hand",
            "checkraise_opp_marked_this_hand",
            "checkraise_marked_this_hand",
            "opp_checked_this_street",
            "opp_was_pfr_raiser",
            "opp_was_last_agg_this_street",
        ):
            s[key] = 0.0
        s["last_street_idx"] = -1.0

    def on_street_change(self, phase_id: int) -> None:
        """Update street-level flags when advancing to a new betting street."""
        s = self.counters
        if phase_id != int(s["last_street_idx"]):
            s["last_street_idx"] = float(phase_id)
            s["opp_checked_this_street"] = 0.0
            s["opp_was_last_agg_this_street"] = 0.0

            # Flop reached: opponent saw the flop if hand is active on flop+
            if phase_id >= 1 and s["saw_flop_marked_this_hand"] == 0.0:
                s["saw_flop_hands"] += 1.0
                s["saw_flop_marked_this_hand"] = 1.0

    def record_opponent_action(
        self,
        phase_id: int,
        action_type: str,  # "check", "call", "bet", "raise"
        facing_bet_or_raise: bool = False,
        facing_open_raise: bool = False,
        is_first_to_act_on_street: bool = False,
    ) -> None:
        """Update counters when an opponent action is observed."""
        s = self.counters
        self.on_street_change(phase_id)
        act = action_type.lower()

        if act == "check":
            s["opp_checked_this_street"] = 1.0
            if facing_bet_or_raise and s["checkraise_opp_marked_this_hand"] == 0.0:
                s["checkraise_opportunities"] += 1.0
                s["checkraise_opp_marked_this_hand"] = 1.0

        elif act == "call":
            s["agg_calls"] += 1.0
            if phase_id == 0 and s["vpip_marked_this_hand"] == 0.0:
                s["vpip_hands"] += 1.0
                s["vpip_marked_this_hand"] = 1.0

        elif act in {"bet", "raise"}:
            if act == "bet":
                s["agg_bets"] += 1.0
            else:
                s["agg_raises"] += 1.0

            if phase_id == 0:
                if s["vpip_marked_this_hand"] == 0.0:
                    s["vpip_hands"] += 1.0
                    s["vpip_marked_this_hand"] = 1.0
                if act == "raise":
                    if s["pfr_marked_this_hand"] == 0.0:
                        s["pfr_hands"] += 1.0
                        s["pfr_marked_this_hand"] = 1.0
                    s["opp_was_pfr_raiser"] = 1.0
                    if facing_open_raise:
                        if s["3bet_opp_marked_this_hand"] == 0.0:
                            s["3bet_opportunities"] += 1.0
                            s["3bet_opp_marked_this_hand"] = 1.0
                        if s["3bet_marked_this_hand"] == 0.0:
                            s["3bet_hands"] += 1.0
                            s["3bet_marked_this_hand"] = 1.0

            elif phase_id == 1:  # Flop
                if s["opp_was_pfr_raiser"] > 0.0:
                    if s["cbet_opp_marked_this_hand"] == 0.0:
                        s["cbet_opportunities"] += 1.0
                        s["cbet_opp_marked_this_hand"] = 1.0
                    if s["cbet_marked_this_hand"] == 0.0:
                        s["cbet_hands"] += 1.0
                        s["cbet_marked_this_hand"] = 1.0

                if is_first_to_act_on_street and s["opp_was_pfr_raiser"] == 0.0:
                    if s["donk_opp_marked_this_hand"] == 0.0:
                        s["donk_opportunities"] += 1.0
                        s["donk_opp_marked_this_hand"] = 1.0
                    if s["donk_marked_this_hand"] == 0.0:
                        s["donk_hands"] += 1.0
                        s["donk_marked_this_hand"] = 1.0

            if act == "raise" and s["opp_checked_this_street"] > 0.0:
                if s["checkraise_opp_marked_this_hand"] == 0.0:
                    s["checkraise_opportunities"] += 1.0
                    s["checkraise_opp_marked_this_hand"] = 1.0
                if s["checkraise_marked_this_hand"] == 0.0:
                    s["checkraise_hands"] += 1.0
                    s["checkraise_marked_this_hand"] = 1.0

            s["opp_was_last_agg_this_street"] = 1.0

    def record_hand_outcome(
        self,
        reached_showdown: bool = False,
        opp_won_hand: bool = False,
    ) -> None:
        """Update end-of-hand showdown and win-when-saw-flop stats."""
        s = self.counters
        if reached_showdown and s["wtsd_marked_this_hand"] == 0.0:
            s["wtsd_hands"] += 1.0
            s["wtsd_marked_this_hand"] = 1.0
            if opp_won_hand:
                s["wtsd_win_hands"] += 1.0

        if opp_won_hand and s["saw_flop_marked_this_hand"] > 0.0 and s["wwsf_marked_this_hand"] == 0.0:
            s["wwsf_hands"] += 1.0
            s["wwsf_marked_this_hand"] = 1.0

    def compute_stats_dict(self) -> Dict[str, float]:
        """Return the opponent statistics dictionary matching the requested keys."""
        s = self.counters
        return {
            "VPIP": safe_div(s["vpip_hands"], s["num_hands"]),
            "PFR": safe_div(s["pfr_hands"], s["num_hands"]),
            "3BET": safe_div(s["3bet_hands"], s["3bet_opportunities"]),
            "WTSD": safe_div(s["wtsd_hands"], s["num_hands"]),
            "W$SD": safe_div(s["wtsd_win_hands"], s.get("wtsd_hands", 0.0)),
            "WWSF": safe_div(s["wwsf_hands"], s["saw_flop_hands"]),
            "AF": safe_div(s["agg_bets"] + s["agg_raises"], s["agg_calls"]),
            "CBET%": safe_div(s["cbet_hands"], s["cbet_opportunities"]),
            "DONK%": safe_div(s["donk_hands"], s["donk_opportunities"]),
            "CHECKRAISE%": safe_div(s["checkraise_hands"], s["checkraise_opportunities"]),
        }

    def to_feature_vector(self) -> np.ndarray:
        """Encode the 10 opponent stats (plus sample-size confidence) as float32 features."""
        stats = self.compute_stats_dict()
        af_scaled = min(stats["AF"] / 5.0, 1.0)
        sample_conf = min(self.counters["num_hands"] / 500.0, 1.0)

        return np.array(
            [
                stats["VPIP"],
                stats["PFR"],
                stats["3BET"],
                stats["WTSD"],
                stats["W$SD"],
                stats["WWSF"],
                af_scaled,
                stats["CBET%"],
                stats["DONK%"],
                stats["CHECKRAISE%"],
                sample_conf,
            ],
            dtype=np.float32,
        )


@dataclass(slots=True)
class ActionRecord:
    """Compact numeric record of a single action within the current hand."""
    actor: int          # 0 = self, 1 = opponent
    phase_id: int       # 0 = preflop, 1 = flop, 2 = turn, 3 = river
    action_code: int    # 0 = blind, 1 = check, 2 = call, 3 = bet/raise
    amount_norm: float  # Action amount normalized by effective table chips


def encode_action_history(
    history: List[ActionRecord],
    recent_k: int = 8,
) -> np.ndarray:
    """Convert variable-length hand history into a fixed-size float32 NN feature vector.

    Produces (8 summary features + 4 * recent_k sequence features) floats.
    """
    summary = np.zeros(8, dtype=np.float32)
    if history:
        self_checks = sum(1 for e in history if e.actor == 0 and e.action_code == ACT_CHECK)
        self_calls = sum(1 for e in history if e.actor == 0 and e.action_code == ACT_CALL)
        self_raises = sum(1 for e in history if e.actor == 0 and e.action_code == ACT_BET_RAISE)
        self_vol = sum(e.amount_norm for e in history if e.actor == 0)

        opp_checks = sum(1 for e in history if e.actor == 1 and e.action_code == ACT_CHECK)
        opp_calls = sum(1 for e in history if e.actor == 1 and e.action_code == ACT_CALL)
        opp_raises = sum(1 for e in history if e.actor == 1 and e.action_code == ACT_BET_RAISE)
        opp_vol = sum(e.amount_norm for e in history if e.actor == 1)

        summary[:] = [
            min(self_checks / 4.0, 1.0),
            min(self_calls / 4.0, 1.0),
            min(self_raises / 4.0, 1.0),
            min(self_vol, 1.0),
            min(opp_checks / 4.0, 1.0),
            min(opp_calls / 4.0, 1.0),
            min(opp_raises / 4.0, 1.0),
            min(opp_vol, 1.0),
        ]

    seq = np.zeros((recent_k, 4), dtype=np.float32)
    tail = history[-recent_k:]
    offset = recent_k - len(tail)
    for idx, rec in enumerate(tail):
        seq[offset + idx] = [
            float(rec.actor),
            rec.phase_id / 3.0,
            rec.action_code / 3.0,
            min(rec.amount_norm, 1.0),
        ]

    return np.concatenate([summary, seq.reshape(-1)], axis=0)


def _make_raise_action(target_amount: int, min_raise: int, max_raise: int) -> Action:
    """Construct a raise/bet Action clamped to [min_raise, max_raise]."""
    clamped = max(min_raise, min(max_raise, int(round(target_amount))))
    if hasattr(Action, "raise_to"):
        return Action.raise_to(clamped)
    if hasattr(Action, "raise_"):
        return Action.raise_(clamped)
    return Action(kind="raise", amount=clamped)  # type: ignore[call-arg]


def action_index_to_chipzen(action_idx: int, state: GameState, action_dim: int = 3) -> Action:
    """Map a discrete policy action index onto a legal Chipzen Action for `state`."""
    valid = [str(a).lower() for a in (getattr(state, "valid_actions", None) or [])]
    to_call = int(
        getattr(state, "to_call", None)
        if getattr(state, "to_call", None) is not None
        else (getattr(state, "call_amount", 0) or 0)
    )
    min_raise = int(getattr(state, "min_raise", 0) or 0)
    max_raise = int(getattr(state, "max_raise", 0) or 0)
    pot = int(getattr(state, "pot", 0) or 0)

    can_raise = ("raise" in valid or "bet" in valid) and max_raise > to_call and min_raise > 0

    def passive_action() -> Action:
        if to_call == 0 and "check" in valid:
            return Action.check()
        if "call" in valid:
            return Action.call()
        if "check" in valid:
            return Action.check()
        return Action.fold()

    # fold
    if action_idx in [0]:
        if to_call > 0 and "fold" in valid:
            return Action.fold()
        return passive_action()

    # check
    if action_idx in [1]:
        return passive_action()

    if action_idx in [2]:
        return passive_action()

    # raise
    if can_raise:
        if action_idx == 3:
            target = 0.1*pot
        if action_idx == 4:
            target = 0.333*pot
        if action_idx == 5:
            target = 0.5*pot
        if action_idx == 6:
            target = 0.667*pot
        if action_idx == 7:
            target = pot
        if action_idx == 8:
            target = 1.333*pot
        if action_idx == 9:
            target = 1.5*pot
        if action_idx == 10:
            target = 2.0*pot
        if action_idx == 11:
            target = 3.0*pot
        if action_idx == 12:
            target = 5.0*pot
        return _make_raise_action(target, min_raise, max_raise)

    return passive_action()

def _card_rank_suit_vals(card: Any) -> tuple[float, float]:
    """Extract normalized (rank, suit) floats from a Card object or string like 'Ah' / 'Td'."""
    if card is None:
        return 0.0, 0.0

    rank_attr = getattr(card, "rank", None)
    suit_attr = getattr(card, "suit", None)
    if rank_attr is not None and suit_attr is not None:
        r_key = str(rank_attr).upper()
        s_key = str(suit_attr).lower()
        return _RANK_TO_NUM.get(r_key, 0.0), _SUIT_TO_NUM.get(s_key, 0.0)

    text = str(card).strip()
    if len(text) >= 2:
        r_part = text[:-1].upper()
        s_part = text[-1].lower()
        r_val = _RANK_TO_NUM.get(r_part, _RANK_TO_NUM.get(text[0].upper(), 0.0))
        s_val = _SUIT_TO_NUM.get(s_part, 0.0)
        return r_val, s_val

    return 0.0, 0.0


def game_state_to_features(
    state: Optional[GameState],
    state_dim: int,
    hand_history: Optional[List[Any]] = None,
    recent_k: int = 8,
    opp_stats: Optional[OpponentStatsTracker] = None,
    include_card_grid: bool = True
) -> np.ndarray:
    """Convert a Chipzen GameState (and optional tracked hand history) into a float32 vector."""
    if state is None:
        return np.zeros(state_dim, dtype=np.float32)

    pot = float(getattr(state, "pot", 0) or 0)
    to_call = float(
        getattr(state, "to_call", None)
        if getattr(state, "to_call", None) is not None
        else (getattr(state, "call_amount", 0) or 0)
    )
    # min_raise = float(getattr(state, "min_raise", 0) or 0)
    # max_raise = float(getattr(state, "max_raise", 0) or 0)
    stack = float(
        getattr(state, "your_stack", None)
        if getattr(state, "your_stack", None) is not None
        else (getattr(state, "stack", 0) or 0)
    )
    phase = str(getattr(state, "phase", "preflop")).lower()
    phase_val = _PHASE_TO_NUM.get(phase, 0.5)

    hole = list(getattr(state, "hole_cards", None) or [])
    board = list(getattr(state, "board", None) or getattr(state, "community_cards", None) or [])
    denom = max(stack + pot, 1.0)

    h1_r, h1_s = _card_rank_suit_vals(hole[0]) if len(hole) >= 1 else (0.0, 0.0)
    h2_r, h2_s = _card_rank_suit_vals(hole[1]) if len(hole) >= 2 else (0.0, 0.0)

    board_ranks: List[float] = []
    board_suits: List[float] = []
    for idx in range(5):
        if idx < len(board):
            b_r, b_s = _card_rank_suit_vals(board[idx])
        else:
            b_r, b_s = 0.0, 0.0
        board_ranks.append(b_r)
        board_suits.append(b_s)

    hand_strength_features = compute_hand_strength_features(hole, board)

    raw_features: List[float] = [
        to_call / denom,
        pot / denom,
        phase_val,
        # min_raise / denom,
        # max_raise / denom,
        stack / denom,
        h1_r,
        h2_r,
        h1_s,
        h2_s,
        *board_ranks,
        *board_suits,
        *hand_strength_features,
    ]

    if hand_history is not None:
        hist_features = encode_action_history(hand_history, recent_k=recent_k)
        raw_features.extend(float(x) for x in hist_features)

    if opp_stats is not None:
        raw_features.extend(float(x) for x in opp_stats.to_feature_vector())

    # if include_card_grid:
    #     card_flat = encode_card_grid(hole, board).reshape(-1).tolist()
    #     full_features = card_flat + raw_features
    # else:
    #     full_features = raw_features

    tab_vec = np.zeros(state_dim, dtype=np.float32)
    n_tab = min(state_dim, len(raw_features))
    if n_tab > 0:
        tab_vec[:n_tab] = np.asarray(raw_features[:n_tab], dtype=np.float32)

    if not include_card_grid:
        return tab_vec

    card_flat = encode_card_grid(hole, board).astype(np.float32, copy=False).reshape(-1)
    return np.concatenate([card_flat, tab_vec], axis=0)


class ChipzenDQNBot(Bot):
    """Chipzen Bot that tracks per-hand action history internally for NN feature encoding."""

    def __init__(
        self,
        model: nn.Module,
        state_dim: int,
        action_dim: int,
        use_epsilon: bool = False,
        epsilon: float = 0.0,
        recent_k: int = 8,
        device = "cpu",
        include_card_grid: bool = False,
    ):
        self.model = model
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.use_epsilon = use_epsilon
        self.epsilon = epsilon
        self.recent_k = recent_k
        self.include_card_grid = include_card_grid

        self.last_state_vec: Optional[np.ndarray] = None
        self.last_action_idx: Optional[int] = None

        # Per-hand tracking state
        self.hand_history: List[ActionRecord] = []
        self._tracked_hand_key: Optional[Tuple[int, str]] = None
        self._last_phase_id: int = -1
        self._post_action_pot: Optional[int] = None
        self._post_action_opp_stack: Optional[int] = None
        self._table_total_chips: float = 1.0

        self.opp_stats = OpponentStatsTracker()

        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model.to(self.device)

    def reset_hand_history(self) -> None:
        """Explicitly clear tracked history at the start of a new hand."""
        self.hand_history.clear()
        self.opp_stats.start_new_hand()
        self._tracked_hand_key = None
        self._last_phase_id = -1
        self._post_action_pot = None
        self._post_action_opp_stack = None

    def _is_new_hand(self, state: GameState, phase_id: int) -> bool:
        hand_num = int(getattr(state, "hand_number", 0) or 0)
        round_id = str(getattr(state, "round_id", "") or "")
        key = (hand_num, round_id)

        if self._tracked_hand_key is None:
            return True
        if hand_num > 0 and hand_num != self._tracked_hand_key[0]:
            return True
        if round_id and round_id != self._tracked_hand_key[1]:
            return True
        # Fallback if hand_number/round_id stay 0 in local testing: street wrapped back to preflop
        if phase_id < self._last_phase_id:
            return True
        return False

    def _update_history_before_decision(self, state: GameState) -> None:
        phase = str(getattr(state, "phase", "preflop")).lower()
        phase_id = _PHASE_TO_ID.get(phase, 0)
        pot = int(getattr(state, "pot", 0) or 0)
        to_call = int(getattr(state, "to_call", 0) or 0)
        your_stack = int(
            getattr(state, "your_stack", None)
            if getattr(state, "your_stack", None) is not None
            else (getattr(state, "stack", 0) or 0)
        )
        opp_stacks = getattr(state, "opponent_stacks", None) or []
        opp_stack = int(opp_stacks[0]) if opp_stacks else your_stack

        if self._is_new_hand(state, phase_id):
            self.reset_hand_history()
            hand_num = int(getattr(state, "hand_number", 0) or 0)
            round_id = str(getattr(state, "round_id", "") or "")
            self._tracked_hand_key = (hand_num, round_id)
            self._table_total_chips = max(float(your_stack + opp_stack + pot), 1.0)

            # Infer preflop opening opponent action before our first decision
            if to_call > 0:
                self.hand_history.append(
                    ActionRecord(
                        actor=1,
                        phase_id=phase_id,
                        action_code=ACT_BET_RAISE,
                        amount_norm=to_call / self._table_total_chips,
                    )
                )
                self.opp_stats.record_opponent_action(phase_id, "raise")
        else:
            # Infer what the opponent did since our previous turn
            opp_contrib = 0
            if self._post_action_opp_stack is not None:
                opp_contrib = max(0, self._post_action_opp_stack - opp_stack)
            elif self._post_action_pot is not None:
                opp_contrib = max(0, pot - self._post_action_pot)

            if opp_contrib == 0 and to_call == 0:
                self.hand_history.append(
                    ActionRecord(
                        actor=1,
                        phase_id=max(0, self._last_phase_id),
                        action_code=ACT_CHECK,
                        amount_norm=0.0,
                    )
                )
                self.opp_stats.record_opponent_action(phase_id, "check")
            elif opp_contrib > 0:
                action_code = ACT_BET_RAISE if to_call > 0 else ACT_CALL
                self.hand_history.append(
                    ActionRecord(
                        actor=1,
                        phase_id=phase_id,
                        action_code=action_code,
                        amount_norm=opp_contrib / self._table_total_chips,
                    )
                )
                self.opp_stats.record_opponent_action(phase_id, "raise")

        self._last_phase_id = phase_id

    def _record_own_action(self, state: GameState, action: Action) -> None:
        phase = str(getattr(state, "phase", "preflop")).lower()
        phase_id = _PHASE_TO_ID.get(phase, 0)
        pot = int(getattr(state, "pot", 0) or 0)
        to_call = int(getattr(state, "to_call", 0) or 0)
        your_stack = int(
            getattr(state, "your_stack", None)
            if getattr(state, "your_stack", None) is not None
            else (getattr(state, "stack", 0) or 0)
        )
        opp_stacks = getattr(state, "opponent_stacks", None) or []
        opp_stack = int(opp_stacks[0]) if opp_stacks else your_stack

        kind_raw = (
            getattr(action, "kind", None)
            or getattr(action, "action", None)
            or getattr(action, "type", None)
            or str(action)
        )
        kind = str(kind_raw).lower().removeprefix("actionkind.").removeprefix("action.")
        amount = getattr(action, "amount", None)
        if amount is None:
            amount = getattr(action, "value", None)

        if kind == "check" or (kind == "call" and to_call == 0):
            code = ACT_CHECK
            chips_added = 0
        elif kind == "call":
            code = ACT_CALL
            chips_added = min(to_call, your_stack)
        elif kind in {"raise", "bet", "all_in", "allin"}:
            code = ACT_BET_RAISE
            target = int(amount) if amount is not None else int(getattr(state, "min_raise", 0) or 0)
            chips_added = min(max(target, to_call), your_stack)
        else:
            # Fold ends the hand immediately for us
            code = ACT_CHECK
            chips_added = 0

        self.hand_history.append(
            ActionRecord(
                actor=0,
                phase_id=phase_id,
                action_code=code,
                amount_norm=chips_added / self._table_total_chips,
            )
        )
        self._post_action_pot = pot + chips_added
        self._post_action_opp_stack = opp_stack

    def _sample_balanced_valid_action(
        self,
        valid_mask: np.ndarray,
        valid_indices: np.ndarray,
        action_dim: int = 12,
    ) -> int:
        """Sample evenly across available action categories (fold, check/call, raise)."""
        if valid_indices.size == 0:
            return 1 if action_dim > 1 else 0

        buckets: List[np.ndarray] = []
        if action_dim > 0 and valid_mask[0]:
            buckets.append(np.array([0], dtype=np.int64))
        if action_dim > 1 and valid_mask[1]:
            buckets.append(np.array([1], dtype=np.int64))
        if action_dim > 2 and valid_mask[2]:
            buckets.append(np.array([2], dtype=np.int64))
        if action_dim > 3:
            raise_indices = valid_indices[valid_indices >= 3]
            if raise_indices.size > 0:
                buckets.append(raise_indices)

        if not buckets:
            return int(random.choice(valid_indices.tolist()))

        chosen_bucket = buckets[random.randrange(len(buckets))]
        return int(chosen_bucket[random.randrange(chosen_bucket.size)])

    def decide_with_index(self, state: GameState) -> Tuple[Action, int]:

        self._update_history_before_decision(state)
        state_vec = game_state_to_features(
            state,
            self.state_dim,
            hand_history=self.hand_history,
            recent_k=self.recent_k,
            opp_stats=self.opp_stats,
            include_card_grid=self.include_card_grid,
        )
        valid_mask = compute_valid_action_mask(state, self.action_dim)
        valid_indices = np.flatnonzero(valid_mask)

        if self.use_epsilon and random.random() < self.epsilon:
            action_idx = self._sample_balanced_valid_action(valid_mask, valid_indices, self.action_dim)
        else:
            was_training = self.model.training
            self.model.eval()
            with torch.no_grad():
                state_tensor = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
                q_values = self.model(state_tensor)
            if was_training:
                self.model.train()

            mask_t = torch.from_numpy(valid_mask).to(device=q_values.device, dtype=torch.bool)
            masked_q = q_values.masked_fill(~mask_t, torch.finfo(q_values.dtype).min)
            action_idx = int(torch.argmax(masked_q, dim=-1).item())

        action = action_index_to_chipzen(action_idx, state, action_dim=self.action_dim)
        executed_idx = chipzen_action_to_index(action, state)  # canonicalizes if engine clamped/remapped

        self._record_own_action(state, action)
        self.last_state_vec = state_vec
        self.last_action_idx = executed_idx
        return action, executed_idx

    def decide(self, state: GameState) -> Action:
        action, _ = self.decide_with_index(state)
        return action
