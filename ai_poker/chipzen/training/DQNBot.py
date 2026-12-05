from __future__ import annotations

import random
import numpy as np
import torch
import torch.nn as nn
from chipzen import Action, Bot, GameState
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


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
INPUT_DIM = 71
ACTION_DIM = 30
HIDDEN_DIMS = [128, 128]*5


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
        layers.append(nn.Softmax(output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def load_poker_net(checkpoint_path: str, map_location: str = "cpu") -> Tuple[ConfigurablePokerNet, Dict[str, Any]]:
    """Load a saved ConfigurablePokerNet checkpoint and metadata."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    model = ConfigurablePokerNet(
        input_dim=checkpoint["state_dim"],
        output_dim=checkpoint["action_dim"],
        hidden_dims=checkpoint.get("hidden_dims", HIDDEN_DIMS),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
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
        sample_conf = min(self.counters["num_hands"] / 50.0, 1.0)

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

    # check / fold
    if action_idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
        if to_call > 0 and "fold" in valid:
            return Action.fold()
        return passive_action()

    # check / call
    if action_idx in [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]:
        return passive_action()

    # raise
    if can_raise:
        if action_idx == 20:
            target = 0.1*pot
        if action_idx == 21:
            target = 0.333*pot
        if action_idx == 22:
            target = 0.5*pot
        if action_idx == 23:
            target = 0.667*pot
        if action_idx == 24:
            target = pot
        if action_idx == 25:
            target = 1.333*pot
        if action_idx == 26:
            target = 1.5*pot
        if action_idx == 27:
            target = 2.0*pot
        if action_idx == 28:
            target = 3.0*pot
        if action_idx == 29:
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
    min_raise = float(getattr(state, "min_raise", 0) or 0)
    max_raise = float(getattr(state, "max_raise", 0) or 0)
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

    raw_features: List[float] = [
        to_call / denom,
        pot / denom,
        phase_val,
        min_raise / denom,
        max_raise / denom,
        stack / denom,
        h1_r,
        h2_r,
        h1_s,
        h2_s,
        *board_ranks,
        *board_suits,
    ]

    if hand_history is not None:
        hist_features = encode_action_history(hand_history, recent_k=recent_k)
        raw_features.extend(float(x) for x in hist_features)

    if opp_stats is not None:
        raw_features.extend(float(x) for x in opp_stats.to_feature_vector())

    vec = np.zeros(state_dim, dtype=np.float32)
    n = min(state_dim, len(raw_features))
    vec[:n] = np.asarray(raw_features[:n], dtype=np.float32)
    return vec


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
    ):
        self.model = model
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.use_epsilon = use_epsilon
        self.epsilon = epsilon
        self.recent_k = recent_k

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

    def decide_with_index(self, state: GameState) -> Tuple[Action, int]:
        self._update_history_before_decision(state)
        state_vec = game_state_to_features(
            state,
            self.state_dim,
            hand_history=self.hand_history,
            recent_k=self.recent_k,
            opp_stats=self.opp_stats
        )

        if self.use_epsilon and random.random() < self.epsilon:
            action_idx = random.randint(0, self.action_dim - 1)
        else:
            was_training = self.model.training
            self.model.eval()
            with torch.no_grad():
                state_tensor = torch.from_numpy(state_vec).unsqueeze(0)
                q_values = self.model(state_tensor)
                action_idx = int(torch.argmax(q_values, dim=1).item())
            if was_training:
                self.model.train()

        action = action_index_to_chipzen(action_idx, state, self.action_dim)
        self._record_own_action(state, action)
        self.last_state_vec = state_vec
        self.last_action_idx = action_idx
        return action, action_idx

    def decide(self, state: GameState) -> Action:
        action, _ = self.decide_with_index(state)
        return action
