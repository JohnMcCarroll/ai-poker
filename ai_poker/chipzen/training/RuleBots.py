from __future__ import annotations

import random
from collections import Counter
from typing import Any, List, Optional, Tuple

from chipzen import Action, ChipzenBot, GameState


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

_RAISE_POT_MULTIPLIERS = (0.25, 0.5, 0.75, 1.0, 1.5, 3.0)  # maps to indices 3..8
ALL_IN_ACTION_IDX = 9


def chipzen_action_to_index(action: Action, state: GameState) -> int:
    """Map a Chipzen Action back onto the discrete policy index [0..9]."""
    to_call = int(
        getattr(state, "to_call", None)
        if getattr(state, "to_call", None) is not None
        else (getattr(state, "call_amount", 0) or 0)
    )
    pot = max(float(getattr(state, "pot", 0) or 0), 1.0)
    stack = float(
        getattr(state, "your_stack", None)
        if getattr(state, "your_stack", None) is not None
        else (getattr(state, "stack", 0) or pot * 5.0)
    )
    max_raise = float(getattr(state, "max_raise", 0) or stack)

    kind_raw = (
        getattr(action, "kind", None)
        or getattr(action, "action", None)
        or getattr(action, "type", None)
        or str(action)
    )
    kind = str(kind_raw).lower().removeprefix("actionkind.").removeprefix("action.")

    if kind == "fold":
        return 0

    if kind == "check" or (kind == "call" and to_call == 0):
        return 1

    if kind == "call":
        return 2

    if kind in {"all_in", "allin", "jam", "shove"}:
        return ALL_IN_ACTION_IDX

    # Bet / raise bucket [3..9]
    amount = getattr(action, "amount", None)
    if amount is None:
        amount = getattr(action, "value", None)

    if amount is None:
        # If a bot emits a bare raise/bet with no amount, default to min-raise bucket
        target = float(getattr(state, "min_raise", 0) or pot * _RAISE_POT_MULTIPLIERS[0])
    else:
        target = float(amount)

    # Detect all-in / cap shoves using stack or max_raise tolerance (handles float/rounding)
    jam_cap = min(stack, max_raise) if max_raise > 0 else stack
    if jam_cap > 0 and target >= jam_cap * 0.98:
        return ALL_IN_ACTION_IDX

    ratio = target / pot
    # Optional guard: if a bot overbets way past 3x pot (e.g. 5x+) when short-stacked/capped
    if ratio > 4.0 and jam_cap <= pot * 4.0:
        return ALL_IN_ACTION_IDX

    best_offset = min(
        range(len(_RAISE_POT_MULTIPLIERS)),
        key=lambda i: abs(_RAISE_POT_MULTIPLIERS[i] - ratio),
    )
    return 3 + best_offset


def _valid_action_names(state: GameState) -> set[str]:
    raw = getattr(state, "valid_actions", None) or []
    return {str(a).lower().removeprefix("actionkind.").removeprefix("action.") for a in raw}


def _to_call(state: GameState) -> int:
    val = getattr(state, "to_call", None)
    if val is None:
        val = getattr(state, "call_amount", 0)
    return int(val or 0)


def _raise_bounds(state: GameState) -> Tuple[bool, int, int]:
    """Return (can_raise, min_raise, max_raise) for the current state."""
    valid = _valid_action_names(state)
    to_call = _to_call(state)
    min_raise = int(getattr(state, "min_raise", 0) or 0)
    max_raise = int(getattr(state, "max_raise", 0) or 0)
    can_raise = ("raise" in valid or "bet" in valid) and max_raise > 0 and max_raise >= max(min_raise, to_call)
    return can_raise, min_raise, max_raise


def _make_raise_action(target_amount: float, min_raise: int, max_raise: int) -> Action:
    """Build a legal raise/bet Action clamped to [min_raise, max_raise]."""
    low = max(1, min_raise) if max_raise >= 1 else max_raise
    high = max(low, max_raise)
    clamped = max(low, min(high, int(round(target_amount))))
    if hasattr(Action, "raise_to"):
        return Action.raise_to(clamped)
    if hasattr(Action, "raise_"):
        return Action.raise_(clamped)
    return Action(kind="raise", amount=clamped)  # type: ignore[call-arg]


def _passive_action(state: GameState) -> Action:
    """Prefer check when free, otherwise call, falling back to fold."""
    valid = _valid_action_names(state)
    to_call = _to_call(state)
    if to_call == 0 and ("check" in valid or not valid):
        return Action.check()
    if "call" in valid:
        return Action.call()
    if "check" in valid:
        return Action.check()
    return Action.fold()


def _parse_card(card: Any) -> Tuple[int, str]:
    """Extract (rank_2_to_14, suit_lower) from a Card object or string like 'Ah' / 'Td'."""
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


def _has_straight(ranks: List[int]) -> bool:
    unique = {r for r in ranks if r > 0}
    if 14 in unique:
        unique.add(1)
    if len(unique) < 5:
        return False
    ordered = sorted(unique)
    run = 1
    for i in range(1, len(ordered)):
        if ordered[i] == ordered[i - 1] + 1:
            run += 1
            if run >= 5:
                return True
        else:
            run = 1
    return False


def _has_open_ended_straight_draw(ranks: List[int]) -> bool:
    if _has_straight(ranks):
        return False
    unique = {r for r in ranks if r > 0}
    if 14 in unique:
        unique.add(1)
    if len(unique) < 4:
        return False

    for start in range(1, 11):
        window = {start, start + 1, start + 2, start + 3, start + 4}
        present = sorted(r for r in unique if r in window)
        if len(present) >= 4:
            four = present[:4]
            if four[-1] - four[0] == 3 and four[0] > 1 and four[-1] < 14:
                return True
    return False


class RandomBot(ChipzenBot):
    """Randomly picks fold, call/check, or raise; biased toward smaller raise sizes."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def decide(self, state: GameState) -> Action:
        valid = _valid_action_names(state)
        to_call = _to_call(state)
        can_raise, min_raise, max_raise = _raise_bounds(state)

        choices: List[str] = []
        if to_call > 0 and ("fold" in valid or not valid):
            choices.append("fold")
        if ("call" in valid) or ("check" in valid) or not valid:
            choices.append("passive")
        if can_raise:
            choices.append("raise")

        if not choices:
            return _passive_action(state)

        pick = self.rng.choice(choices)
        if pick == "fold":
            return Action.fold()
        if pick == "passive":
            return _passive_action(state)

        # Bias strongly toward smaller raise sizes using beta(1.5, 5.0) across [min_raise, max_raise]
        small_bias = self.rng.betavariate(1.5, 5.0)
        target = min_raise + small_bias * max(0, max_raise - min_raise)
        return _make_raise_action(target, min_raise, max_raise)


class CallingBot(ChipzenBot):
    """Never folds and never raises; always checks or calls when possible."""

    def decide(self, state: GameState) -> Action:
        valid = _valid_action_names(state)
        to_call = _to_call(state)
        if to_call == 0 and ("check" in valid or not valid):
            return Action.check()
        if "call" in valid or not valid:
            return Action.call()
        if "check" in valid:
            return Action.check()
        return Action.call()


class ManiacBot(ChipzenBot):
    """Selects a uniformly random raise size whenever raising is legal."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def decide(self, state: GameState) -> Action:
        can_raise, min_raise, max_raise = _raise_bounds(state)
        if can_raise:
            target = self.rng.uniform(min_raise, max_raise)
            return _make_raise_action(target, min_raise, max_raise)
        return _passive_action(state)


class ABCBot(ChipzenBot):
    """Rule-based ABC poker bot for heads-up / blind-vs-button situations."""

    _RERAISES_BROADWAY_PAIRS = {
        frozenset({14, 13}),  # AK
        frozenset({14, 12}),  # AQ
        frozenset({14, 11}),  # AJ
        frozenset({14, 10}),  # AT
        frozenset({13, 12}),  # KQ
        frozenset({13, 11}),  # KJ
        frozenset({12, 11}),  # QJ
    }

    def _is_button(self, state: GameState) -> bool:
        your_seat = getattr(state, "your_seat", None)
        dealer_seat = getattr(state, "dealer_seat", None)
        if your_seat is not None and dealer_seat is not None:
            return int(your_seat) == int(dealer_seat)
        return bool(getattr(state, "is_button", False) or getattr(state, "on_button", False))

    def _is_big_blind(self, state: GameState) -> bool:
        if getattr(state, "is_big_blind", False):
            return True
        your_seat = getattr(state, "your_seat", None)
        bb_seat = getattr(state, "big_blind_seat", None)
        if your_seat is not None and bb_seat is not None:
            return int(your_seat) == int(bb_seat)
        dealer_seat = getattr(state, "dealer_seat", None)
        if your_seat is not None and dealer_seat is not None:
            return int(your_seat) != int(dealer_seat)
        return False

    def _qualifies_for_preflop_reraise(self, hole: List[Any]) -> bool:
        parsed = [_parse_card(c) for c in hole]
        ranks = [r for r, _ in parsed if r > 0]
        if len(ranks) < 2:
            return False
        r1, r2 = ranks[0], ranks[1]
        if r1 == r2:
            return True  # Any pocket pair
        return frozenset({r1, r2}) in self._RERAISES_BROADWAY_PAIRS

    def _decide_preflop(self, state: GameState) -> Action:
        to_call = _to_call(state)
        pot = int(getattr(state, "pot", 0) or 0)
        bb = int(getattr(state, "big_blind", 0) or 0)
        can_raise, min_raise, max_raise = _raise_bounds(state)
        hole = list(getattr(state, "hole_cards", None) or [])

        # Facing a raise (reraise spot)
        facing_raise = to_call > (bb if bb > 0 else 0)
        if facing_raise and can_raise and self._qualifies_for_preflop_reraise(hole):
            target = max(min_raise, to_call * 3)
            return _make_raise_action(target, min_raise, max_raise)

        # Min-raise every hand on the button when opening / not facing a reraise
        if self._is_button(state) and not facing_raise and can_raise:
            return _make_raise_action(min_raise, min_raise, max_raise)

        # In the big blind preflop: call a small raise
        if self._is_big_blind(state) and to_call > 0:
            small_raise_threshold = max(bb * 3, int(pot * 1.5), min_raise) if bb > 0 else max(min_raise, 1)
            if to_call <= small_raise_threshold:
                return _passive_action(state)
            return Action.fold()

        return _passive_action(state)

    def _decide_postflop(self, state: GameState) -> Action:
        to_call = _to_call(state)
        pot = int(getattr(state, "pot", 0) or 0)
        can_raise, min_raise, max_raise = _raise_bounds(state)

        hole = list(getattr(state, "hole_cards", None) or [])
        board = list(getattr(state, "board", None) or getattr(state, "community_cards", None) or [])

        hole_parsed = [_parse_card(c) for c in hole]
        board_parsed = [_parse_card(c) for c in board]
        hole_ranks = [r for r, _ in hole_parsed if r > 0]
        board_ranks = [r for r, _ in board_parsed if r > 0]
        all_cards = [(r, s) for r, s in (hole_parsed + board_parsed) if r > 0]
        all_ranks = [r for r, _ in all_cards]

        rank_counts = Counter(all_ranks)
        pair_ranks = [r for r, cnt in rank_counts.items() if cnt >= 2]
        trips_ranks = [r for r, cnt in rank_counts.items() if cnt >= 3]
        quads_ranks = [r for r, cnt in rank_counts.items() if cnt >= 4]

        suit_counts = Counter(s for _, s in all_cards if s)
        max_suit = max(suit_counts.values(), default=0)

        has_two_pair = len(pair_ranks) >= 2
        has_set = len(trips_ranks) >= 1
        has_quads = len(quads_ranks) >= 1
        has_straight = _has_straight(all_ranks)
        has_flush = max_suit >= 5
        has_full_house = any(
            any(r != tr and cnt >= 2 for r, cnt in rank_counts.items())
            for tr in trips_ranks
        )
        has_straight_flush = False
        for suit_val in suit_counts:
            suited_ranks = [r for r, s in all_cards if s == suit_val]
            if len(suited_ranks) >= 5 and _has_straight(suited_ranks):
                has_straight_flush = True
                break

        two_pair_or_stronger = (
            has_two_pair
            or has_set
            or has_straight
            or has_flush
            or has_full_house
            or has_quads
            or has_straight_flush
        )

        # Pair check: either a hole card pairs the board, or a pocket pair is present
        has_any_pair = bool(pair_ranks) and (
            any(r in board_ranks for r in hole_ranks)
            or (len(hole_ranks) >= 2 and hole_ranks[0] == hole_ranks[1])
        )
        has_four_card_flush_draw = (not has_flush) and (max_suit == 4)
        has_oesd = _has_open_ended_straight_draw(all_ranks)

        # Two pair or stronger -> bet pot
        if two_pair_or_stronger and can_raise:
            bet_target = pot if pot > 0 else min_raise
            return _make_raise_action(bet_target, min_raise, max_raise)

        # Any pair, 4-card flush draw, or open-ended straight draw -> check/call
        if has_any_pair or has_four_card_flush_draw or has_oesd:
            return _passive_action(state)

        # High card (non-pair, no made hand or draw) -> check/fold
        if to_call == 0:
            return Action.check()
        return Action.fold()

    def decide(self, state: GameState) -> Action:
        phase = str(getattr(state, "phase", "preflop") or "preflop").lower()
        if phase == "preflop":
            return self._decide_preflop(state)
        return self._decide_postflop(state)
