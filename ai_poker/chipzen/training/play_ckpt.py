import argparse
import os
import sys
from typing import Any, Dict, List, Optional
import torch
from chipzen import Action, Bot, GameState

# Adjust these imports to match your project layout
from ChipzenEnv import ChipzenPokerEnv, _format_card, make_heads_up_holdem_env
from DQNBot import ChipzenDQNBot, load_poker_net, _make_raise_action, ACTION_DIM


def _format_action_label(action: Action, state: GameState) -> str:
    """Turn a Chipzen Action + GameState into a clear human-readable label."""
    kind_raw = (
        getattr(action, "kind", None)
        or getattr(action, "action", None)
        or getattr(action, "type", None)
        or str(action)
    )
    kind = str(kind_raw).lower().removeprefix("actionkind.").removeprefix("action.")

    to_call = int(
        getattr(state, "to_call", None)
        if getattr(state, "to_call", None) is not None
        else (getattr(state, "call_amount", 0) or 0)
    )
    amount = getattr(action, "amount", None)
    if amount is None:
        amount = getattr(action, "value", None)

    if kind == "fold":
        return "FOLD"
    if kind == "check":
        return "CHECK"
    if kind == "call":
        return f"CALL {to_call}" if to_call > 0 else "CHECK"
    if kind in {"raise", "bet", "all_in", "allin"}:
        verb = "BET" if to_call == 0 else "RAISE TO"
        if amount is not None:
            return f"{verb} {amount}"
        min_raise = int(getattr(state, "min_raise", 0) or 0)
        return f"{verb} {min_raise}"
    return str(action).upper()

def _extract_seat_cards(
    dealer: Any,
    obs: Dict[str, Any],
    seat: int,
    fallback_cards: Optional[List[str]] = None,
) -> List[str]:
    """Retrieve formatted hole cards for `seat` from dealer state or observation."""
    dealer_holes = getattr(dealer, "hole_cards", None)
    if isinstance(dealer_holes, (list, tuple)) and seat < len(dealer_holes):
        cards = dealer_holes[seat]
        if isinstance(cards, (list, tuple)) and cards:
            return [_format_card(c) for c in cards]

    obs_holes = obs.get("hole_cards", [])
    if (
        isinstance(obs_holes, (list, tuple))
        and obs_holes
        and isinstance(obs_holes[0], (list, tuple))
        and seat < len(obs_holes)
    ):
        return [_format_card(c) for c in obs_holes[seat]]

    return list(fallback_cards) if fallback_cards else []

def build_bot_from_checkpoint(
    checkpoint_path: str,
    device: str | torch.device = "cpu",
    use_epsilon: bool = False,
    epsilon: float = 0.0,
) -> ChipzenDQNBot:
    """Load a checkpoint (MLP or Hybrid) and wrap it in a ready-to-play ChipzenDQNBot."""
    model, checkpoint = load_poker_net(
        checkpoint_path,
        map_location=str(device),
        device=device,
    )
    model_type = str(checkpoint.get("model_type", "mlp")).lower().strip()
    is_hybrid = model_type == "hybrid"

    # Total flat vector length (e.g., 81 for MLP, 336 + 81 = 417 for Hybrid)
    state_dim = int(checkpoint["state_dim"])
    action_dim = int(checkpoint.get("action_dim", ACTION_DIM))

    return ChipzenDQNBot(
        model=model,
        state_dim=state_dim,
        action_dim=action_dim,
        use_epsilon=use_epsilon,
        epsilon=epsilon,
        device=device,
        include_card_grid=is_hybrid,
    )


class HumanTUIBot(Bot):
    """Interactive terminal bot that prompts a human player for Chipzen Actions."""

    def __init__(self, player_name: str = "You") -> None:
        self.player_name = player_name

    def _legal_action_names(self, state: GameState) -> List[str]:
        valid = [str(a).lower() for a in (getattr(state, "valid_actions", None) or [])]
        to_call = int(
            getattr(state, "to_call", None)
            if getattr(state, "to_call", None) is not None
            else (getattr(state, "call_amount", 0) or 0)
        )
        min_raise = int(getattr(state, "min_raise", 0) or 0)
        max_raise = int(getattr(state, "max_raise", 0) or 0)

        names: List[str] = []
        if "fold" in valid and to_call > 0:
            names.append("fold (f)")
        if to_call == 0 and "check" in valid:
            names.append("check (k)")
        if to_call > 0 and "call" in valid:
            names.append(f"call {to_call} (c)")
        if ("raise" in valid or "bet" in valid) and max_raise > to_call and min_raise > 0:
            verb = "bet" if to_call == 0 else "raise"
            names.append(f"{verb} <amt> (r [{min_raise}..{max_raise}])")
        if not names:
            names.append("check/fold")
        return names

    def render_state(
        self,
        state: GameState,
        hand_num: int,
        pending_ai_actions: List[str],
    ) -> None:
        hole = getattr(state, "hole_cards", None) or []
        board = getattr(state, "board", None) or getattr(state, "community_cards", None) or []
        phase = str(getattr(state, "phase", "unknown")).upper()
        pot = int(getattr(state, "pot", 0) or 0)
        to_call = int(
            getattr(state, "to_call", None)
            if getattr(state, "to_call", None) is not None
            else (getattr(state, "call_amount", 0) or 0)
        )
        min_raise = int(getattr(state, "min_raise", 0) or 0)
        max_raise = int(getattr(state, "max_raise", 0) or 0)
        stacks = list(getattr(state, "stacks", None) or [])
        seat = int(getattr(state, "seat", 0) or 0)
        button = int(getattr(state, "button", 0) or 0)

        board_str = " ".join(str(c) for c in board) if board else "[empty]"
        hole_str = " ".join(str(c) for c in hole) if hole else "[hidden]"
        role_str = "BTN/SB" if seat == button else "BB"

        print("\n" + "=" * 64)
        print(f"Hand #{hand_num} | Phase: {phase} | Seat {seat} ({role_str}) | Pot: {pot}")
        if stacks:
            print(f"Stacks: {stacks}")

        print("-" * 64)
        print("AI Actions Since Your Last Turn:")
        if pending_ai_actions:
            for entry in pending_ai_actions:
                print(f"  -> {entry}")
        else:
            print("  -> (none yet)")
        print("-" * 64)

        print(f"Board:      {board_str}")
        print(f"Your Hand:  {hole_str}")
        print(f"To Call:    {to_call} | Raise Range: [{min_raise}, {max_raise}]")
        print("Legal:      " + " | ".join(self._legal_action_names(state)))
        print("=" * 64)

    def decide(self, state: GameState) -> Action:
        valid = [str(a).lower() for a in (getattr(state, "valid_actions", None) or [])]
        to_call = int(
            getattr(state, "to_call", None)
            if getattr(state, "to_call", None) is not None
            else (getattr(state, "call_amount", 0) or 0)
        )
        min_raise = int(getattr(state, "min_raise", 0) or 0)
        max_raise = int(getattr(state, "max_raise", 0) or 0)
        can_raise = ("raise" in valid or "bet" in valid) and max_raise > to_call and min_raise > 0

        while True:
            try:
                raw = input(f"[{self.player_name}] Action (f/k/c/r [amt], q to quit): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting TUI.")
                sys.exit(0)

            if not raw:
                continue

            if raw in {"q", "quit", "exit"}:
                print("Exiting TUI.")
                sys.exit(0)

            parts = raw.split()
            cmd = parts[0]

            if cmd in {"f", "fold"}:
                if to_call == 0:
                    print("Nothing to call; choose 'check' (k) or 'raise' (r).")
                    continue
                return Action.fold()

            if cmd in {"k", "check"}:
                if to_call > 0:
                    print(f"Cannot check facing a bet of {to_call}; choose 'call' (c), 'raise' (r), or 'fold' (f).")
                    continue
                return Action.check()

            if cmd in {"c", "call"}:
                if to_call == 0:
                    return Action.check()
                return Action.call()

            if cmd in {"r", "raise", "b", "bet"}:
                if not can_raise:
                    print("Raising/betting is not currently available.")
                    continue
                if len(parts) >= 2:
                    try:
                        target = int(float(parts[1]))
                    except ValueError:
                        print("Invalid raise amount. Example: r 20")
                        continue
                else:
                    target = min_raise
                if target < min_raise or target > max_raise:
                    print(f"Clamping/adjusting amount to legal range [{min_raise}, {max_raise}].")
                return _make_raise_action(target, min_raise, max_raise)

            print("Unknown command. Use f (fold), k (check), c (call), r [amount] (raise), or q (quit).")


def play_match_tui(
    checkpoint_path: str,
    num_hands: int = 20,
    start_stack: int = 500,
    small_blind: int = 1,
    big_blind: int = 2,
    human_seat: Optional[int] = None,
    epsilon: float = 0.0,
) -> None:
    # model, ckpt = load_poker_net(checkpoint_path)
    ai_bot = build_bot_from_checkpoint(checkpoint_path)
    # state_dim = int(ckpt["state_dim"])
    # action_dim = int(ckpt["action_dim"])

    cz_env: ChipzenPokerEnv = make_heads_up_holdem_env(
        start_stack=start_stack,
        small_blind=small_blind,
        big_blind=big_blind,
    )

    human_bot = HumanTUIBot(player_name="You")
    # ai_bot = ChipzenDQNBot(
    #     model=model,
    #     state_dim=state_dim,
    #     action_dim=action_dim,
    #     use_epsilon=(epsilon > 0.0),
    #     epsilon=epsilon,
    # )

    total_human_profit = 0
    print(f"Loaded model from {checkpoint_path}")# (state_dim={state_dim}, action_dim={action_dim}).")

    for hand_num in range(1, num_hands + 1):
        if hasattr(cz_env.dealer, "button") and hasattr(cz_env.dealer, "num_players"):
            cz_env.dealer.button = (hand_num - 1) % cz_env.dealer.num_players

        h_seat = (hand_num - 1) % 2 if human_seat is None else human_seat
        a_seat = 1 - h_seat
        bots: Dict[int, Bot] = {h_seat: human_bot, a_seat: ai_bot}

        obs, state = cz_env.reset()
        done = [False] * len(obs.get("stacks", [True, True]))
        payouts = [0] * len(done)

        # Snapshot both hands immediately after deal so they are always available at hand end
        dealt_cards: Dict[int, List[str]] = {
            seat: _extract_seat_cards(cz_env.dealer, obs, seat)
            for seat in (h_seat, a_seat)
        }

        pending_ai_actions: List[str] = []
        hand_log: List[str] = []

        while not all(done):
            acting_seat = obs.get("action", -1)
            if acting_seat < 0 or state is None:
                break

            phase = str(getattr(state, "phase", "unknown")).upper()
            pot_before = int(getattr(state, "pot", 0) or 0)

            if acting_seat == h_seat:
                human_bot.render_state(state, hand_num, pending_ai_actions)
                pending_ai_actions.clear()
                action = human_bot.decide(state)
                label = _format_action_label(action, state)
                hand_log.append(f"[{phase} | Pot {pot_before}] You (Seat {h_seat}): {label}")
            else:
                action = bots[acting_seat].decide(state)
                label = _format_action_label(action, state)
                ai_entry = f"[{phase} | Pot {pot_before}] AI (Seat {a_seat}): {label}"
                pending_ai_actions.append(ai_entry)
                hand_log.append(ai_entry)
                print(f"  >> {ai_entry}")

            obs, state, payouts, done = cz_env.step_action(action)

        if pending_ai_actions:
            print("\nFinal AI Actions Before Hand End:")
            for entry in pending_ai_actions:
                print(f"  -> {entry}")

        human_cards = _extract_seat_cards(cz_env.dealer, obs, h_seat, dealt_cards.get(h_seat))
        ai_cards = _extract_seat_cards(cz_env.dealer, obs, a_seat, dealt_cards.get(a_seat))

        hand_profit = int(payouts[h_seat]) if h_seat < len(payouts) else 0
        total_human_profit += hand_profit
        final_stacks = obs.get("stacks", [])
        board_final = " ".join(_format_card(c) for c in obs.get("community_cards", [])) or "[none]"
        human_hand_str = " ".join(human_cards) if human_cards else "[unknown]"
        ai_hand_str = " ".join(ai_cards) if ai_cards else "[unknown]"

        print("-" * 64)
        print(f"Hand #{hand_num} Complete | Board: {board_final}")
        print(f"Cards Revealed -> You (Seat {h_seat}): {human_hand_str} | AI (Seat {a_seat}): {ai_hand_str}")
        if hand_log:
            print("Hand Action Log:")
            for item in hand_log:
                print(f"  - {item}")
        print(f"Your Payout: {hand_profit:+d} | Session Total: {total_human_profit:+d} | Stacks: {final_stacks}")
        print("-" * 64)

        if 0 in cz_env.dealer.stacks:
            print("A player busted out; resetting stacks for next match segment.")
            cz_env.env.reset(reset_stacks=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play against a trained Chipzen DQN poker bot in a TUI.")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/poker_dqn_final.pt",
        help="Path to saved model checkpoint (default: checkpoints/poker_dqn_final.pt)",
    )
    parser.add_argument("--hands", type=int, default=20, help="Number of hands to play (default: 20)")
    parser.add_argument("--stack", type=int, default=500, help="Starting stack per player (default: 500)")
    parser.add_argument("--sb", type=int, default=1, help="Small blind (default: 1)")
    parser.add_argument("--bb", type=int, default=2, help="Big blind (default: 2)")
    parser.add_argument(
        "--seat",
        type=int,
        choices=[0, 1],
        default=None,
        help="Fixed seat (0 or 1) for human; omit to alternate each hand",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.0,
        help="Optional exploration rate for the AI bot during TUI play (default: 0.0)",
    )
    return parser.parse_args()


if __name__ == "__main__":

    checkpoint = "/home/john/projects/poker_ai/ai-poker/checkpoints/poker_dqn_ep_00200.pt"
    hands = 100
    stack = 10000
    sb = 50
    bb = 100
    seat = 0
    epsilon = 0.0

    play_match_tui(
        checkpoint_path=checkpoint,
        num_hands=hands,
        start_stack=stack,
        small_blind=sb,
        big_blind=bb,
        human_seat=seat,
        epsilon=epsilon,
    )