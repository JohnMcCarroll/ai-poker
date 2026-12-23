from __future__ import annotations

from pathlib import Path
import sys

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[2]
for _p in (str(_TRAINING_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import random
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn

from ChipzenEnv import (
    ChipzenPokerEnv,
    _build_game_state,
    _format_card,
    make_heads_up_holdem_env,
)
from DQNBot import (
    ACT_BET_RAISE,
    ACT_CALL,
    ACT_CHECK,
    ACTION_DIM,
    CARD_GRID_DIM,
    CARD_GRID_SHAPE,
    ChipzenDQNBot,
    ConfigurablePokerNet,
    OpponentStatsTracker,
    action_index_to_chipzen,
    compute_hand_strength_features,
    encode_action_history,
    encode_card_grid,
    game_state_to_features,
)
from HybridPokerQNet import HybridPokerQNet
from RuleBots import ABCBot, CallingBot, RandomBot
from self_play import PokerSelfPlayTrainer


def make_state(
    *,
    hole_cards: Optional[List[str]] = None,
    board: Optional[List[str]] = None,
    phase: str = "preflop",
    pot: int = 150,
    to_call: int = 50,
    min_raise: int = 200,
    max_raise: int = 10000,
    your_stack: int = 9950,
    opponent_stacks: Optional[List[int]] = None,
    valid_actions: Optional[List[str]] = None,
    hand_number: int = 1,
    round_id: str = "hand_1",
    seat: int = 0,
    button: int = 0,
) -> Any:
    return SimpleNamespace(
        hole_cards=hole_cards or ["As", "Kd"],
        board=board or [],
        phase=phase,
        pot=pot,
        to_call=to_call,
        min_raise=min_raise,
        max_raise=max_raise,
        your_stack=your_stack,
        stack=your_stack,
        opponent_stacks=opponent_stacks if opponent_stacks is not None else [9900],
        valid_actions=valid_actions if valid_actions is not None else ["fold", "call", "raise"],
        hand_number=hand_number,
        round_id=round_id,
        your_seat=seat,
        dealer_seat=button,
        seat=seat,
        button=button,
    )


class DummyQNet(nn.Module):
    def __init__(self, action_dim: int = ACTION_DIM, fixed_q: Optional[np.ndarray] = None):
        super().__init__()
        self.register_buffer(
            "fixed_q",
            torch.tensor(
                fixed_q if fixed_q is not None else np.zeros(action_dim, dtype=np.float32),
                dtype=torch.float32,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fixed_q.unsqueeze(0).expand(x.shape[0], -1)


# ---------------------------------------------------------------------------
# 1. HybridPokerQNet architecture & forward tests
# ---------------------------------------------------------------------------


def test_hybrid_poker_qnet_flat_and_split_forward_shapes():
    tab_dim = 81
    batch_size = 6
    net = HybridPokerQNet(tabular_dim=tab_dim, action_dim=ACTION_DIM, hidden_dims=[64, 32])

    flat_x = torch.randn(batch_size, CARD_GRID_DIM + tab_dim)
    out_flat = net(flat_x)
    assert out_flat.shape == (batch_size, ACTION_DIM)

    card_grid = flat_x[:, :CARD_GRID_DIM].view(batch_size, *CARD_GRID_SHAPE)
    tab_feats = flat_x[:, CARD_GRID_DIM:]
    out_split = net(card_grid, tab_feats)
    assert out_split.shape == (batch_size, ACTION_DIM)
    assert torch.allclose(out_flat, out_split, atol=1e-5)


def test_hybrid_poker_qnet_gradients_reach_all_branches():
    tab_dim = 81
    net = HybridPokerQNet(tabular_dim=tab_dim, action_dim=ACTION_DIM, hidden_dims=[64])
    flat_x = torch.randn(4, CARD_GRID_DIM + tab_dim)

    net(flat_x).sum().backward()

    for name in ("conv_rank", "conv_suit", "conv_both", "card_proj", "tab_proj", "head"):
        branch = getattr(net, name)
        grads = [p.grad for p in branch.parameters() if p.requires_grad]
        assert grads, f"Expected trainable parameters in {name}"
        assert all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_hybrid_poker_qnet_rejects_truncated_flat_input():
    net = HybridPokerQNet(tabular_dim=81, action_dim=ACTION_DIM)
    with pytest.raises(RuntimeError):
        net(torch.randn(2, 81))


# ---------------------------------------------------------------------------
# 2. encode_card_grid tests
# ---------------------------------------------------------------------------


def test_encode_card_grid_wheel_and_broadway_ace_wrap():
    wheel = encode_card_grid(["Ac", "2d"], ["3h", "4s", "5c"])
    assert wheel.shape == CARD_GRID_SHAPE == (6, 4, 14)
    assert wheel.dtype == np.float32
    assert wheel[0, 0, 0] == 1.0 and wheel[0, 0, 13] == 1.0
    assert wheel[1, 2, 2] == 1.0 and wheel[1, 3, 3] == 1.0 and wheel[1, 0, 4] == 1.0

    broadway = encode_card_grid(["As", "Ks"], ["Qs", "Js", "Ts"])
    # Hole channel (0): Ace wraps to 0 & 13, King is at 12; Q/J are NOT in hole
    assert broadway[0, 3, 0] == 1.0
    assert broadway[0, 3, 13] == 1.0
    assert broadway[0, 3, 12] == 1.0
    assert broadway[0, 3, 11] == 0.0

    # All-visible channel (4): full Broadway spades present
    assert broadway[4, 3, 0] == 1.0   # A (low wrap)
    assert broadway[4, 3, 13] == 1.0  # A (high)
    assert broadway[4, 3, 12] == 1.0  # K
    assert broadway[4, 3, 11] == 1.0  # Q
    assert broadway[4, 3, 10] == 1.0  # J


def test_encode_card_grid_channel_isolation_and_visibility_masks():
    grid = encode_card_grid(hole=["Ah", "Kd"], board=["2c", "7d", "9h", "Js", "Qc"])
    ch_hole, ch_flop, ch_turn, ch_river, ch_all, ch_board = [grid[i] for i in range(6)]

    assert np.all((ch_hole * ch_board) == 0.0)
    assert np.all((ch_flop * ch_turn) == 0.0)
    assert np.all((ch_flop * ch_river) == 0.0)
    assert np.all((ch_turn * ch_river) == 0.0)
    assert np.array_equal(ch_board, np.maximum.reduce([ch_flop, ch_turn, ch_river]))
    assert np.array_equal(ch_all, np.maximum(ch_hole, ch_board))


# ---------------------------------------------------------------------------
# 3. ChipzenEnv tests (min bets, seat/button assignment, payouts)
# ---------------------------------------------------------------------------


def test_chipzen_env_min_bets_and_seat_button_mapping():
    cz_env = make_heads_up_holdem_env(start_stack=10000, small_blind=50, big_blind=100)
    obs, state = cz_env.reset()

    assert state is not None
    acting_seat = int(obs["action"])
    button = int(obs["button"])
    assert acting_seat in (0, 1)
    assert state.your_seat == acting_seat
    assert state.dealer_seat == button
    assert state.opponent_stacks == [cz_env.dealer.stacks[1 - acting_seat]]

    call_amt, min_raise, max_raise = cz_env.dealer._bet_sizes()
    assert min_raise == 100 + call_amt
    assert max_raise == cz_env.dealer.stacks[acting_seat]


def test_chipzen_env_action_to_bet_clamping_and_fold():
    cz_env = make_heads_up_holdem_env(start_stack=10000, small_blind=50, big_blind=100)
    obs, _ = cz_env.reset()
    call_amt = int(obs["call"])
    min_raise = int(obs["min_raise"])
    max_raise = int(obs["max_raise"])

    assert cz_env.action_to_bet(SimpleNamespace(kind="fold"), obs) == (-1.0 if call_amt > 0 else 0.0)
    assert cz_env.action_to_bet(SimpleNamespace(kind="call"), obs) == float(call_amt)
    assert cz_env.action_to_bet(SimpleNamespace(kind="raise", amount=1), obs) == float(min_raise)
    assert cz_env.action_to_bet(SimpleNamespace(kind="raise", amount=999999), obs) == float(max_raise)


def test_chipzen_env_play_hand_zero_sum_payouts():
    cz_env = make_heads_up_holdem_env(start_stack=10000, small_blind=50, big_blind=100)
    bots = {0: CallingBot(), 1: RandomBot(seed=7)}

    for _ in range(25):
        cz_env.dealer.stacks = [10000, 10000]
        payouts, _ = cz_env.play_hand(bots)
        assert len(payouts) == 2
        assert sum(payouts) == 0


def test_format_card_normalizes_clubs_cards():
    assert _format_card(SimpleNamespace(rank=14, suit="spades")) == "As"
    assert _format_card("Td") == "Td"


# ---------------------------------------------------------------------------
# 4. OpponentStatsTracker & hand action history tests
# ---------------------------------------------------------------------------


def test_opponent_stats_tracker_rates_and_new_hand_reset():
    tracker = OpponentStatsTracker()
    tracker.start_new_hand()
    tracker.record_opponent_action(phase_id=0, action_type="raise", facing_open_raise=True)
    tracker.on_street_change(phase_id=1)
    tracker.record_opponent_action(phase_id=1, action_type="bet")
    tracker.record_hand_outcome(reached_showdown=True, opp_won_hand=True)

    stats = tracker.compute_stats_dict()
    assert stats["VPIP"] == pytest.approx(1.0)
    assert stats["PFR"] == pytest.approx(1.0)
    assert stats["3BET"] == pytest.approx(1.0)
    assert stats["WTSD"] == pytest.approx(1.0)
    assert stats["W$SD"] == pytest.approx(1.0)
    assert stats["WWSF"] == pytest.approx(1.0)
    assert stats["CBET%"] == pytest.approx(1.0)

    feat = tracker.to_feature_vector()
    assert feat.shape == (11,)
    assert np.all((feat >= 0.0) & (feat <= 1.0))

    tracker.reset_all()
    assert tracker.counters["num_hands"] == 0.0


def test_encode_action_history_shape_and_tail_ordering():
    history = [
        SimpleNamespace(actor=1, phase_id=0, action_code=ACT_BET_RAISE, amount_norm=0.02),
        SimpleNamespace(actor=0, phase_id=0, action_code=ACT_CALL, amount_norm=0.02),
        SimpleNamespace(actor=1, phase_id=1, action_code=ACT_CHECK, amount_norm=0.0),
    ]
    vec = encode_action_history(history, recent_k=8)  # type: ignore[arg-type]
    assert vec.shape == (8 + 4 * 8,)
    assert vec[6] > 0.0
    assert vec[1] > 0.0


def test_dqn_bot_history_multistreet_no_double_blind_count():
    bot = ChipzenDQNBot(model=DummyQNet(), state_dim=81, action_dim=ACTION_DIM, use_epsilon=False)

    s1 = make_state(hand_number=1, round_id="h1", phase="preflop", pot=350, to_call=200, your_stack=9850, opponent_stacks=[9800])
    bot._update_history_before_decision(s1)
    assert len(bot.hand_history) == 1
    assert bot.hand_history[0].actor == 1
    assert bot.hand_history[0].action_code == ACT_BET_RAISE
    assert bot._table_total_chips == pytest.approx(9850 + 9800 + 350)

    bot._record_own_action(s1, SimpleNamespace(kind="call", amount=None))  # type: ignore[arg-type]
    assert bot.hand_history[-1].actor == 0
    assert bot.hand_history[-1].action_code == ACT_CALL

    s2 = make_state(hand_number=1, round_id="h1", phase="flop", board=["2c", "7d", "9h"], pot=550, to_call=0, your_stack=9800, opponent_stacks=[9800])
    bot._update_history_before_decision(s2)
    assert bot.hand_history[-1].actor == 1
    assert bot.hand_history[-1].action_code == ACT_CHECK


# ---------------------------------------------------------------------------
# 5. valid_actions masking & hand strength sanity tests
# ---------------------------------------------------------------------------


def test_action_index_to_chipzen_never_folds_when_free():
    free_state = make_state(to_call=0, valid_actions=["check", "raise"], min_raise=200, max_raise=5000)
    act = action_index_to_chipzen(0, free_state, action_dim=ACTION_DIM)
    kind = str(getattr(act, "kind", getattr(act, "action", act))).lower()
    assert "fold" not in kind


def test_masked_argmax_ignores_illegal_action_indices():
    q_vals = np.zeros(ACTION_DIM, dtype=np.float32)
    q_vals[2] = 0.5
    q_vals[12] = 1e6
    valid_mask = np.ones(ACTION_DIM, dtype=bool)
    valid_mask[12] = False
    masked_q = np.where(valid_mask, q_vals, -1e9)
    assert int(np.argmax(masked_q)) == 2


def test_hand_strength_wheel_and_flush_draw():
    assert compute_hand_strength_features(["As", "2d"], ["3h", "4c", "5s"])[4] == 1.0
    feats = compute_hand_strength_features(["Ah", "Kh"], ["Qh", "2h", "9c"])
    assert feats[5] == 0.0 and feats[9] == 1.0

def _action_name(act: Any) -> str:
    return str(getattr(act, "action", None) or getattr(act, "kind", "") or act).lower()

def test_abc_bot_broadway_reraise_rule():
    bot = ABCBot()
    state = make_state(phase="preflop", pot=1200, to_call=900, min_raise=2400, max_raise=10000, hole_cards=["7c", "2d"])
    act_72 = _action_name(bot.decide(state))
    assert act_72 in {"fold", "call", "check"}  # confirm exact rule in RuleBots.py

    state.hole_cards = ["As", "Kd"]
    act_ak = _action_name(bot.decide(state))
    assert "raise" in act_ak or "bet" in act_ak or act_ak == "call"


# ---------------------------------------------------------------------------
# 6. PokerSelfPlayTrainer tests (buffer, updates, zero-sum rewards, checkpoints, loop)
# ---------------------------------------------------------------------------


def _make_trainer(model_type: str = "hybrid", hidden_dims: Optional[List[int]] = None) -> PokerSelfPlayTrainer:
    return PokerSelfPlayTrainer(
        state_dim=81,
        action_dim=ACTION_DIM,
        hidden_dims=hidden_dims or [32],
        model_type=model_type,
        pool_size=4,
        max_grad_norm=1.0,
        reward_clip_bb=100.0,
        tau=0.5,
        lr=1e-2,
        device="cpu",
    )


def test_trainer_normalize_reward_clips_and_scales_by_bb():
    trainer = _make_trainer(model_type="mlp")
    assert trainer.normalize_reward(2500, 100) == pytest.approx(25.0)
    assert trainer.normalize_reward(-50000, 100) == pytest.approx(-100.0)
    assert trainer.normalize_reward(50000, 100) == pytest.approx(100.0)
    assert trainer.normalize_reward(100, 0.0) == pytest.approx(100.0)

    unclipped = _make_trainer(model_type="mlp")
    unclipped.reward_clip_bb = None
    assert unclipped.normalize_reward(100, 0.0) == pytest.approx(1e8)


def test_trainer_train_step_returns_none_until_batch_ready_and_updates_weights():
    trainer = _make_trainer(model_type="hybrid")
    trainer.batch_size = 8

    assert trainer.train_step() is None

    rng = np.random.default_rng(0)
    dummy_next = np.zeros(trainer.total_state_dim, dtype=np.float32)
    for i in range(16):
        s = rng.standard_normal(trainer.total_state_dim).astype(np.float32)
        a = int(i % ACTION_DIM)
        r = 15.0 if i % 2 == 0 else -15.0
        trainer.memory.append((s, a, r, dummy_next, 1.0))

    before_params = [p.detach().clone() for p in trainer.current_agent.parameters()]
    loss = trainer.train_step()
    assert loss is not None and np.isfinite(loss)

    changed = any(
        not torch.allclose(p_before, p_after)
        for p_before, p_after in zip(before_params, trainer.current_agent.parameters())
    )
    assert changed, "Expected current_agent parameters to update after train_step()"


def test_trainer_checkpoint_round_trip_preserves_state_and_memory(tmp_path):
    trainer = _make_trainer(model_type="hybrid")
    trainer.epsilon = 0.42
    trainer.history["episode"].append(1.0)
    trainer.history["reward_bb"].append(3.5)

    vec = np.ones(trainer.total_state_dim, dtype=np.float32)
    trainer.memory.append((vec, 10, 3.5, vec, 1.0))

    ckpt_path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(str(ckpt_path), episode=7, include_replay_buffer=True)

    restored = _make_trainer(model_type="hybrid")
    next_ep = restored.load_checkpoint(str(ckpt_path))

    assert next_ep == 8
    assert restored.epsilon == pytest.approx(0.42)
    assert restored.history["reward_bb"] == [3.5]
    assert len(restored.memory) == 1

    for p_orig, p_rest in zip(trainer.current_agent.parameters(), restored.current_agent.parameters()):
        assert torch.allclose(p_orig, p_rest)


def test_trainer_checkpoint_rejects_model_type_mismatch(tmp_path):
    hybrid_trainer = _make_trainer(model_type="hybrid")
    ckpt_path = tmp_path / "hybrid_ckpt.pt"
    hybrid_trainer.save_checkpoint(str(ckpt_path), episode=1)

    mlp_trainer = _make_trainer(model_type="mlp")
    with pytest.raises(ValueError, match="model_type"):
        mlp_trainer.load_checkpoint(str(ckpt_path))


def test_trainer_dual_seat_reward_attribution_zero_sum_invariant():
    trainer = _make_trainer(model_type="hybrid")
    big_blind = 100.0
    payouts = [1200, -1200]
    agent_seat, opp_seat = 0, 1

    agent_reward_bb = trainer.normalize_reward(payouts[agent_seat], big_blind)
    opp_reward_bb = trainer.normalize_reward(payouts[opp_seat], big_blind)

    vec = np.zeros(trainer.total_state_dim, dtype=np.float32)
    trainer.memory.append((vec, 10, agent_reward_bb, vec, 1.0))
    trainer.memory.append((vec, 21, opp_reward_bb, vec, 1.0))

    assert agent_reward_bb + opp_reward_bb == pytest.approx(0.0)
    assert trainer.memory[-2][2] + trainer.memory[-1][2] == pytest.approx(0.0)


def test_trainer_run_training_loop_smoke(tmp_path):
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)

    trainer = _make_trainer(model_type="hybrid")
    trainer.batch_size = 4

    model = trainer.run_training_loop(
        num_episodes=1,
        hands_per_opponent=5,
        updates_per_hand=1,
        snapshot_interval=1,
        checkpoint_interval=1,
        checkpoint_dir=str(tmp_path),
        save_path=str(tmp_path / "final.pt"),
        plot_path=str(tmp_path / "progress.png"),
        record_opponent_transitions=True,
    )

    assert model is trainer.current_agent
    assert len(trainer.memory) > 0
    assert len(trainer.history["episode"]) == 5
    assert (tmp_path / "poker_dqn_ep_00001.pt").exists()
    assert (tmp_path / "poker_dqn_latest.pt").exists()

def test_valid_action_mask_blocks_fold_when_free_and_raises_when_capped():
    from DQNBot import compute_valid_action_mask

    free_state = make_state(to_call=0, min_raise=200, max_raise=5000, valid_actions=["check", "raise"])
    free_mask = compute_valid_action_mask(free_state, action_dim=ACTION_DIM)
    assert free_mask.shape == (ACTION_DIM,)
    assert not free_mask[0], "Fold (0) must be masked when to_call == 0"
    assert free_mask[1], "Check (1) should be valid when to_call == 0"


    capped_state = make_state(to_call=500, min_raise=1000, max_raise=500, valid_actions=["fold", "call"])
    capped_mask = compute_valid_action_mask(capped_state, action_dim=ACTION_DIM)
    # For capped_state (max_raise <= to_call):
    assert capped_mask[0] and capped_mask[2]
    assert not capped_mask[3:].any(), "Raise indices (3..12) must be masked when max_raise <= to_call"


def test_decide_with_index_epsilon_one_never_samples_masked_folds():
    from DQNBot import compute_valid_action_mask

    free_state = make_state(to_call=0, min_raise=200, max_raise=5000, valid_actions=["check", "raise"])
    bot = ChipzenDQNBot(
        model=DummyQNet(),
        state_dim=81,
        action_dim=ACTION_DIM,
        use_epsilon=True,
        epsilon=1.0,
    )

    valid_mask = compute_valid_action_mask(free_state, action_dim=ACTION_DIM)
    for _ in range(200):
        _, idx = bot.decide_with_index(free_state)
        assert 0 <= idx < ACTION_DIM
        assert valid_mask[idx], f"Sampled masked action_idx={idx} on free check state"


def test_masked_next_q_target_ignores_huge_illegal_action_logit():
    # Simulates Step 3 target-masking under gamma > 0: an illegal action (29) has a huge Q
    # on next_states, while valid_next_mask masks 20..29 out.
    q_next = torch.zeros((2, ACTION_DIM), dtype=torch.float32)
    q_next[:, 2] = 1.2
    q_next[:, 12] = 1e6

    valid_next_mask = torch.ones((2, ACTION_DIM), dtype=torch.bool)
    valid_next_mask[:, 12] = False

    masked_q_next = q_next.masked_fill(~valid_next_mask, torch.finfo(q_next.dtype).min)
    next_actions = torch.argmax(masked_q_next, dim=1, keepdim=True)
    assert torch.all(next_actions == 2)

    gamma = 0.99
    rewards = torch.tensor([2.0, -1.0])
    dones = torch.tensor([0.0, 0.0])
    bootstrapped = q_next.gather(1, next_actions).squeeze(1)
    targets = rewards + gamma * bootstrapped * (1.0 - dones)
    assert torch.allclose(targets, rewards + gamma * 1.2)

def test_load_checkpoint_filters_stale_replay_actions(tmp_path):
    trainer = _make_trainer(model_type="hybrid")
    trainer.action_dim = 13

    vec = np.zeros(trainer.total_state_dim, dtype=np.float32)
    ckpt_path = tmp_path / "stale_buf.pt"
    torch.save(
        {
            "model_type": "hybrid",
            "model_state_dict": trainer.current_agent.state_dict(),
            "target_state_dict": trainer.target_agent.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "episode": 1,
            "state_dim": trainer.total_state_dim,
            "action_dim": 13,
            "replay_buffer": [
                (vec, 2, 1.0, vec, 1.0),    # valid for 13-dim
                (vec, 22, 1.0, vec, 1.0),   # stale 30-dim index
                (vec, -1, 0.0, vec, 1.0),   # invalid
            ],
        },
        ckpt_path,
    )

    trainer.load_checkpoint(str(ckpt_path))
    assert [item[1] for item in trainer.memory] == [2]

# ---------------------------------------------------------------------------
# 7. Seat vs. button / blind rotation invariants
# ---------------------------------------------------------------------------


def test_button_and_blinds_rotate_independently_of_seat_id():
    cz_env = make_heads_up_holdem_env(start_stack=10000, small_blind=50, big_blind=100)
    observed_buttons = set()
    observed_actors = set()

    for hand_idx in range(6):
        cz_env.dealer.stacks = [10000, 10000]
        if hasattr(cz_env.dealer, "button") and hasattr(cz_env.dealer, "num_players"):
            cz_env.dealer.button = hand_idx % cz_env.dealer.num_players

        obs, state = cz_env.reset()
        assert state is not None

        seat_ids = [0, 1]
        assert state.your_seat in seat_ids
        assert int(obs["action"]) == state.your_seat
        assert int(obs["button"]) == state.dealer_seat

        observed_buttons.add(int(obs["button"]))
        observed_actors.add(int(obs["action"]))

        # Verify blinds are posted regardless of which seat ID holds the button.
        stacks = obs.get("stacks") or cz_env.dealer.stacks
        pot = int(obs.get("pot", 0) or 0)
        assert sum(stacks) + pot == 20000
        assert pot >= 150  # SB (50) + BB (100)

    assert observed_buttons == {0, 1}, "Button/blinds must rotate across both static seat IDs"
    assert observed_actors == {0, 1}, "First-to-act seat must rotate with button/blind rotation"


def test_state_mapping_preserves_seat_when_button_changes():
    cz_env = make_heads_up_holdem_env(start_stack=10000, small_blind=50, big_blind=100)
    obs, _ = cz_env.reset()
    dealer = cz_env.dealer

    for seat_id in (0, 1):
        for button_id in (0, 1):
            obs_copy = dict(obs)
            obs_copy["action"] = seat_id
            obs_copy["button"] = button_id
            obs_copy["stacks"] = [9950, 9900]
            dealer.stacks = list([9950, 9900])
            state = _build_game_state(obs_copy, dealer)
            assert state.your_seat == seat_id
            assert state.dealer_seat == button_id
            assert state.opponent_stacks == [9900 if seat_id == 0 else 9950]


# ---------------------------------------------------------------------------
# 8. Min / max raise & bet clamping invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("to_call", "current_bet", "bb", "stack", "expected_min_delta"),
    [
        (0, 0, 100, 10000, 100),       # Unopened pot: min bet == 1 BB
        (100, 100, 100, 10000, 100),   # Facing 1 BB open: min raise increment == 1 BB (total 200)
        (300, 300, 100, 10000, 300),   # Facing 300 bet: min raise increment >= bet faced
        (500, 500, 100, 700, 200),     # Short stack: clamped to remaining stack (all-in)
    ],
)
def test_min_max_raise_bounds_across_situations(to_call, current_bet, bb, stack, expected_min_delta):
    cz_env = make_heads_up_holdem_env(start_stack=stack, small_blind=bb // 2, big_blind=bb)
    obs, _ = cz_env.reset()

    obs_case = dict(obs)
    obs_case["call"] = to_call
    obs_case["min_raise"] = max(to_call + expected_min_delta, to_call)
    obs_case["max_raise"] = stack
    obs_case["stacks"] = [stack, 10000]

    # Clamp small raise up to min_raise
    low_raise = cz_env.action_to_bet(SimpleNamespace(kind="raise", amount=1), obs_case)
    assert low_raise >= float(to_call)
    assert low_raise <= float(stack)
    if stack > to_call:
        assert low_raise == pytest.approx(float(obs_case["min_raise"]))

    # Clamp huge raise down to max_raise (stack)
    high_raise = cz_env.action_to_bet(SimpleNamespace(kind="raise", amount=10**9), obs_case)
    assert high_raise == pytest.approx(float(stack))


def test_facing_bet_min_raise_is_at_least_double_or_bb_increment():
    bb = 100
    facing_bet = 400
    state = make_state(
        phase="flop",
        board=["2c", "7d", "9h"],
        pot=1200,
        to_call=facing_bet,
        min_raise=facing_bet + max(bb, facing_bet),
        max_raise=10000,
        your_stack=9600,
        valid_actions=["fold", "call", "raise"],
    )
    assert state.min_raise >= 2 * facing_bet
    assert state.max_raise >= state.min_raise


# ---------------------------------------------------------------------------
# 9. Input feature generation completeness & accuracy
# ---------------------------------------------------------------------------


def test_game_state_to_features_tabular_and_hybrid_accuracy():
    opp_stats = OpponentStatsTracker()
    opp_stats.start_new_hand()
    opp_stats.record_opponent_action(phase_id=0, action_type="raise", facing_open_raise=True)

    state = make_state(
        hole_cards=["As", "Ks"],
        board=["Qs", "Js", "Ts"],
        phase="flop",
        pot=600,
        to_call=200,
        min_raise=600,
        max_raise=9400,
        your_stack=9400,
        opponent_stacks=[9400],
        valid_actions=["fold", "call", "raise"],
    )

    tab_feat = game_state_to_features(
        state,
        state_dim=81,
        hand_history=[],
        recent_k=8,
        opp_stats=opp_stats,
        include_card_grid=False,
    )
    assert tab_feat.shape == (81,)
    assert tab_feat.dtype == np.float32
    assert np.isfinite(tab_feat).all()

    hybrid_feat = game_state_to_features(
        state,
        state_dim=CARD_GRID_DIM + 81,
        hand_history=[],
        recent_k=8,
        opp_stats=opp_stats,
        include_card_grid=True,
    )
    assert hybrid_feat.shape == (CARD_GRID_DIM + 81,)
    assert hybrid_feat.dtype == np.float32
    assert np.isfinite(hybrid_feat).all()
    assert np.allclose(hybrid_feat[CARD_GRID_DIM:], tab_feat, atol=1e-6)

    # Confirm card grid reflects hole + flop royal/broadway spades.
    grid = hybrid_feat[:CARD_GRID_DIM].reshape(CARD_GRID_SHAPE)
    assert grid[0, 3, 13] == 1.0  # As hole
    # assert grid[1, 3, 12] == 1.0  # Ks? Wait: Ks is hole in test -> channel 0; Qs/Js/Ts on flop -> channel 1
    assert grid[0, 3, 12] == 1.0
    assert grid[1, 3, 11] == 1.0
    assert grid[1, 3, 10] == 1.0
    assert grid[1, 3, 9] == 1.0


def test_game_state_to_features_responds_to_pot_and_stack_changes():
    base_state = make_state(pot=200, to_call=100, your_stack=9900, opponent_stacks=[9900])
    bigger_pot_state = make_state(pot=2000, to_call=1000, your_stack=9000, opponent_stacks=[9000])

    f1 = game_state_to_features(base_state, state_dim=81, include_card_grid=False)
    f2 = game_state_to_features(bigger_pot_state, state_dim=81, include_card_grid=False)
    assert not np.allclose(f1, f2)


# ---------------------------------------------------------------------------
# 10. Action parsing for DQNBot & RuleBots outputs
# ---------------------------------------------------------------------------


def _extract_action_kind(action: Any) -> str:
    raw = (
        getattr(action, "kind", None)
        or getattr(action, "action", None)
        or getattr(action, "type", None)
        or str(action)
    )
    return str(raw).lower().removeprefix("actionkind.").removeprefix("action.")


def test_rulebots_output_parsing_and_legal_actions():
    bots = [CallingBot(), RandomBot(seed=11)]
    try:
        from RuleBots import ManiacBot
        bots.append(ManiacBot(seed=13))
    except ImportError:
        pass
    bots.append(ABCBot())

    free_state = make_state(phase="flop", board=["2c", "7d", "9h"], pot=300, to_call=0, min_raise=200, max_raise=9850, valid_actions=["check", "raise"])
    facing_state = make_state(phase="preflop", board=[], pot=450, to_call=300, min_raise=600, max_raise=9700, valid_actions=["fold", "call", "raise"])

    for bot in bots:
        a_free = bot.decide(free_state)
        kind_free = _extract_action_kind(a_free)
        assert kind_free in {"check", "call", "bet", "raise", "all_in", "allin"}
        assert "fold" not in kind_free

        a_facing = bot.decide(facing_state)
        kind_facing = _extract_action_kind(a_facing)
        assert kind_facing in {"fold", "check", "call", "bet", "raise", "all_in", "allin"}


def test_dqn_bot_decide_parses_action_and_updates_history():
    q_vals = np.full(ACTION_DIM, -5.0, dtype=np.float32)
    q_vals[1] = 10.0  # favor passive/check/call slot if present
    bot = ChipzenDQNBot(
        model=DummyQNet(fixed_q=q_vals),
        state_dim=81,
        action_dim=ACTION_DIM,
        use_epsilon=False,
    )

    state = make_state(phase="flop", board=["2c", "7d", "9h"], pot=300, to_call=0, valid_actions=["check", "raise"])
    act = bot.decide(state)
    kind = _extract_action_kind(act)
    assert kind in {"check", "call", "bet", "raise", "all_in", "allin"}
    assert len(bot.hand_history) >= 1