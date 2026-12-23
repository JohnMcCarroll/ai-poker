import os
import random
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from chipzen import Action, Bot, GameState, ChipzenBot

from ChipzenEnv import ChipzenPokerEnv, make_heads_up_holdem_env
from DQNBot import ChipzenDQNBot, game_state_to_features, ConfigurablePokerNet, load_poker_net, INPUT_DIM, ACTION_DIM, HIDDEN_DIMS
from RuleBots import RandomBot, CallingBot, ManiacBot, ABCBot, chipzen_action_to_index
from HybridPokerQNet import HybridPokerQNet, CARD_GRID_DIM


def make_baseline_opponents(seed: int = 123) -> List[ChipzenBot]:
    return [
        RandomBot(seed=seed + 1),
        CallingBot(),
        ManiacBot(seed=seed + 2),
        ABCBot(),
    ]


class PokerSelfPlayTrainer:
    """Manages self-play training over ChipzenPokerEnv with stabilized DQN updates."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: Optional[List[int]] = None,
        model_type: str = "hybrid",     # "mlp" (ConfigurablePokerNet) or "hybrid" (HybridPokerQNet)
        card_grid_dim: int = CARD_GRID_DIM,
        pool_size: int = 10,
        max_grad_norm: float = 1.0,
        reward_clip_bb: Optional[float] = 100.0,
        tau: float = 0.005,
        lr: float = 3e-4,
        device = "cpu"
    ):
        self.model_type = model_type.lower().strip()
        if self.model_type not in {"mlp", "hybrid"}:
            raise ValueError(f"Unsupported model_type={model_type!r}; expected 'mlp' or 'hybrid'.")

        self.card_grid_dim = card_grid_dim if self.model_type == "hybrid" else 0
        self.tabular_dim = state_dim
        self.total_state_dim = self.card_grid_dim + self.tabular_dim
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims if hidden_dims is not None else [128, 128]
        self.max_grad_norm = max_grad_norm
        self.reward_clip_bb = reward_clip_bb
        self.tau = tau

        # self.current_agent = ConfigurablePokerNet(state_dim, action_dim, self.hidden_dims)
        # self.target_agent = ConfigurablePokerNet(state_dim, action_dim, self.hidden_dims)

        self.current_agent = self._build_model()#.to(self.device)
        self.target_agent = self._build_model()#.to(self.device)

        self.update_target_network(tau=tau)

        self.device = device
        self.current_agent.to(self.device)
        self.target_agent.to(self.device)

        self.optimizer = optim.Adam(self.current_agent.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()

        self.opponent_pool: deque[ConfigurablePokerNet] = deque(maxlen=pool_size)
        self.baseline_opponent_pool = make_baseline_opponents(42)
        self._snapshot_to_pool()

        self.memory: deque[Tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=40000)
        self.batch_size = 512
        # self.gamma = 0.99
        self.gamma = 0.0
        self.epsilon = 1.0
        self.epsilon_decay = 0.9999
        self.epsilon_min = 0.05

        self.history: Dict[str, List[float]] = {
            "episode": [],
            "reward_bb": [],
            "rolling_reward_bb": [],
            "win_rate": [],
            "loss": [],
            "epsilon": [],
        }

    @property
    def use_card_grid(self) -> bool:
        return self.model_type == "hybrid"

    def save_checkpoint(
        self,
        output_path: str,
        episode: int = 0,
        include_replay_buffer: bool = False,
    ) -> str:
        """Save a full resumable training checkpoint (models, optimizer, pool, epsilon, history)."""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        payload: Dict[str, Any] = {
            "model_type": self.model_type,
            "model_state_dict": self.current_agent.state_dict(),
            "target_state_dict": self.target_agent.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "opponent_pool_state_dicts": [snap.state_dict() for snap in self.opponent_pool],
            "episode": int(episode),
            "state_dim": self.total_state_dim,
            "tabular_dim": self.tabular_dim,
            "card_grid_dim": self.card_grid_dim,
            "action_dim": self.action_dim,
            "hidden_dims": self.hidden_dims,
            "max_grad_norm": self.max_grad_norm,
            "reward_clip_bb": self.reward_clip_bb,
            "tau": self.tau,
            "epsilon": float(self.epsilon),
            "history": self.history,
        }
        if include_replay_buffer:
            payload["replay_buffer"] = list(self.memory)

        # Atomic write via temporary file so an interrupted save never corrupts an existing checkpoint
        tmp_path = f"{output_path}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, output_path)
        print(f"[Checkpoint] Saved training state at episode {episode} -> {output_path}")
        return output_path

    def load_checkpoint(self, checkpoint_path: str) -> int:
        """Restore trainer state from a saved checkpoint and return the next episode index to run."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        saved_type = checkpoint.get("model_type", "mlp")
        if saved_type != self.model_type:
            raise ValueError(
                f"Checkpoint model_type={saved_type!r} does not match trainer model_type={self.model_type!r}."
            )
        if int(checkpoint["state_dim"]) != self.total_state_dim or int(checkpoint["action_dim"]) != self.action_dim:
            raise ValueError(
                f"Shape mismatch: checkpoint ({checkpoint['state_dim']}, {checkpoint['action_dim']}) "
                f"vs trainer ({self.total_state_dim}, {self.action_dim})."
            )

        self.current_agent.load_state_dict(checkpoint["model_state_dict"])
        self.current_agent.to(self.device)

        if "target_state_dict" in checkpoint:
            self.target_agent.load_state_dict(checkpoint["target_state_dict"])
            self.target_agent.to(self.device)
            self.target_agent.eval()
        else:
            self.update_target_network(tau=1.0)

        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Restore opponent pool snapshots if present
        pool_states = checkpoint.get("opponent_pool_state_dicts", [])
        if pool_states:
            self.opponent_pool.clear()
            for state_dict in pool_states:
                snap = self._build_model().to(self.device)
                snap.load_state_dict(state_dict)
                snap.eval()
                self.opponent_pool.append(snap)

        self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
        if "history" in checkpoint:
            self.history = checkpoint["history"]

        if "replay_buffer" in checkpoint:
            raw_buf = checkpoint.get("replay_buffer") or []
            valid_buf = [
                item for item in raw_buf
                if isinstance(item, (tuple, list)) and len(item) >= 2 and (0 <= int(item[1]) < self.action_dim)
            ]
            self.memory.clear()
            self.memory.extend(valid_buf)

        last_episode = int(checkpoint.get("episode", 0))
        print(
            f"[Checkpoint] Resumed from {checkpoint_path} "
            f"(completed_ep={last_episode}, eps={self.epsilon:.4f}, "
            f"pool={len(self.opponent_pool)}, buf={len(self.memory)})"
        )
        return last_episode + 1

    def _build_model(self) -> nn.Module:
        """Instantiate a fresh Q-network matching `self.model_type`."""
        if self.model_type == "hybrid":
            return HybridPokerQNet(
                tabular_dim=self.tabular_dim,
                action_dim=self.action_dim,
                hidden_dims=self.hidden_dims,
            )
        return ConfigurablePokerNet(
            input_dim=self.tabular_dim,
            output_dim=self.action_dim,
            hidden_dims=self.hidden_dims,
        )

    def normalize_reward(self, raw_payout: float, big_blind: float) -> float:
        """Convert raw chip payout into big-blind units with optional clipping."""
        bb = max(float(big_blind), 1e-6)
        reward_bb = float(raw_payout) / bb
        if self.reward_clip_bb is not None:
            reward_bb = max(-self.reward_clip_bb, min(self.reward_clip_bb, reward_bb))
        return reward_bb

    def update_target_network(self, tau: Optional[float] = None) -> None:
        blend = self.tau if tau is None else tau
        with torch.no_grad():
            for target_param, param in zip(self.target_agent.parameters(), self.current_agent.parameters()):
                target_param.data.mul_(1.0 - blend).add_(param.data, alpha=blend)
        self.target_agent.eval()

    def _snapshot_to_pool(self) -> None:
        snapshot = self._build_model()
        snapshot.to(self.device)
        snapshot.load_state_dict(self.current_agent.state_dict())
        snapshot.eval()
        self.opponent_pool.append(snapshot)
        print(f"[Pool Update] Added model snapshot. Total pool size: {4 + len(self.opponent_pool)}")

    def _encode_bot_state(self, bot: ChipzenDQNBot, state: Optional[GameState]) -> np.ndarray:
        return game_state_to_features(
            state,
            self.total_state_dim,
            hand_history=bot.hand_history,
            recent_k=bot.recent_k,
            opp_stats=bot.opp_stats,
            include_card_grid=self.use_card_grid,
        )

    def _sample_opponent(self) -> nn.Module:
        # add baseline rule bots to past self opponent list
        opponents = self.baseline_opponent_pool + list(self.opponent_pool)
        # if random.random() < 0.0 or len(self.opponent_pool) == 0:
        #     return self.current_agent
        return random.choice(opponents)

    def train_step(self) -> Optional[float]:
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.from_numpy(np.asarray(states, dtype=np.float32)).to(self.device, non_blocking=True)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)

        use_bf16 = (
            isinstance(self.device, torch.device)
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )

        # Compute TD targets (skip next_state forward passes completely when gamma == 0.0)
        if self.gamma > 0.0:
            next_states_t = torch.from_numpy(np.asarray(next_states, dtype=np.float32)).to(
                self.device, non_blocking=True
            )
            dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)

            self.current_agent.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                next_q_online = self.current_agent(next_states_t)
                next_actions = torch.argmax(next_q_online, dim=1, keepdim=True)
                next_q_values = self.target_agent(next_states_t).gather(1, next_actions).squeeze(1)
                target_values = rewards_t + (self.gamma * next_q_values * (1.0 - dones_t))
        else:
            target_values = rewards_t

        if self.reward_clip_bb is not None:
            target_values = torch.clamp(target_values, -self.reward_clip_bb, self.reward_clip_bb)

        self.current_agent.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            q_values = self.current_agent(states_t)
            num_actions = q_values.size(1)

            if actions_t.numel() > 0:
                bad = (actions_t < 0) | (actions_t >= num_actions)
                if bad.any():
                    bad_vals = actions_t[bad].detach().cpu().tolist()[:10]
                    raise ValueError(
                        f"Out-of-range action indices in batch: {bad_vals} "
                        f"for action_dim={num_actions}."
                    )

            # 13-action space: 0=fold, 1=check, 2=call, 3..12=raise sizes
            fold_mask = actions_t == 0
            check_mask = actions_t == 1
            call_mask = actions_t == 2
            raise_mask = actions_t >= 3

            total_n = float(states_t.size(0))
            loss = q_values.new_zeros(())

            if fold_mask.any():
                fold_preds = q_values[fold_mask, 0]
                loss = loss + (fold_mask.sum().float() / total_n) * self.criterion(
                    fold_preds, target_values[fold_mask]
                )

            if check_mask.any():
                check_preds = q_values[check_mask, 1]
                loss = loss + (check_mask.sum().float() / total_n) * self.criterion(
                    check_preds, target_values[check_mask]
                )

            if call_mask.any():
                call_preds = q_values[call_mask, 2]
                loss = loss + (call_mask.sum().float() / total_n) * self.criterion(
                    call_preds, target_values[call_mask]
                )

            if raise_mask.any():
                raise_idx = actions_t[raise_mask].unsqueeze(1)
                raise_preds = q_values[raise_mask].gather(1, raise_idx).squeeze(1)
                loss = loss + (raise_mask.sum().float() / total_n) * self.criterion(
                    raise_preds, target_values[raise_mask]
                )

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.max_grad_norm is not None and self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.current_agent.parameters(), max_norm=self.max_grad_norm)
        self.optimizer.step()

        if self.gamma > 0.0:
            self.update_target_network()

        return float(loss.item())

    def save_model(self, output_path: str = "checkpoints/poker_dqn_final.pt") -> str:
        """Save the final trained neural network and training metadata."""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        payload = {
            "model_type": self.model_type,
            "model_state_dict": self.current_agent.state_dict(),
            "state_dim": self.total_state_dim,
            "tabular_dim": self.tabular_dim,
            "card_grid_dim": self.card_grid_dim,
            "action_dim": self.action_dim,
            "hidden_dims": self.hidden_dims,
            "max_grad_norm": self.max_grad_norm,
            "reward_clip_bb": self.reward_clip_bb,
            "epsilon": self.epsilon,
            "history": self.history,
        }
        torch.save(payload, output_path)
        print(f"[Saved] Final model checkpoint written to {output_path}")
        return output_path

    def plot_progress(self, output_path: str = "checkpoints/training_progress.png") -> Optional[str]:
        """Plot rolling reward (in BB), win rate, and SmoothL1 TD loss."""
        if not self.history["episode"]:
            return None

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("[Viz] matplotlib not installed; skipping chart generation.")
            return None

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        episodes = self.history["episode"]

        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

        axes[0].plot(episodes, self.history["rolling_reward_bb"], label="Rolling Mean Reward (BB, per match)", linewidth=2)
        axes[0].plot(episodes, self.history["win_rate"], label=f"Rolling Win Rate (per match)", linestyle="--")
        axes[0].axhline(0.0, color="gray", linewidth=0.8, alpha=0.6)
        axes[0].set_ylabel("BB / Win Rate")
        axes[0].set_title("Poker Self-Play DQN Progress (Stabilized)")
        axes[0].legend(loc="upper left")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(episodes, self.history["loss"], label="Episode Mean SmoothL1 Loss", color="tab:orange")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Smooth L1 Loss")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"[Viz] Training progress chart saved to {output_path}")
        return output_path

    def run_training_loop(
        self,
        num_episodes: int = 500,            # episode is a match against one opponent
        hands_per_opponent: int = 200,      # num hands played per match
        updates_per_hand: int = 8,
        update_every_hands: int = 1,
        snapshot_interval: int = 10,         # save target network to opponent pool every X episodes
        target_update_interval: int = 100,  # target network update per X hands
        log_interval: int = 25,
        small_blind: int = 50,
        big_blind: int = 100,
        save_path: str = "checkpoints/poker_dqn_final.pt",
        plot_path: str = "checkpoints/training_progress.png",
        checkpoint_dir: str = "checkpoints",
        checkpoint_interval: int = 50,
        resume_from: Optional[str] = None,
        record_opponent_transitions: bool = True,
    ) -> nn.Module:
        """Runs the main training process across self-play episodes."""
        
        start_episode = 1
        if resume_from is not None and os.path.exists(resume_from):
            start_episode = self.load_checkpoint(resume_from)

        if start_episode > num_episodes:
            print(f"[Checkpoint] Already completed {start_episode - 1}/{num_episodes} episodes.")
            return self.current_agent

        cz_env: ChipzenPokerEnv = make_heads_up_holdem_env(
            start_stack=10000,
            small_blind=small_blind,
            big_blind=big_blind,
        )

        # Pre-seed rolling deques from restored history when resuming
        recent_rewards_bb: deque[float] = deque(
            self.history["reward_bb"][-hands_per_opponent:],
            maxlen=hands_per_opponent,
        )
        recent_wins: deque[float] = deque(
            [1.0 if r > 0 else 0.0 for r in self.history["reward_bb"][-hands_per_opponent:]],
            maxlen=hands_per_opponent,
        )
        recent_losses: deque[float] = deque(
            self.history["loss"][-hands_per_opponent:],
            maxlen=hands_per_opponent,
        )

        hands_against_current_opp = 0
        opponent_model: Optional[nn.Module] = None
        opp_bot: Optional[ChipzenBot] = None

        # Persistent tracker across hands against the same opponent
        train_bot = ChipzenDQNBot(
            model=self.current_agent,
            state_dim=self.total_state_dim,
            action_dim=self.action_dim,
            use_epsilon=True,
            epsilon=self.epsilon,
            device=self.device,
            include_card_grid=self.use_card_grid,
        )

        for episode in range(1, num_episodes + 1):
            # if opponent_model is None or opp_bot is None:# or hands_against_current_opp >= hands_per_opponent:
            opponent_model = self._sample_opponent()
            is_rule_bot = isinstance(opponent_model, ChipzenBot)

            if is_rule_bot:
                opp_rule_bot = opponent_model
                # Mirror tracker keeps opp-perspective hand_history & opp_stats accurate for rule bots
                opp_tracker_bot = ChipzenDQNBot(
                    model=self.current_agent,
                    state_dim=self.total_state_dim,
                    action_dim=self.action_dim,
                    use_epsilon=False,
                    epsilon=0.0,
                    device=self.device,
                    include_card_grid=self.use_card_grid,
                )
            else:
                opp_rule_bot = None
                opp_tracker_bot = ChipzenDQNBot(
                    model=opponent_model,
                    state_dim=self.total_state_dim,
                    action_dim=self.action_dim,
                    use_epsilon=False,
                    epsilon=0.0,
                    device=self.device,
                    include_card_grid=self.use_card_grid,
                )
            hands_against_current_opp = 0
            rolling_reward_bb = 0.0
            rolling_win_rate = 0.0
            rolling_loss = 0.0

            for hand_num in range(hands_per_opponent):
                hands_against_current_opp += 1
                train_bot.epsilon = self.epsilon

                agent_seat = random.randint(0, 1)
                opp_seat = 1 - agent_seat
                seat_trackers = {agent_seat: train_bot, opp_seat: opp_tracker_bot}

                obs, state = cz_env.reset()
                done = [False] * len(obs.get("stacks", [True, True]))
                payouts = [0] * len(done)

                hand_transitions: Dict[int, List[Tuple[np.ndarray, int, np.ndarray, float]]] = {
                    0: [],
                    1: [],
                }
                pending_state_vec: Dict[int, Optional[np.ndarray]] = {0: None, 1: None}
                pending_action_idx: Dict[int, Optional[int]] = {0: None, 1: None}
                episode_losses: List[float] = []

                while not all(done):
                    acting_seat = obs.get("action", -1)
                    if acting_seat < 0 or state is None:
                        break

                    active_tracker = seat_trackers[acting_seat]

                    # Resolve the acting seat's previous decision now that control returned to it
                    if (
                        pending_state_vec[acting_seat] is not None
                        and pending_action_idx[acting_seat] is not None
                    ):
                        next_vec = self._encode_bot_state(active_tracker, state)
                        hand_transitions[acting_seat].append(
                            (
                                pending_state_vec[acting_seat],  # type: ignore[arg-type]
                                pending_action_idx[acting_seat],  # type: ignore[arg-type]
                                next_vec,
                                0.0,
                            )
                        )
                        pending_state_vec[acting_seat] = None
                        pending_action_idx[acting_seat] = None

                    if acting_seat == agent_seat:
                        action, action_idx = train_bot.decide_with_index(state)
                        state_vec = train_bot.last_state_vec
                    elif opp_rule_bot is not None:
                        # Update opp_tracker_bot's history/stats and encode opp's perspective state
                        opp_tracker_bot._update_history_before_decision(state)
                        state_vec = self._encode_bot_state(opp_tracker_bot, state)
                        action = opp_rule_bot.decide(state)
                        action_idx = chipzen_action_to_index(action, state)
                        opp_tracker_bot._record_own_action(state, action)
                    else:
                        action, action_idx = opp_tracker_bot.decide_with_index(state)
                        state_vec = opp_tracker_bot.last_state_vec

                    obs, next_state, payouts, done = cz_env.step_action(action)
                    is_hand_done = float(all(done))

                    if state_vec is not None and action_idx is not None:
                        if is_hand_done:
                            next_vec = self._encode_bot_state(active_tracker, next_state)
                            hand_transitions[acting_seat].append(
                                (state_vec, action_idx, next_vec, 1.0)
                            )
                        else:
                            pending_state_vec[acting_seat] = state_vec
                            pending_action_idx[acting_seat] = action_idx

                    state = next_state

                # If the hand ended after an opponent action while train_bot had a pending decision,
                # close that final transition using the terminal state.
                # Close any pending transitions for both seats at hand end
                for seat in (0, 1):
                    if pending_state_vec[seat] is not None and pending_action_idx[seat] is not None:
                        next_vec = self._encode_bot_state(seat_trackers[seat], state)
                        hand_transitions[seat].append(
                            (
                                pending_state_vec[seat],  # type: ignore[arg-type]
                                pending_action_idx[seat],  # type: ignore[arg-type]
                                next_vec,
                                1.0,
                            )
                        )

                # Commit transitions for train_bot's seat
                agent_payout = payouts[agent_seat] if agent_seat < len(payouts) else 0.0
                agent_reward_bb = self.normalize_reward(agent_payout, big_blind)
                for s_vec, a_idx, n_vec, done_flag in hand_transitions[agent_seat]:
                    self.memory.append((s_vec, a_idx, agent_reward_bb, n_vec, done_flag))

                # Commit transitions for opp_bot's seat
                if record_opponent_transitions:
                    opp_payout = payouts[opp_seat] if opp_seat < len(payouts) else 0.0
                    opp_reward_bb = self.normalize_reward(opp_payout, big_blind)
                    for s_vec, a_idx, n_vec, done_flag in hand_transitions[opp_seat]:
                        self.memory.append((s_vec, a_idx, opp_reward_bb, n_vec, done_flag))

                # train model
                if hand_num % update_every_hands == 0:
                    for _ in range(updates_per_hand):
                        loss_val = self.train_step()
                        if loss_val is not None:
                            episode_losses.append(loss_val)

                mean_ep_loss = float(np.mean(episode_losses)) if episode_losses else 0.0
                recent_rewards_bb.append(agent_reward_bb)
                recent_wins.append(1.0 if agent_reward_bb > 0 else 0.0)
                if episode_losses:
                    recent_losses.append(mean_ep_loss)

                rolling_reward_bb = float(np.mean(recent_rewards_bb))
                rolling_win_rate = float(np.mean(recent_wins))
                rolling_loss = float(np.mean(recent_losses)) if recent_losses else 0.0

                self.history["episode"].append(float(episode))
                self.history["reward_bb"].append(agent_reward_bb)
                self.history["rolling_reward_bb"].append(rolling_reward_bb)
                self.history["win_rate"].append(rolling_win_rate)
                self.history["loss"].append(rolling_loss)
                self.history["epsilon"].append(self.epsilon)

                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

                if 0 in cz_env.dealer.stacks:
                    cz_env.env.reset(reset_stacks=True)

                if episode % target_update_interval == 0:
                    self.update_target_network()

            if episode % snapshot_interval == 0:
                self._snapshot_to_pool()

            if checkpoint_interval > 0 and episode % checkpoint_interval == 0:
                ep_ckpt_path = os.path.join(checkpoint_dir, f"poker_dqn_ep_{episode:05d}.pt")
                latest_ckpt_path = os.path.join(checkpoint_dir, "poker_dqn_latest.pt")
                self.save_checkpoint(ep_ckpt_path, episode=episode, include_replay_buffer=False)
                self.save_checkpoint(latest_ckpt_path, episode=episode, include_replay_buffer=True)

            print(
                f"[Ep {episode:4d}/{num_episodes}] "
                f"opp_hand={hands_against_current_opp:3d}/{hands_per_opponent} | "
                f"roll_reward={rolling_reward_bb:+6.2f}BB | "
                f"win_rate={rolling_win_rate:4.2f} | "
                f"loss={rolling_loss:7.3f} | "
                f"eps={self.epsilon:.3f} | "
                f"buf={len(self.memory)}"
            )

        self.save_checkpoint(save_path, episode=num_episodes, include_replay_buffer=False)
        self.plot_progress(plot_path)
        return self.current_agent


if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    import time
    start_time = time.perf_counter()

    # Hyper Params
    num_episodes=1000
    # num_episodes=5
    hands_per_opponent = 500
    model_type = "hybrid"
    state_dim = INPUT_DIM # num input features
    action_dim = ACTION_DIM
    hidden_dims = HIDDEN_DIMS
    pool_size = 8
    updates_per_hand = 4

    ckpt_interval = 25
    ckpt_path = "/home/john/projects/poker_ai/ai-poker/checkpoints/poker_dqn_ep_00050.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = "cpu"

    trainer = PokerSelfPlayTrainer(
        state_dim=state_dim, 
        action_dim=action_dim, 
        hidden_dims=hidden_dims, 
        model_type=model_type,
        max_grad_norm=10.0, 
        reward_clip_bb=100.0,
        pool_size=pool_size,
        device=device
    )
    trainer.run_training_loop(
        num_episodes=num_episodes,
        hands_per_opponent=hands_per_opponent,
        snapshot_interval=10,
        log_interval=100,
        checkpoint_interval=ckpt_interval,
        # resume_from=ckpt_path,
        updates_per_hand=updates_per_hand
    )

    end_time = time.perf_counter()
    elapsed = end_time - start_time

    print(f"Elapsed time: {elapsed:.4f} seconds")