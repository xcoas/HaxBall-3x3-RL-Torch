from pathlib import Path
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal
from brains.NeuralBrain import NeuralBrain
from brains.RandomBrain import RandomBrain
from brains.MoveAtBallBrain import MoveAtBallBrain
from brains.BrainWithGoalie import BrainWithGoalie
from HaxDataclass import HaxTrainConfig

class HexTrainer:
    def __init__(
            self, models, optimizers, loss_fn,
            device, environment, critic_optimizers=None,
            batch_size=256, config: HaxTrainConfig = None,
            rollout_steps=4096
        ):
        self.models = models
        self.optimizers = optimizers
        if len(self.optimizers) != len(self.models):
            raise ValueError("optimizers must have the same length as models")
        if critic_optimizers is not None and len(critic_optimizers) != len(self.models):
            raise ValueError("critic_optimizers must have the same length as models")
        if batch_size <= 0 or rollout_steps <= 0:
            raise ValueError("batch_size and rollout_steps must be positive")
        self.critic_optimizers = critic_optimizers
        self.loss_fn = loss_fn
        self.device = device
        self.env = environment
        self.steps_to_update = rollout_steps
        self.batch_size = batch_size
        self.current_steps = 0
        self.config = config if config is not None else HaxTrainConfig()
        self.init_replay_buffers()

        self.prev_blue, self.prev_red = 0, 0

        self.model_by_slot = {
            (self._team_name(model, idx), self._player_index(model, idx)): (idx, model)
            for idx, model in enumerate(self.models)
        }

        if self.config.ckpt_dir and self.config.init_mode == "finetune":
            self.load_models_from_checkpoint(self.config.ckpt_dir)

    def _slot_id(self, model, i):
        return self._player_index(model, i) + (3 if self._team_name(model, i) == "red" else 0)

    def load_models_from_checkpoint(self, dir=None):
        if dir is None:
            return
        base_dir = Path(dir)
        epoch = base_dir.name.split("_")[-1]
        for i, model in enumerate(self.models):
            slot_id = self._slot_id(model, i)
            model_path = base_dir / f"model{epoch}_{slot_id}.pt"
            critic_path = base_dir / f"model{epoch}_critic_{slot_id}.pt"
            if model_path.exists():
                self._network(model).load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"Loaded model {i} from {model_path}")
            else:
                print(f"Model path {model_path} does not exist. Skipping loading for model {i}.")

            critic = getattr(model, "critic", None)
            if critic is not None:
                critic_path = base_dir / f"model{epoch}_critic_{slot_id}.pt"
                if critic_path.exists():
                    critic.load_state_dict(torch.load(critic_path, map_location=self.device))
                    print(f"Loaded critic {i} from {critic_path}")
                else:
                    print(f"Critic path {critic_path} does not exist. Skipping loading for critic {i}.")

    def init_replay_buffers(self):
        self.replay_buffers = {
            f'{team}_{index}':
                {
                    "state": [],
                    "action": [],
                    "reward": [],
                    "done": [],
                    "next_state": [],
                    "terminated": [],
                }
            for team, index in self.config.trainable_slots
        }
        self.last_blue_obs = None
        self.last_red_obs = None

    @staticmethod
    def _team_name(model, model_index):
        team_name = getattr(model, "team_name", None)
        if team_name in ("blue", "red"):
            return team_name
        return "blue" if model_index < 3 else "red"

    @staticmethod
    def _player_index(model, model_index):
        player_index = getattr(model, "bot_body_index", model_index % 3)
        if not 0 <= player_index < 3:
            raise ValueError(f"Invalid player index for model {model_index}: {player_index}")
        return player_index

    @staticmethod
    def _network(model):
        network = getattr(model, "model", model)
        if not isinstance(network, nn.Module):
            raise TypeError("Each trainer model must be a torch.nn.Module or wrap one in .model")
        return network

    @staticmethod
    def _validate_epsilon(epsilons):
        for epsilon in epsilons:
            if not 0.0 <= epsilon <= 1.0:
                raise ValueError("epsilon must be between 0 and 1")

    def _model_epsilon(self, model, fallback_epsilon: float) -> float:
        eps = getattr(model, "epsilon", fallback_epsilon)
        self._validate_epsilon([eps])
        return eps

    def reset_episode(self):
        blue_obs, red_obs, _ = self.env.reset()
        self.last_blue_obs = blue_obs
        self.last_red_obs = red_obs
        return blue_obs, red_obs

    def _select_actions(self, blue_obs, red_obs, epsilons):
        self._validate_epsilon(epsilons)
        env_actions = [(0.0, 0.0, 0.0) for _ in range(6)]
        stored_actions = [(0.0, 0.0, 0.0) for _ in range(6)]

        for team_name, player_index in self.config.game_all_positions:
            i, model = self.model_by_slot.get((team_name, player_index), (None, None))
            team_modes = self.config.bots_modes.get(team_name, [])
            model_type = team_modes[player_index] if player_index < len(team_modes) else "off"
            if model_type != 'ppo':
                match model_type:
                    case 'random':
                        action = RandomBrain(bot_body_index=player_index, team_name=team_name, hax_env=self.env).move()
                    case 'ball':
                        action = MoveAtBallBrain(bot_body_index=player_index, team_name=team_name, hax_env=self.env).move()
                    case 'goalie':
                        action = BrainWithGoalie(bot_body_index=player_index, team_name=team_name, hax_env=self.env).move()
                    case 'off':
                        continue
                    case _:
                        raise ValueError(f"Unknown model type '{model_type}' for {team_name} player {player_index}")
                action_index = player_index if team_name == "blue" else player_index + 3
                env_actions[action_index] = action
                stored_actions[action_index] = action
                continue

            if model is None:
                continue

            observation = blue_obs if team_name == "blue" else red_obs
            state = torch.as_tensor(
                observation[player_index], dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            net = self._network(model)
            net.eval()
            with torch.no_grad():
                output = net(state)
                mean = output[..., :2]
                eps = epsilons[i] if i < len(epsilons) else epsilons[-1]
                std = max(eps, 1e-4)
                kick_probability = torch.sigmoid(output[..., 2])
                kick_probability = (
                    (1.0 - eps) * kick_probability + eps * 0.5
                ).clamp(1e-6, 1.0 - 1e-6)

                a = Normal(mean, std).sample().clamp(-1.0, 1.0)
                kick = Bernoulli(probs=kick_probability).sample()

            action_index = player_index if team_name == "blue" else player_index + 3
            kick_val = float(kick[0].cpu())
            sign = -1.0 if team_name == "red" else 1.0
            ax_val = float(a[0, 0].cpu())
            ay_val = float(a[0, 1].cpu())
            env_actions[action_index] = (
                sign * ax_val,
                ay_val,
                kick_val,
            )
            stored_actions[action_index] = (
                ax_val,
                ay_val,
                kick_val,
            )

        return env_actions, stored_actions

    @staticmethod
    def _get_reward(reward, team_name, player_index, action_index, flip_red_sign=True):
        if isinstance(reward, dict):
            value = reward.get((team_name, player_index), reward.get(player_index, 0.0))
        elif isinstance(reward, (list, tuple)):
            reward_index = action_index if len(reward) >= 6 else player_index
            value = reward[reward_index]
        else:
            value = reward

        value = float(value)
        if flip_red_sign and team_name == "red":
            return -value
        return value

    def play_game(self, actions):
        env_actions, stored_actions = actions
        if self.last_blue_obs is None or self.last_red_obs is None:
            self.reset_episode()

        blue_obs, red_obs, reward, terminated, truncated, info = self.env.step(env_actions)
        done = bool(terminated or truncated)

        for team_name, player_index in self.config.trainable_slots:
            observation = self.last_blue_obs if team_name == "blue" else self.last_red_obs
            next_observation = blue_obs if team_name == "blue" else red_obs
            action_index = player_index if team_name == "blue" else player_index + 3

            buffer = self.replay_buffers.get(f'{team_name}_{player_index}')
            if buffer is None:
                continue

            buffer["state"].append(observation[player_index])
            buffer["action"].append(stored_actions[action_index])
            buffer["reward"].append(
                self._get_reward(reward, team_name, player_index, action_index, flip_red_sign=False)
            )
            buffer["done"].append(done)
            buffer["next_state"].append(next_observation[player_index])
            buffer["terminated"].append(bool(terminated))

        self.last_blue_obs = blue_obs
        self.last_red_obs = red_obs
        self.current_steps += 1
        return blue_obs, red_obs, reward, terminated, truncated, info

    def _policy_log_prob(self, model, states, actions, epsilon):
        std = max(float(epsilon), 1e-4)
        output = self._network(model)(states)
        mean = output[..., :2]
        a = actions[..., :2].clamp(-1.0, 1.0)
        movement_log_prob = Normal(mean, std).log_prob(a).sum(dim=-1)

        kick_probability = torch.sigmoid(output[..., 2])
        kick_probability = (
            (1.0 - epsilon) * kick_probability + epsilon * 0.5
        ).clamp(1e-6, 1.0 - 1e-6)
        kick_log_prob = Bernoulli(probs=kick_probability).log_prob(actions[..., 2])
        return movement_log_prob + kick_log_prob

    @staticmethod
    def _compute_gae(rewards, values, next_values, terminated, dones, gamma, gae_lambda):
        advantages = torch.zeros_like(values)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            not_terminated = 1.0 - float(terminated[t])
            not_done = 1.0 - float(dones[t])
            delta = rewards[t] + gamma * next_values[t] * not_terminated - values[t]
            gae = delta + gamma * gae_lambda * not_done * gae
            advantages[t] = gae
        return advantages

    def update_models(self, gamma=0.99, epsilons=None, update_epochs=10, clip_eps=0.2, entropy_coef=0.01, gae_lambda=0.95):
        if epsilons is None:
            epsilons = [0.1] * len(self.models)
        self._validate_epsilon(epsilons)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")

        blue_delta = self.env.blue_score - self.prev_blue
        red_delta = self.env.red_score - self.prev_red
        self.prev_blue, self.prev_red = self.env.blue_score, self.env.red_score

        for team_name, player_index in self.config.trainable_slots:
            key = f"{team_name}_{player_index}"
            buffer = self.replay_buffers.get(key)
            slot = self.model_by_slot.get((team_name, player_index))
            if not buffer or not buffer["state"] or slot is None:
                continue

            states = torch.as_tensor(
                buffer["state"], dtype=torch.float32, device=self.device
            )
            next_states = torch.as_tensor(
                buffer["next_state"], dtype=torch.float32, device=self.device
            )
            actions = torch.as_tensor(
                buffer["action"], dtype=torch.float32, device=self.device
            )

            i, model = slot
            net = self._network(model)
            critic = model.critic
            optimizer = self.optimizers[i]
            critic_opt = self.critic_optimizers[i]

            net.eval()
            critic.eval()
            with torch.no_grad():
                old_log_probs = self._policy_log_prob(model, states, actions, epsilons[i])
                values = critic(states).squeeze(-1)
                next_values = critic(next_states).squeeze(-1)
                advantages = self._compute_gae(
                    buffer["reward"], values, next_values,
                    buffer["terminated"], buffer["done"], gamma, gae_lambda
                )
                returns = advantages + values

                if advantages.numel() > 1:
                    adv_std = advantages.std(unbiased=False)
                    if adv_std > 1e-8:
                        advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)

            n_samples = states.size(0)
            effective_batch = min(self.batch_size, n_samples)
            policy_losses = []
            critic_losses = []

            for _ in range(update_epochs):
                perm = torch.randperm(n_samples, device=self.device)
                for start in range(0, n_samples, effective_batch):
                    idx = perm[start : start + effective_batch]
                    b_states = states[idx]
                    b_actions = actions[idx]
                    b_returns = returns[idx]
                    b_adv = advantages[idx]
                    b_old_log_prob = old_log_probs[idx]

                    net.train()
                    epsilon = epsilons[i]
                    new_log_prob = self._policy_log_prob(model, b_states, b_actions, epsilon)
                    ratio = (new_log_prob - b_old_log_prob).clamp(-20.0, 20.0).exp()
                    surr1 = ratio * b_adv
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * b_adv

                    std = max(epsilon, 1e-4)
                    out = net(b_states)
                    mean = out[..., :2]
                    move_entropy = Normal(mean, std).entropy().sum(dim=-1)

                    kick_prob = torch.sigmoid(out[..., 2])
                    kick_prob = ((1.0 - epsilon) * kick_prob + epsilon * 0.5).clamp(1e-6, 1.0 - 1e-6)
                    kick_entropy = Bernoulli(probs=kick_prob).entropy()

                    entropy = (move_entropy + kick_entropy).mean()

                    policy_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy

                    optimizer.zero_grad()
                    policy_loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                    optimizer.step()
                    policy_losses.append(policy_loss.item())

                    critic.train()
                    critic_values = critic(b_states).squeeze(-1)
                    critic_loss = self.loss_fn(critic_values, b_returns)

                    critic_opt.zero_grad()
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
                    critic_opt.step()
                    critic_losses.append(critic_loss.item())

            dist = torch.hypot(states[:, 0] * 1200, states[:, 1] * 800).mean().item()
            mean_policy_loss = sum(policy_losses) / len(policy_losses) if policy_losses else 0.0
            mean_critic_loss = sum(critic_losses) / len(critic_losses) if critic_losses else 0.0

            team_goals = blue_delta if team_name == "blue" else red_delta
            team_conceded = red_delta if team_name == "blue" else blue_delta

            print(
                f"{team_name} player {player_index}: "
                f"goals={team_goals}, "
                f"conceded={team_conceded}, "
                f"mean_distance={dist:.0f}px, "
                f"reward_sum={sum(buffer['reward']):.3f}, "
                f"policy_loss={mean_policy_loss:.6f}, "
                f"critic_loss={mean_critic_loss:.6f}"
            )

            for values_list in buffer.values():
                values_list.clear()

    def save_models(self, directory, prefix="model", checkpoint_directory=None):
        base_dir = Path(directory)
        target_dir = base_dir / checkpoint_directory if checkpoint_directory else base_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        for i, model in enumerate(self.models):
            slot_id = self._slot_id(model, i)
            model_path = target_dir / f"{prefix}_{slot_id}.pt"
            torch.save(self._network(model).state_dict(), model_path)
            print(f"Saved model {i} to {model_path}")

            critic = getattr(model, "critic", None)
            if critic is not None:
                critic_path = target_dir / f"{prefix}_critic_{slot_id}.pt"
                torch.save(critic.state_dict(), critic_path)
                print(f"Saved critic {i} to {critic_path}")

    def train_epoch(self, epsilons, gamma=0.99):
        if self.last_blue_obs is None or self.last_red_obs is None:
            self.reset_episode()

        for _ in range(self.steps_to_update):
            actions = self._select_actions(self.last_blue_obs, self.last_red_obs, epsilons)
            _, _, _, terminated, truncated, _ = self.play_game(actions)
            done = bool(terminated or truncated)
            if done:
                self.reset_episode()

        self.update_models(gamma=gamma, epsilons=epsilons)

    def train(self, epochs, epsilons=None, gamma=0.99, phase=1):
        if epsilons is None:
            epsilons = [0.1] * len(self.models)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")

        blue_obs, red_obs = self.reset_episode()

        for epoch in range(epochs):
            epsilons = [self._model_epsilon(m, 0.1) for m in self.models]
            self.current_steps = 0
            while self.current_steps < self.steps_to_update:
                actions = self._select_actions(blue_obs, red_obs, epsilons)
                blue_obs, red_obs, _, terminated, truncated, _ = self.play_game(actions)

                if terminated or truncated:
                    blue_obs, red_obs = self.reset_episode()

            self.update_models(gamma=gamma, epsilons=epsilons)
            for team_name, player_index in self.config.trainable_slots:
                slot = self.model_by_slot.get((team_name, player_index))
                if slot is not None and hasattr(slot[1], "update_epsilon"):
                    slot[1].update_epsilon()
            next_epsilons = [self._model_epsilon(m, 0.1) for m in self.models]
            print(f"Completed epoch {epoch+1} with {self.current_steps} steps and updated models. new epsilons: {next_epsilons}")

            if epoch % 50 == 0 or epoch == epochs - 1:
                self.save_models(f"checkpoints/phase_{phase}", prefix=f"model{epoch+1}", checkpoint_directory=f"epoch_{epoch+1}")