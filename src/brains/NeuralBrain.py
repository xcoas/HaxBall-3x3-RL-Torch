import torch.nn as nn
import torch

class HaxBrain(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, bound_movement: bool = True):
        super(HaxBrain, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.bound_movement = bound_movement

    def forward(self, x):
        out = self.fc1(x)
        out = self.tanh(out)
        out = self.fc2(out)
        if self.bound_movement:
            move = torch.tanh(out[..., :2])
            kick = out[..., 2:]
            return torch.cat([move, kick], dim=-1)
        return out

class NeuralBrain:
    def __init__(self, bot_body_index, team_name, hax_env, model_path=None, critic_path=None):
        self.env = hax_env
        self.bot_body_index = bot_body_index
        self.team_name = team_name
        slot = self.env.haxphysics.bodies.get(self.team_name, [None] * 3)[self.bot_body_index]
        self.body = slot[0] if slot is not None else None
        self.ball_body = self.env.haxphysics.bodies['ball']
        self.epsilon = 0.5
        self.min_epsilon = 0.1
        self.epsilon_decay = 0.997
        if model_path:
            self.model = HaxBrain(input_size=38, hidden_size=128, output_size=3)
            self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        else:
            self.model = HaxBrain(input_size=38, hidden_size=128, output_size=3)

        if critic_path:
            self.critic = HaxBrain(input_size=38, hidden_size=128, output_size=1, bound_movement=False)
            self.critic.load_state_dict(torch.load(critic_path, map_location="cpu"))
        else:
            self.critic = HaxBrain(input_size=38, hidden_size=128, output_size=1, bound_movement=False)

    def update_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def move(self, deadzone=0.0, noise=0.05):
        observation = self.env.get_observation(self.team_name, self.bot_body_index)
        device = next(self.model.parameters()).device
        input_tensor = torch.as_tensor(
            observation, dtype=torch.float32, device=device
        ).unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            output = self.model(input_tensor)
            movement = output[0, :2]

        if noise > 0:
            noise_x, noise_y = torch.randn(2, device=output.device).mul(noise).tolist()
        else:
            noise_x = 0.0
            noise_y = 0.0

        action_x = max(-1.0, min(1.0, movement[0].item() + noise_x))
        action_y = max(-1.0, min(1.0, movement[1].item() + noise_y))
        kick = 1.0 if torch.sigmoid(output[0, 2]).item() > 0.7 else 0.0

        return action_x, action_y, kick