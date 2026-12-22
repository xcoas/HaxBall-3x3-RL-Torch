import torch.nn as nn
import torch
import torch.nn.functional as F

class HaxBrain(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(HaxBrain, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out

class NeuralBrain:
    def __init__(self, bot_body_index, team_name, hax_env):
        self.env = hax_env
        self.bot_body_index = bot_body_index
        self.team_name = team_name
        self.body = self.env.haxphysics.bodies[self.team_name][self.bot_body_index][0]
        self.ball_body = self.env.haxphysics.bodies['ball']
        self.model = HaxBrain(input_size=4, hidden_size=16, output_size=3)

    def move(self, deadzone=0.0, noise=0.05):
        x1, y1 = self.body.position
        x2, y2 = self.ball_body.position

        # Prepare input for the neural network
        input_tensor = torch.tensor([x1, y1, x2, y2], dtype=torch.float32).unsqueeze(0)
        
        # Get the output from the neural network
        output = self.model(input_tensor)
        
        action_x = output[0][0].item()
        action_y = output[0][1].item()
        kick = F.sigmoid(output[0][2]).item()

        return action_x, action_y, kick