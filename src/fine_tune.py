from environment.HaxballEnv import HaxEnv
from brains.NeuralBrain import NeuralBrain
from environment.HexTrainer import HexTrainer
import torch
import torch.nn as nn
from torch.optim import Adam

models_path = [
    "checkpoints/model_0.pt",
    "checkpoints/model_1.pt",
    "checkpoints/model_2.pt",
    "checkpoints/model_3.pt",
    "checkpoints/model_4.pt",
    "checkpoints/model_5.pt"
]

env = HaxEnv(action_repeat=20)

blue_brains = [NeuralBrain(bot_body_index=i, team_name='blue', hax_env=env, model_path=models_path[i]) for i in range(3)]
red_brains = [NeuralBrain(bot_body_index=i, team_name='red', hax_env=env, model_path=models_path[i + 3]) for i in range(3)]
models = blue_brains + red_brains

loss_fn = nn.MSELoss()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for model in models:
    model.model.to(device)
optimizers = [Adam(model.model.parameters(), lr=0.001) for model in models]
trainer = HexTrainer(models=models, optimizers=optimizers, loss_fn=loss_fn, device=device, environment=env)

trainer.train(epochs=50)
trainer.save_models("checkpoints", prefix="fine_tuned")