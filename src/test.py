from pathlib import Path
from typing import Dict, List, Tuple
import argparse
import torch

from HaxDataclass import HaxTrainConfig
from brains.NeuralBrain import NeuralBrain
from environment.HaxballEnv import HaxEnv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_slot_model(phase: int, epoch: int, slot: int, team_name: str, env: HaxEnv) -> NeuralBrain:
    ckpt_dir = PROJECT_ROOT / "checkpoints" / f"phase_{phase}" / f"epoch_{epoch}"
    actor_path = ckpt_dir / f"model{epoch}_{slot}.pt"
    critic_path = ckpt_dir / f"model{epoch}_critic_{slot}.pt"

    if not actor_path.exists():
        raise FileNotFoundError(f"Brak checkpointu: {actor_path}")

    return NeuralBrain(
        bot_body_index=slot % 3,
        team_name=team_name,
        hax_env=env,
        model_path=str(actor_path),
        critic_path=str(critic_path) if critic_path.exists() else None,
    )


def build_eval_env() -> HaxEnv:
    config = HaxTrainConfig(
        bots_modes={
            "blue": ["ppo", "off", "off"],
            "red": ["ppo", "off", "off"],
        },
        trainable_slots=[],
        init_mode="scratch",
        ckpt_dir=None,
        reset_critic=True,
        lr_actor=3e-4,
        lr_critic=1e-3,
        random_positions=True,
        random_positions_spread=0.4,
    )
    env = HaxEnv(action_repeat=10, config=config, render_mode=None)
    env.approach_scale = 0.1
    return env


def select_action(brain: NeuralBrain, obs: List[float], eps: float = 0.0) -> Tuple[float, float, float]:
    if obs is None:
        return (0.0, 0.0, 0.0)
    with torch.no_grad():
        state = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        # Dostosuj jeśli NeuralBrain ma inną nazwę metody inferencji (np. act / forward)
        if hasattr(brain, "select_action"):
            action = brain.select_action(state, eps=eps)
        elif hasattr(brain, "predict"):
            action = brain.predict(state)
        else:
            out = brain.model(state)
            if isinstance(out, (tuple, list)):
                out = out[0]
            action = out.squeeze(0).cpu().numpy().tolist()

    if isinstance(action, torch.Tensor):
        action = action.squeeze(0).cpu().numpy().tolist()

    mx = max(-1.0, min(1.0, float(action[0])))
    my = max(-1.0, min(1.0, float(action[1])))
    kick = max(0.0, min(1.0, float(action[2]))) if len(action) > 2 else 0.0
    return (mx, my, kick)


def run_matchup(
    label: str,
    phase: int,
    epoch: int,
    blue_slot: int,
    red_slot: int,
    episodes: int = 30,
    eps: float = 0.0,
) -> Dict[str, float]:
    env = build_eval_env()
    blue_brain = load_slot_model(phase, epoch, blue_slot, team_name="blue", env=env)
    red_brain = load_slot_model(phase, epoch, red_slot, team_name="red", env=env)

    blue_goals = 0
    red_goals = 0
    blue_own_goals = 0
    red_own_goals = 0
    blue_reward_sum = 0.0
    red_reward_sum = 0.0

    for _ in range(episodes):
        obs_blue, obs_red, _ = env.reset()
        prev_b, prev_r = env.blue_score, env.red_score
        done = False
        steps = 0

        while not done and steps < env.max_game_len:
            a_b0 = select_action(blue_brain, obs_blue[0], eps=eps)
            a_r0 = select_action(red_brain, obs_red[0], eps=eps)

            actions = [
                a_b0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                a_r0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
            ]
            obs_blue, obs_red, rewards, terminated, truncated, _ = env.step(actions)
            blue_reward_sum += float(rewards[0])
            red_reward_sum += float(rewards[3])
            steps += 1
            done = bool(terminated or truncated)

        # W HaxEnv: piłka po stronie red (< goal_offset) daje red_score += 1;
        # piłka po stronie blue (> game_width - goal_offset) daje blue_score += 1.
        db = env.blue_score - prev_b
        dr = env.red_score - prev_r
        blue_goals += db
        red_goals += dr

        # Jeśli chcesz sprawdzić samobóje po stronie trenera, podepnij tu własny licznik
        # z HexTrainer; na poziomie samego HaxEnv rozróżniamy tylko bramki stron.
        _ = (blue_own_goals, red_own_goals)

    diff_blue = blue_goals - red_goals
    print(
        f"[{label}] B(slot {blue_slot}) vs R(slot {red_slot}) @ ep {epoch} | "
        f"B_goals={blue_goals} R_goals={red_goals} diff(B-R)={diff_blue:+d} | "
        f"B_rew={blue_reward_sum:.2f} R_rew={red_reward_sum:.2f}"
    )
    return {
        "blue_goals": blue_goals,
        "red_goals": red_goals,
        "diff_blue": diff_blue,
        "blue_rew": blue_reward_sum,
        "red_rew": red_reward_sum,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, default=2)
    parser.add_argument("--epoch", type=int, default=1170)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--eps", type=float, default=0.0)
    args = parser.parse_args()

    pairs = [(0, 3), (0, 4), (0, 5), (1, 4), (2, 5)]

    print("=== TEST 1: NORMALNIE (B=slot_a, R=slot_b) ===")
    normal_res = []
    for a, b in pairs:
        r = run_matchup("NORM", args.phase, args.epoch, a, b, episodes=args.episodes, eps=args.eps)
        normal_res.append(r)

    print("\n=== TEST 2: ZAMIANA STRON (B=slot_b, R=slot_a) ===")
    swap_res = []
    for a, b in pairs:
        r = run_matchup("SWAP", args.phase, args.epoch, b, a, episodes=args.episodes, eps=args.eps)
        swap_res.append(r)

    norm_b = sum(x["blue_goals"] for x in normal_res)
    norm_r = sum(x["red_goals"] for x in normal_res)
    swap_b = sum(x["blue_goals"] for x in swap_res)
    swap_r = sum(x["red_goals"] for x in swap_res)

    print("\n=== PODSUMOWANIE SYMETRII ===")
    print(f"NORM: total B={norm_b}, total R={norm_r}, diff(B-R)={norm_b - norm_r:+d}")
    print(f"SWAP: total B={swap_b}, total R={swap_r}, diff(B-R)={swap_b - swap_r:+d}")
    print("Interpretacja: jeśli w SWAP wynik się odwraca (teraz wygrywa dawny R), kod stron jest OK, a winne są wagi/liga.")
    print("Jeśli w OBU testach dominuje B (niezależnie od modelu), szukamy błędu w obs/akcjach/nagrodzie dla R.")


if __name__ == "__main__":
    main()