import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pygame as pg

from brains.NeuralBrain import NeuralBrain
from environment.HaxballEnv import HaxEnv
from HaxDataclass import HaxTrainConfig
from helpers import get_brains_list, initiate_brains_lists

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OPPONENT_MAP = {
    "1": "random",
    "2": "move_at_ball",
    "3": "goalie",
    "4": "neural",
}


@dataclass
class EvalOptions:
    mode: str  # "blue" | "red" | "both"
    epoch_name: str
    num_blue: int = 3
    num_red: int = 3
    opponent_type: Optional[str] = None
    num_opponents: int = 3
    random_positions: bool = False
    random_positions_spread: float = 1.0  # Spread factor for random positions (0.0 to 1.0)
    which_phase: str = "1"  # "1" or "2"



def resolve_ckpt_dir(raw_path: str, project_root: Path, phase: str) -> Path:
    candidate = Path(raw_path.strip()).expanduser()
    if candidate.is_absolute():
        ckpt_dir = candidate
    elif candidate.parts and candidate.parts[0] == "checkpoints":
        ckpt_dir = project_root / f"phase_{phase}" / candidate
    else:
        ckpt_dir = project_root / "checkpoints" / f"phase_{phase}" / candidate 
    return ckpt_dir.resolve()


def extract_epoch_num(ckpt_dir: Path) -> str:
    for part in reversed(ckpt_dir.name.split("_")):
        if part.isdigit():
            return part
    return ckpt_dir.name.split("_")[-1]


def prompt_count(label: str, min_val: int = 0, max_val: int = 3) -> int:
    val = int(input(f"{label} ({min_val}-{max_val}): ").strip())
    if not (min_val <= val <= max_val):
        raise ValueError(f"Count must be between {min_val} and {max_val}.")
    return val


def prompt_options() -> EvalOptions:
    side_choice = input("Choose side of neural brain: (1) Blue, (2) Red, (3) Both: ").strip()
    model_path = input("Enter the path to the trained model directory (e.g., epoch_1): ").strip()
    which_phase = input("Which phase of training? (1 or 2): ").strip()
    random_positions_input = input("Randomize player positions? (y/n): ").strip().lower()
    random_positions = random_positions_input == "y"

    if random_positions:
        raw_spread = input("Enter random position spread (0.0 to 1.0, default 1.0): ").strip()
        spread = float(raw_spread) if raw_spread else 1.0
        if not (0.0 <= spread <= 1.0):
            raise ValueError("Random position spread must be between 0.0 and 1.0.")
    else:
        spread = 1.0

    if float(spread) < 0.0 or float(spread) > 1.0:
            raise ValueError("Random position spread must be between 0.0 and 1.0.")

    epoch_name = Path(model_path).name

    if side_choice == "3":
        num_blue = prompt_count("How many neural brains for BLUE?", min_val=0, max_val=3)
        num_red = prompt_count("How many neural brains for RED?", min_val=0, max_val=3)
        if num_blue == 0 and num_red == 0:
            raise ValueError("At least one side must have more than 0 neural brains.")
        return EvalOptions(
            mode="both",
            epoch_name=epoch_name,
            num_blue=num_blue,
            num_red=num_red,
            random_positions=random_positions,
            random_positions_spread=spread,
            which_phase=which_phase,
        )

    if side_choice not in {"1", "2"}:
        raise ValueError("Invalid side choice. Use 1, 2, or 3.")

    mode = "blue" if side_choice == "1" else "red"
    opp_choice = input(
        "Opponent: (1) Random, (2) Move at Ball, (3) Goalie, (4) Neural (new): "
    ).strip()
    if opp_choice not in OPPONENT_MAP:
        raise ValueError("Invalid opponent brain choice.")

    num_neural = prompt_count("How many neural brains?", min_val=0, max_val=3)
    num_opponents = prompt_count("How many opponent brains?", min_val=0, max_val=3)

    return EvalOptions(
        mode=mode,
        epoch_name=epoch_name,
        num_blue=num_neural if mode == "blue" else 0,
        num_red=num_neural if mode == "red" else 0,
        opponent_type=OPPONENT_MAP[opp_choice],
        random_positions=random_positions,
        random_positions_spread=spread,
        num_opponents=num_opponents,
        which_phase=which_phase
    )


def discover_checkpoints_by_side(
    ckpt_dir: Path, epoch_num: str
) -> Dict[str, List[Tuple[int, Path, Optional[Path]]]]:
    """Return available (slot_idx, model_path, critic_path) tuples for 'blue' and 'red'."""
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    pattern = re.compile(rf"^model{re.escape(epoch_num)}_(\d+)\.pt$")
    found: List[Tuple[int, Path]] = []

    for path in sorted(ckpt_dir.glob("*.pt")):
        match = pattern.match(path.name)
        if match:
            found.append((int(match.group(1)), path))

    if not found:
        raise FileNotFoundError(
            f"No model{epoch_num}_<idx>.pt files found in {ckpt_dir}. "
            f"Found .pt files: {[p.name for p in sorted(ckpt_dir.glob('*.pt'))]}"
        )

    grouped: Dict[str, List[Tuple[int, Path, Optional[Path]]]] = {"blue": [], "red": []}
    for slot_idx, model_path in found:
        side = "blue" if slot_idx < 3 else "red"
        critic_candidate = ckpt_dir / f"model{epoch_num}_critic_{slot_idx}.pt"
        critic_path = critic_candidate if critic_candidate.exists() else None
        grouped[side].append((slot_idx, model_path, critic_path))

    return grouped


def sample_side_checkpoints(
    available: List[Tuple[int, Path, Optional[Path]]],
    count: int,
    side: str,
) -> List[Tuple[int, Path, Optional[Path]]]:
    if count == 0:
        print(f"[{side}] Sampled checkpoints: []")
        return []
    if count > len(available):
        names = [p.name for _, p, _ in available]
        raise ValueError(
            f"Requested {count} brains for '{side}', but only {len(available)} are available: {names}"
        )
    chosen = random.sample(available, k=count)
    print(f"[{side}] Sampled checkpoints: {[p.name for _, p, _ in chosen]}")
    return chosen


def build_config(opts: EvalOptions, ckpt_dir: Path) -> HaxTrainConfig:
    if opts.mode == "both":
        bots_modes = {
            "blue": ["ppo"] * opts.num_blue + ["off"] * (3 - opts.num_blue),
            "red": ["ppo"] * opts.num_red + ["off"] * (3 - opts.num_red),
        }
    else:
        opp_side = "red" if opts.mode == "blue" else "blue"
        num_neural = opts.num_blue if opts.mode == "blue" else opts.num_red
        bots_modes = {
            opts.mode: ["ppo"] * num_neural + ["off"] * (3 - num_neural),
            opp_side: ["bot"] * opts.num_opponents + ["off"] * (3 - opts.num_opponents),
        }

    return HaxTrainConfig(
        bots_modes=bots_modes,
        trainable_slots=[],
        init_mode="scratch",
        ckpt_dir=ckpt_dir,
        reset_critic=True,
        random_positions=opts.random_positions,
        random_positions_spread=opts.random_positions_spread,
        lr_actor=3e-4,
        lr_critic=1e-3,
    )


def enforce_team_slots(brains: List, team_name: str) -> List:
    """Ensure every brain carries the expected team name and sequential slot index."""
    for idx, brain in enumerate(brains):
        if hasattr(brain, "team_name"):
            brain.team_name = team_name
        if hasattr(brain, "bot_body_index"):
            brain.bot_body_index = idx
    return brains


def build_brains(opts: EvalOptions, config: HaxTrainConfig, env: HaxEnv, ckpt_dir: Path) -> List:
    epoch_num = extract_epoch_num(ckpt_dir)
    grouped = discover_checkpoints_by_side(ckpt_dir, epoch_num)

    if opts.mode == "both":
        blue_ckpts = sample_side_checkpoints(grouped["blue"], opts.num_blue, "blue")
        red_ckpts = sample_side_checkpoints(grouped["red"], opts.num_red, "red")

        model_paths = {
            "blue": [str(p) for _, p, _ in blue_ckpts],
            "red": [str(p) for _, p, _ in red_ckpts],
        }
        critic_paths = {
            "blue": [str(c) if c else "" for _, _, c in blue_ckpts],
            "red": [str(c) if c else "" for _, _, c in red_ckpts],
        }
        brains_blue, brains_red = initiate_brains_lists(
            config=config, env=env, model_paths=model_paths, critic_paths=critic_paths
        )
        brains_blue = enforce_team_slots(brains_blue, "blue")
        brains_red = enforce_team_slots(brains_red, "red")
        return brains_blue + brains_red

    side = opts.mode
    opp_side = "red" if side == "blue" else "blue"
    num_neural = opts.num_blue if side == "blue" else opts.num_red

    chosen_ckpts = sample_side_checkpoints(grouped[side], num_neural, side)
    initiate_brains_lists(config=config, env=env)

    neural_brains = [
        NeuralBrain(
            bot_body_index=body_idx,
            team_name=side,
            hax_env=env,
            model_path=str(model_p),
            critic_path=str(critic_p) if critic_p else None,
        )
        for body_idx, (_, model_p, critic_p) in enumerate(chosen_ckpts)
    ]
    opponent_brains = (
        get_brains_list(opts.opponent_type, opp_side, env, num_players=opts.num_opponents)
        if opts.num_opponents > 0
        else []
    )
    neural_brains = enforce_team_slots(neural_brains, side)
    opponent_brains = enforce_team_slots(opponent_brains, opp_side)

    if side == "blue":
        return neural_brains + opponent_brains
    return opponent_brains + neural_brains


def build_slot_actions(brains: List) -> List[Tuple[float, float, int]]:
    """Map brain actions onto the fixed 6-slot layout: blue 0..2, red 0..2."""
    slot_map: Dict[Tuple[str, int], Tuple[float, float, int]] = {}
    for brain in brains:
        team = getattr(brain, "team_name", "blue")
        idx = int(getattr(brain, "bot_body_index", 0))
        ax, ay, kick = brain.move(deadzone=0.0, noise=0.0)

        # Flip horizontal action for red so a blue-trained policy moves forward.
        if team == "red":
            ax = -ax

        slot_map[(team, idx)] = (ax, ay, kick)

    ordered_slots = [
        ("blue", 0), ("blue", 1), ("blue", 2),
        ("red", 0), ("red", 1), ("red", 2),
    ]
    return [slot_map.get(slot, (0.0, 0.0, 0)) for slot in ordered_slots]


def run_eval_loop(env: HaxEnv, brains: List, config: HaxTrainConfig) -> None:
    if getattr(env, "config", None) is None:
        env.config = config
    env.reset()
    running = True
    debug_step = 0

    while running:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False

        actions = build_slot_actions(brains)

        if debug_step < 25:
            physics = env.haxphysics
            ball_body = physics.bodies.get("ball")
            neural = next((b for b in brains if isinstance(b, NeuralBrain)), None)
            if neural is not None:
                team = getattr(neural, "team_name", "blue")
                idx = int(getattr(neural, "bot_body_index", 0))
                slot = physics.bodies.get(team, [None] * 3)[idx]
                slot_idx = idx if team == "blue" else 3 + idx
                act = actions[slot_idx] if slot_idx < len(actions) else None
                if slot is not None and ball_body is not None:
                    p_body = slot[0]
                    dx = ball_body.position.x - p_body.position.x
                    dy = ball_body.position.y - p_body.position.y
                    print(
                        f"[DBG {debug_step:02d}] {team}:{idx} "
                        f"pos=({p_body.position.x:.1f},{p_body.position.y:.1f}) "
                        f"ball=({ball_body.position.x:.1f},{ball_body.position.y:.1f}) "
                        f"delta_ball=({dx:.1f},{dy:.1f}) act={act}"
                    )
            debug_step += 1

        _, _, _, terminated, truncated, _ = env.step(actions)
        if terminated or truncated:
            env.reset()


def main() -> None:
    opts = prompt_options()
    ckpt_dir = resolve_ckpt_dir(opts.epoch_name, PROJECT_ROOT, opts.which_phase)
    config = build_config(opts, ckpt_dir)
    env = HaxEnv(action_repeat=10, render_mode="human", play_as=None)
    env.config = config
    env.haxphysics.config = config
    env.haxphysics.reset(new_physics=True)
    brains = build_brains(opts, config, env, ckpt_dir)
    run_eval_loop(env, brains, config)


if __name__ == "__main__":
    main()