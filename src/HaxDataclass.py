from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple

BotMode = str  # "off" | "ppo" | "frozen" | "random" | "ball" | "goalie" | "human"
SlotKey = Tuple[str, int]

@dataclass
class HaxTrainConfig:
    bots_modes: Dict[str, List[BotMode]] = field(
        default_factory=lambda: {
            "blue": ["ppo", "off", "off"],
            "red": ["off", "off", "off"],
        }
    )
    trainable_slots: List[SlotKey] = field(default_factory=lambda: [("blue", 0)])
    init_mode: str = "scratch"  # "scratch" | "finetune"
    ckpt_dir: Optional[str] = None
    reset_critic: bool = True
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    random_positions: bool = False
    random_positions_spread: float = 1.0  # Spread factor for random positions (0.0 to 1.0)
    game_all_positions: ClassVar[List[SlotKey]] = [
        ("blue", 0), ("blue", 1), ("blue", 2),
        ("red", 0), ("red", 1), ("red", 2),
    ]
    model_paths: Dict[SlotKey, Optional[str]] = field(default_factory=lambda: {
        ('blue', 0): None,
        ('blue', 1): None,
        ('blue', 2): None,
        ('red', 0): None,
        ('red', 1): None,
        ('red', 2): None,
    })
    critic_paths: Dict[SlotKey, Optional[str]] = field(default_factory=lambda: {
        ('blue', 0): None,
        ('blue', 1): None,
        ('blue', 2): None,
        ('red', 0): None,
        ('red', 1): None,
        ('red', 2): None,
    })

    loaded_models_state_dicts: Dict[SlotKey, Dict[str, Any]] = field(default_factory=dict)
    loaded_critics_state_dicts: Dict[SlotKey, Dict[str, Any]] = field(default_factory=dict)