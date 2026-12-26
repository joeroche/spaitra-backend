from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from visual_memory.database.store import DatabaseStore


class PerformanceMode(str, Enum):
    FAST     = "fast"
    BALANCED = "balanced"
    ACCURATE = "accurate"


@dataclass
class PerformanceConfig:
    """Runtime parameters implied by each PerformanceMode.

    Not user-facing - the mobile app only exposes the mode name.
    Values here document what each mode means to the pipeline.
    """
    depth_enabled: bool
    target_latency: float
    vlm_enabled: bool
    vlm_timeout_seconds: float

    @staticmethod
    def for_mode(mode: PerformanceMode) -> PerformanceConfig:
        _MAP = {
            PerformanceMode.FAST: PerformanceConfig(
                depth_enabled=False,
                target_latency=1.0,
                vlm_enabled=False,
                vlm_timeout_seconds=0.0,
            ),
            PerformanceMode.BALANCED: PerformanceConfig(
                depth_enabled=True,
                target_latency=2.0,
                vlm_enabled=True,
                vlm_timeout_seconds=3.0,
            ),
            PerformanceMode.ACCURATE: PerformanceConfig(
                depth_enabled=True,
                target_latency=4.0,
                vlm_enabled=True,
                vlm_timeout_seconds=10.0,
            ),
        }
        return _MAP[mode]


_BUTTON_LAYOUTS = {"default", "swapped"}


@dataclass
class UserSettings:
    """User-facing preferences persisted across sessions.

    Separate from config/settings.py which holds ML tuning params.
    Persisted as JSON at data/user_settings.json by default.
    """

    performance_mode: PerformanceMode = PerformanceMode.BALANCED
    voice_speed: float = 1.0

    learning_enabled: bool = True

    button_layout: str = "default"

    def get_performance_config(self) -> PerformanceConfig:
        """Resolve the runtime performance parameters for the selected mode."""
        return PerformanceConfig.for_mode(self.performance_mode)

    def save(self, db: DatabaseStore) -> None:
        """Persist user-visible settings to the shared database store."""
        db.save_user_settings({
            "performance_mode": self.performance_mode.value,
            "voice_speed": self.voice_speed,
            "learning_enabled": self.learning_enabled,
            "button_layout": self.button_layout,
        })

    @classmethod
    def load(cls, db: DatabaseStore) -> UserSettings:
        """Load persisted settings and fall back to defaults on invalid mode values."""
        data = db.load_user_settings() or {}
        try:
            return cls(
                performance_mode=PerformanceMode(data.get("performance_mode", "balanced")),
                voice_speed=float(data.get("voice_speed", 1.0)),
                learning_enabled=bool(data.get("learning_enabled", True)),
                button_layout=str(data.get("button_layout", "default")),
            )
        except ValueError:
            return cls()

    def to_dict(self) -> dict:
        """Serialize settings for API responses including derived read-only config."""
        cfg = self.get_performance_config()
        return {
            "performance_mode": self.performance_mode.value,
            "voice_speed": self.voice_speed,
            "learning_enabled": self.learning_enabled,
            "button_layout": self.button_layout,
            "performance_config": {
                "depth_enabled": cfg.depth_enabled,
                "target_latency": cfg.target_latency,
                "vlm_enabled": cfg.vlm_enabled,
                "vlm_timeout_seconds": cfg.vlm_timeout_seconds,
            },
        }
