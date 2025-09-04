import argparse
import yaml
from dataclasses import dataclass
from typing import Optional


@dataclass
class AppConfig:
    camera_index: int = 0
    ear_threshold: float = 0.22
    mar_threshold: float = 0.65
    close_seconds: float = 1.0
    yawn_seconds: float = 1.0
    cooldown_seconds: float = 2.0
    show_landmarks: bool = False
    no_audio: bool = False
    max_fps: Optional[int] = 30


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def build_config() -> AppConfig:
    parser = argparse.ArgumentParser(description="Drowsiness Detection (MediaPipe EAR/MAR)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--ear-threshold", type=float, default=None)
    parser.add_argument("--mar-threshold", type=float, default=None)
    parser.add_argument("--close-seconds", type=float, default=None)
    parser.add_argument("--yawn-seconds", type=float, default=None)
    parser.add_argument("--cooldown-seconds", type=float, default=None)
    parser.add_argument("--show-landmarks", action="store_true")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--max-fps", type=int, default=None)
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    args = parser.parse_args()

    cfg = AppConfig()
    cfg.camera_index = args.camera

    yaml_overrides = {}
    if args.config:
        yaml_overrides = load_yaml(args.config)

    def choose(key: str, cli_value, default_value):
        if cli_value is not None:
            return cli_value
        return yaml_overrides.get(key, default_value)

    cfg.ear_threshold = choose("ear_threshold", args.__dict__.get("ear_threshold"), cfg.ear_threshold)
    cfg.mar_threshold = choose("mar_threshold", args.__dict__.get("mar_threshold"), cfg.mar_threshold)
    cfg.close_seconds = choose("close_seconds", args.__dict__.get("close_seconds"), cfg.close_seconds)
    cfg.yawn_seconds = choose("yawn_seconds", args.__dict__.get("yawn_seconds"), cfg.yawn_seconds)
    cfg.cooldown_seconds = choose("cooldown_seconds", args.__dict__.get("cooldown_seconds"), cfg.cooldown_seconds)
    cfg.show_landmarks = args.show_landmarks or bool(yaml_overrides.get("show_landmarks", False))
    cfg.no_audio = args.no_audio or bool(yaml_overrides.get("no_audio", False))
    cfg.max_fps = choose("max_fps", args.__dict__.get("max_fps"), cfg.max_fps)

    return cfg
