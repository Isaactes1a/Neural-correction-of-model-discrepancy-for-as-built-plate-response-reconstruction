from __future__ import annotations
from pathlib import Path
import copy
import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    cfg['_config_path'] = str(path.resolve())
    return cfg


def clone_config(cfg: dict) -> dict:
    return copy.deepcopy(cfg)


def output_root(cfg: dict) -> Path:
    return Path(cfg['project'].get('output_dir', 'outputs')) / cfg['project'].get('experiment', 'run')


def rbffd_settings(cfg: dict, model: str | None = None) -> dict:
    """Global RBF-FD settings with optional per-model overrides."""
    r = dict(cfg.get('rbffd', {}))
    models = r.pop('models', {}) if model is not None else {}
    if model is not None:
        r.update(models.get(model, {}))
    return r
