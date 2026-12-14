"""Configuration loading and project path layout."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_all_configs(config_dir: str | Path) -> dict:
    name = Path(config_dir)
    return {
        "sources": load_yaml(name / "sources.yaml"),
        "frames": load_yaml(name / "frames.yaml"),
        "generation": load_yaml(name / "generation.yaml"),
        "validation": load_yaml(name / "validation.yaml"),
        "training_format": load_yaml(name / "training_format.yaml"),
    }


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def data(self) -> Path: return self.root / "data"
    @property
    def raw_repo(self) -> Path: return self.data / "raw" / "lemo-opuscar"
    @property
    def original_videos(self) -> Path: return self.data / "original_videos"
    @property
    def original_audio(self) -> Path: return self.data / "original_audio"
    @property
    def original_code(self) -> Path: return self.data / "original_code"
    @property
    def extracted_frames(self) -> Path: return self.data / "extracted_frames"
    @property
    def training_images(self) -> Path: return self.data / "training_images"
    @property
    def synthesized(self) -> Path: return self.data / "synthesized"
    @property
    def validated(self) -> Path: return self.data / "validated"
    @property
    def rejected(self) -> Path: return self.data / "rejected"
    @property
    def hf_export(self) -> Path: return self.data / "hf_export"
    @property
    def checkpoints(self) -> Path: return self.data / "checkpoints"
    @property
    def manifests(self) -> Path: return self.root / "manifests"
    @property
    def reports(self) -> Path: return self.root / "reports"

    def ensure(self) -> "ProjectPaths":
        for p in [self.raw_repo, self.original_videos, self.original_audio,
                  self.original_code, self.extracted_frames, self.training_images,
                  self.synthesized, self.validated, self.rejected, self.hf_export,
                  self.checkpoints, self.manifests, self.reports]:
            p.mkdir(parents=True, exist_ok=True)
        return self


def paths_for(root: str | Path = ".") -> ProjectPaths:
    return ProjectPaths(Path(root).resolve())
