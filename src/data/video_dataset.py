# src/data/video_dataset.py

from pathlib import Path
from typing import Optional, Callable, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class LipVideoDataset(Dataset):
    """
    Video-only dataset using preprocessed .npy files.

    Assumes:
        data/processed/video_25fps_T32_112x112/{split}/*.npy
    where each .npy has shape [T, C, H, W] = [32, 3, 112, 112].

    Label is inferred from filename suffix:
        *_T.npy -> label 0
        *_F.npy -> label 1
    """

    def __init__(
        self,
        processed_root: str = "data/processed/video_25fps_T32_112x112",
        split: str = "train",
        transform: Optional[Callable] = None,
        augment: bool = False,
    ):
        super().__init__()
        self.processed_root = Path(processed_root)
        self.split = split
        self.transform = transform
        self.augment = augment

        self.split_dir = self.processed_root / split
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Video split directory not found: {self.split_dir}")

        self.files = sorted(self.split_dir.glob("*.npy"))
        if len(self.files) == 0:
            raise RuntimeError(f"No video .npy files found in {self.split_dir}")

        print(f"[LipVideoDataset] Loaded {len(self.files)} samples for split='{split}'")

    def __len__(self) -> int:
        return len(self.files)

    def _filename_to_label(self, path: Path) -> int:
        stem = path.stem
        suffix = stem.split("_")[-1]
        if suffix == "T":
            return 0
        elif suffix == "F":
            return 1
        else:
            raise ValueError(f"Cannot infer label from filename: {path.name}")

    def _maybe_augment(self, video_tensor: torch.Tensor) -> torch.Tensor:
        if not self.augment or self.split != "train":
            return video_tensor
        # TODO: random flip, jitter, etc.
        return video_tensor

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        npy_path = self.files[idx]
        arr = np.load(npy_path)  # [T, C, H, W]
        label = self._filename_to_label(npy_path)

        video_tensor = torch.from_numpy(arr)
        video_tensor = self._maybe_augment(video_tensor)

        if self.transform is not None:
            video_tensor = self.transform(video_tensor)

        return video_tensor, label, npy_path.stem
