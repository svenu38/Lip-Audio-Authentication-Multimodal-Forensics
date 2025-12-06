# src/data/audio_dataset.py

from pathlib import Path
from typing import Optional, Callable, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class LipAudioDataset(Dataset):
    """
    Audio-only dataset using preprocessed .npy files.

    Assumes:
        data/processed/audio_sr16k_L48000/{split}/*.npy

    Label is inferred from filename:
        *_T.npy -> label 0 (genuine)
        *_F.npy -> label 1 (attack)
    """

    def __init__(
        self,
        processed_root: str = "data/processed/audio_sr16k_L48000",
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
            raise FileNotFoundError(f"Audio split directory not found: {self.split_dir}")

        self.files = sorted(self.split_dir.glob("*.npy"))
        if len(self.files) == 0:
            raise RuntimeError(f"No audio .npy files found in {self.split_dir}")

        print(f"[LipAudioDataset] Loaded {len(self.files)} samples for split='{split}'")

    def __len__(self) -> int:
        return len(self.files)

    def _filename_to_label(self, path: Path) -> int:
        """
        Infer label from filename suffix 'T' vs 'F'.

        e.g. '10_00_T.npy' -> 0, '10_04_F.npy' -> 1
        """
        stem = path.stem  # '10_00_T'
        suffix = stem.split("_")[-1]
        if suffix == "T":
            return 0
        elif suffix == "F":
            return 1
        else:
            raise ValueError(f"Cannot infer label from filename: {path.name}")

    def _maybe_augment(self, wav_tensor: torch.Tensor) -> torch.Tensor:
        if not self.augment or self.split != "train":
            return wav_tensor
        # TODO: add noise / time-stretch etc. later
        return wav_tensor

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        npy_path = self.files[idx]
        wav = np.load(npy_path)  # (L,)
        label = self._filename_to_label(npy_path)

        wav_tensor = torch.from_numpy(wav).unsqueeze(0)  # [1, L]
        wav_tensor = self._maybe_augment(wav_tensor)

        if self.transform is not None:
            wav_tensor = self.transform(wav_tensor)

        return wav_tensor, label, npy_path.stem
