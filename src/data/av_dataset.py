from pathlib import Path
from typing import Optional, Callable

import numpy as np
import torch
from torch.utils.data import Dataset


class LipAudioVideoDataset(Dataset):
    """
    Paired Audio + Video dataset.

    Assumes matching stems in:
        audio_root/{split}/*.npy
        video_root/{split}/*.npy

    Example:
        audio_root/train/10_00_T.npy
        video_root/train/10_00_T.npy

    Label inferred from filename suffix T/F.
    """

    def __init__(
        self,
        audio_root: str = "data/processed/audio_sr16k_L48000",
        video_root: str = "data/processed/video_25fps_T32_112x112",
        split: str = "train",
        audio_transform: Optional[Callable] = None,
        video_transform: Optional[Callable] = None,
        augment_audio: bool = False,
        augment_video: bool = False,
    ):
        super().__init__()
        self.audio_root = Path(audio_root)
        self.video_root = Path(video_root)
        self.split = split
        self.audio_transform = audio_transform
        self.video_transform = video_transform
        self.augment_audio = augment_audio
        self.augment_video = augment_video

        self.audio_dir = self.audio_root / split
        self.video_dir = self.video_root / split

        if not self.audio_dir.exists():
            raise FileNotFoundError(f"Audio split directory not found: {self.audio_dir}")
        if not self.video_dir.exists():
            raise FileNotFoundError(f"Video split directory not found: {self.video_dir}")

        audio_files = sorted(self.audio_dir.glob("*.npy"))
        if len(audio_files) == 0:
            raise RuntimeError(f"No audio .npy files found in {self.audio_dir}")

        # Build mapping by stem
        audio_map = {f.stem: f for f in audio_files}
        video_files = sorted(self.video_dir.glob("*.npy"))

        self.samples = []
        for vf in video_files:
            stem = vf.stem
            if stem not in audio_map:
                # Skip if no matching audio file
                continue
            self.samples.append(
                {
                    "audio_path": audio_map[stem],
                    "video_path": vf,
                    "name": stem,
                    "label": self._filename_to_label(stem),
                }
            )

        if len(self.samples) == 0:
            raise RuntimeError("No paired audio/video samples found.")

        print(
            f"[LipAudioVideoDataset] Loaded {len(self.samples)} paired samples for split='{split}'"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _filename_to_label(self, stem: str) -> int:
        suffix = stem.split("_")[-1]
        if suffix == "T":
            return 0
        elif suffix == "F":
            return 1
        else:
            raise ValueError(f"Cannot infer label from stem: {stem}")

    def _maybe_augment_audio(self, wav_tensor: torch.Tensor) -> torch.Tensor:
        if not self.augment_audio or self.split != "train":
            return wav_tensor
        # TODO: noise/time stretch, etc.
        return wav_tensor

    def _maybe_augment_video(self, video_tensor: torch.Tensor) -> torch.Tensor:
        if not self.augment_video or self.split != "train":
            return video_tensor
        # TODO: random flip, jitter.
        return video_tensor

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        audio_path = sample["audio_path"]
        video_path = sample["video_path"]
        label = sample["label"]
        name = sample["name"]

        # ----- AUDIO -----
        wav = np.load(audio_path)              # shape: (L,)
        wav_tensor = torch.from_numpy(wav).unsqueeze(0)  # [1, L]
        wav_tensor = self._maybe_augment_audio(wav_tensor)
        if self.audio_transform is not None:
            wav_tensor = self.audio_transform(wav_tensor)

        # ----- VIDEO -----
        vid = np.load(video_path)              # shape: [T, C, H, W]
        video_tensor = torch.from_numpy(vid)
        video_tensor = self._maybe_augment_video(video_tensor)
        if self.video_transform is not None:
            video_tensor = self.video_transform(video_tensor)

        return wav_tensor, video_tensor, label, name
