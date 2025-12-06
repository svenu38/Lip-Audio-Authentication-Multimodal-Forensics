# src/tests/test_datasets.py

from torch.utils.data import DataLoader

from src.data.audio_dataset import LipAudioDataset
from src.data.video_dataset import LipVideoDataset
from src.data.av_dataset import LipAudioVideoDataset


def test_audio():
    print("\n=== TEST AUDIO DATASET ===")
    ds = LipAudioDataset(
        processed_root="data/processed/audio_sr16k_L48000",
        split="train",
    )
    loader = DataLoader(ds, batch_size=4, shuffle=True)
    wav, labels, names = next(iter(loader))
    print("wav shape:", wav.shape)
    print("labels:", labels)
    print("names:", names)


def test_video():
    print("\n=== TEST VIDEO DATASET ===")
    ds = LipVideoDataset(
        processed_root="data/processed/video_25fps_T32_112x112",
        split="train",
    )
    loader = DataLoader(ds, batch_size=2, shuffle=True)
    vid, labels, names = next(iter(loader))
    print("video shape:", vid.shape)
    print("labels:", labels)
    print("names:", names)


def test_av():
    print("\n=== TEST AUDIO + VIDEO DATASET ===")
    ds = LipAudioVideoDataset(
        audio_root="data/processed/audio_sr16k_L48000",
        video_root="data/processed/video_25fps_T32_112x112",
        split="train",
    )
    loader = DataLoader(ds, batch_size=2, shuffle=True)
    wav, vid, labels, names = next(iter(loader))
    print("wav shape:", wav.shape)
    print("vid shape:", vid.shape)
    print("labels:", labels)
    print("names:", names)


if __name__ == "__main__":
    test_audio()
    test_video()
    test_av()
