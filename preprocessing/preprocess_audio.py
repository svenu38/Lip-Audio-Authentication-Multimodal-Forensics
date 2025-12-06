import argparse
from pathlib import Path

import numpy as np
import librosa
from tqdm import tqdm


def list_media_files(input_dir, exts=(".mp4", ".wav", ".m4a", ".mov", ".mkv")):
    """
    List all media files in a directory with given extensions.
    """
    input_dir = Path(input_dir)
    files = []
    for ext in exts:
        files.extend(input_dir.glob(f"*{ext}"))
    return sorted(files)


def center_crop_or_pad(waveform, target_len):
    """
    Make waveform exactly target_len samples by center-cropping or zero-padding.

    Args:
        waveform: 1D np.ndarray
        target_len: desired length in samples (int)

    Returns:
        1D np.ndarray of length target_len
    """
    n = len(waveform)

    if n == target_len:
        return waveform

    if n > target_len:
        # center crop
        start = (n - target_len) // 2
        end = start + target_len
        return waveform[start:end]

    # n < target_len: pad with zeros at the end
    pad_width = target_len - n
    return np.pad(waveform, (0, pad_width), mode="constant")


def preprocess_audio(
    input_path,
    output_path,
    sample_rate=16000,
    duration=3.0,
):
    """
    Extract mono audio from a video/audio file, resample to `sample_rate`,
    crop/pad to fixed `duration`, and save as .npy (1D float32 array).

    Output shape: [L] where L = sample_rate * duration
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Target length in samples
    target_len = int(sample_rate * duration)

    # librosa expects a string path; this is important on some systems (like macOS)
    wav, sr = librosa.load(str(input_path), sr=sample_rate, mono=True)

    # Just in case librosa returns multi-channel (rare with mono=True)
    if wav.ndim != 1:
        wav = np.mean(wav, axis=-1)

    # Normalize length
    wav = center_crop_or_pad(wav, target_len)

    # Keep librosa's typical scale (~[-1, 1]), just cast to float32
    wav = wav.astype(np.float32)

    np.save(output_path, wav)


def process_split(
    split_name,
    input_root,
    output_root,
    sample_rate=16000,
    duration=3.0,
):
    """
    Process all media files in a given split (e.g., 'train') inside input_root.

    Args:
        split_name: subfolder like 'train'
        input_root: e.g. 'data/raw'
        output_root: e.g. 'data/processed/audio_sr16k_L48000'
    """
    in_dir = Path(input_root) / split_name
    out_dir = Path(output_root) / split_name

    files = list_media_files(in_dir)
    if len(files) == 0:
        print(f"[WARN] No media files found in {in_dir}")
        return

    print(f"[INFO] Processing {len(files)} audio tracks for split='{split_name}'")
    for fp in tqdm(files):
        out_path = out_dir / (fp.stem + ".npy")
        try:
            preprocess_audio(
                input_path=fp,
                output_path=out_path,
                sample_rate=sample_rate,
                duration=duration,
            )
        except Exception as e:
            print(f"[ERROR] Failed on {fp}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess audio from lip-audio videos.")
    parser.add_argument(
        "--input_root",
        type=str,
        default="data/raw",
        help="Root directory with raw videos (e.g., data/raw).",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="data/processed/audio_sr16k_L48000",
        help="Where to save processed audio .npy files.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train"],
        help="Which subfolders of input_root to process.",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Target sampling rate.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Target duration in seconds.",
    )

    args = parser.parse_args()

    for split in args.splits:
        process_split(
            split_name=split,
            input_root=args.input_root,
            output_root=args.output_root,
            sample_rate=args.sample_rate,
            duration=args.duration,
        )


if __name__ == "__main__":
    main()
