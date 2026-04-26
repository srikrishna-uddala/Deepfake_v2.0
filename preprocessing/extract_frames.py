import os
from pathlib import Path
import cv2


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def list_video_files(dataset_root: str, extensions=None):
    if extensions is None:
        extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    root = Path(dataset_root)
    for video_path in root.rglob("*"):
        if video_path.suffix.lower() in extensions:
            yield video_path


def extract_frames_from_video(video_path: Path, output_dir: Path, fps: float = 1.0, max_frames: int = None):
    ensure_dir(output_dir)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_step = max(int(round(video_fps / fps)), 1)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    saved = 0
    frame_idx = 0
    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_idx % frame_step == 0:
            filename = output_dir / f"{video_path.stem}_frame_{saved:05d}.jpg"
            cv2.imwrite(str(filename), frame)
            saved += 1
            if max_frames and saved >= max_frames:
                break

        frame_idx += 1

    cap.release()
    return saved, total_frames


def process_dataset(dataset_root: str, output_root: str, fps: float = 1.0, max_frames_per_video: int = None):
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)
    video_count = 0
    for video_path in list_video_files(str(dataset_root)):
        relative_video = video_path.relative_to(dataset_root)
        parent_parts = relative_video.parent.parts
        output_prefix = output_root
        if len(parent_parts) >= 2:
            # Expected layout: <split>/<class>/video.mp4
            output_prefix = output_root / parent_parts[0] / parent_parts[1]
        elif len(parent_parts) == 1:
            # Expected layout: <class>/video.mp4
            output_prefix = output_root / parent_parts[0]

        if len(parent_parts) > 2:
            output_prefix = output_prefix / Path(*parent_parts[2:])

        video_output = output_prefix / video_path.stem
        saved, total_frames = extract_frames_from_video(video_path, video_output, fps=fps, max_frames=max_frames_per_video)
        print(f"Extracted {saved}/{total_frames} frames from {video_path} -> {video_output}")
        video_count += 1

    if video_count == 0:
        print(f"No videos found under {dataset_root}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract frames from raw video dataset.")
    parser.add_argument("--dataset-root", type=str, required=True, help="Root folder containing real/ fake video subfolders")
    parser.add_argument("--output-root", type=str, required=True, help="Output folder for extracted frames")
    parser.add_argument("--fps", type=float, default=1.0, help="Frames per second to sample")
    parser.add_argument("--max-frames-per-video", type=int, default=None, help="Optional cap on frames extracted per video")
    args = parser.parse_args()

    process_dataset(args.dataset_root, args.output_root, fps=args.fps, max_frames_per_video=args.max_frames_per_video)
