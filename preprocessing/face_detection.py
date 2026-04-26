import os
from pathlib import Path
from PIL import Image
import torch
from facenet_pytorch import MTCNN
from torchvision.transforms.functional import to_pil_image


def get_device(use_gpu: bool = True) -> torch.device:
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_mtcnn(device: torch.device = None, image_size: int = 224, margin: int = 0, min_face_size: int = 40) -> MTCNN:
    if device is None:
        device = get_device()
    return MTCNN(image_size=image_size, margin=margin, min_face_size=min_face_size, device=device, keep_all=False)


def detect_faces_in_image(mtcnn: MTCNN, image_path: Path, output_path: Path) -> bool:
    image = Image.open(image_path).convert("RGB")
    boxes, _ = mtcnn.detect(image)
    if boxes is None or len(boxes) == 0:
        return False

    extracted = mtcnn.extract(image, boxes, save_path=None)
    face_image = extracted[0] if isinstance(extracted, list) else extracted
    if isinstance(face_image, torch.Tensor):
        # facenet-pytorch may return tensor crops; convert them to PIL before saving.
        face_image = to_pil_image(face_image.cpu().clamp(0, 1))
    ensure_dir(output_path.parent)
    face_image.save(output_path, format="JPEG", quality=90)
    return True


def process_frame_directories(input_root: str, output_root: str, device: torch.device = None, image_size: int = 224):
    input_root = Path(input_root)
    output_root = Path(output_root)
    mtcnn = build_mtcnn(device=device, image_size=image_size)

    for frame_path in sorted(input_root.rglob("*.jpg")):
        relative_path = frame_path.relative_to(input_root)
        output_path = output_root / relative_path.parent / f"face_{frame_path.name}"
        success = detect_faces_in_image(mtcnn, frame_path, output_path)
        if success:
            print(f"Saved face crop for {frame_path} -> {output_path}")
        else:
            print(f"No face detected in {frame_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Detect faces in extracted frames and save crops.")
    parser.add_argument("--input-root", type=str, required=True, help="Root folder containing extracted frame images")
    parser.add_argument("--output-root", type=str, required=True, help="Output folder for cropped face images")
    parser.add_argument("--use-gpu", action="store_true", help="Use GPU for face detection if available")
    parser.add_argument("--image-size", type=int, default=224, help="Output face image size")
    args = parser.parse_args()

    device = get_device(use_gpu=args.use_gpu)
    process_frame_directories(args.input_root, args.output_root, device=device, image_size=args.image_size)
