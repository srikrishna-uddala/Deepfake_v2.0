import argparse
from pathlib import Path

from preprocessing.extract_frames import process_dataset as extract_frames_dataset
from preprocessing.face_detection import process_frame_directories, get_device
from training.dataset import DeepfakeFaceDataset
from training.trainer import train as train_model
from app.inference import run_inference
from utils.dataset_utils import create_dataset_structure, print_dataset_info


def main():
    parser = argparse.ArgumentParser(description="Deepfake video detection dataset pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract", help="Extract frames from raw videos")
    extract_parser.add_argument("--dataset-root", type=str, required=True)
    extract_parser.add_argument("--output-root", type=str, required=True)
    extract_parser.add_argument("--fps", type=float, default=1.0)
    extract_parser.add_argument("--max-frames-per-video", type=int, default=None)

    detect_parser = subparsers.add_parser("detect", help="Detect and crop faces from extracted frames")
    detect_parser.add_argument("--input-root", type=str, required=True)
    detect_parser.add_argument("--output-root", type=str, required=True)
    detect_parser.add_argument("--use-gpu", action="store_true")
    detect_parser.add_argument("--image-size", type=int, default=224)

    dataset_parser = subparsers.add_parser("dataset", help="Inspect the dataset loader")
    dataset_parser.add_argument("--root-dir", type=str, required=True)
    dataset_parser.add_argument("--split", type=str, default="train")
    dataset_parser.add_argument("--image-size", type=int, default=224)
    dataset_parser.add_argument("--augment", action="store_true")

    train_parser = subparsers.add_parser("train", help="Train the deepfake classifier")
    train_parser.add_argument("--root-dir", type=str, required=True)
    train_parser.add_argument("--train-split", type=str, default="train")
    train_parser.add_argument("--val-split", type=str, default="val")
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--lr", type=float, default=2e-4)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--no-pretrained", action="store_true")
    train_parser.add_argument("--freeze-backbone", action="store_true")
    train_parser.add_argument("--use-gpu", action="store_true")
    train_parser.add_argument("--output-path", type=str, default="models/checkpoint.pth")
    train_parser.add_argument("--num-workers", type=int, default=4)

    pipeline_parser = subparsers.add_parser("pipeline", help="Run extract -> detect -> train end-to-end")
    pipeline_parser.add_argument("--dataset-root", type=str, required=True, help="Raw video dataset root")
    pipeline_parser.add_argument("--frames-root", type=str, required=True, help="Intermediate frame output root")
    pipeline_parser.add_argument("--faces-root", type=str, required=True, help="Face crop output root")
    pipeline_parser.add_argument("--fps", type=float, default=1.0)
    pipeline_parser.add_argument("--max-frames-per-video", type=int, default=None)
    pipeline_parser.add_argument("--train-split", type=str, default="train")
    pipeline_parser.add_argument("--val-split", type=str, default="val")
    pipeline_parser.add_argument("--image-size", type=int, default=224)
    pipeline_parser.add_argument("--batch-size", type=int, default=16)
    pipeline_parser.add_argument("--epochs", type=int, default=5)
    pipeline_parser.add_argument("--lr", type=float, default=2e-4)
    pipeline_parser.add_argument("--weight-decay", type=float, default=1e-4)
    pipeline_parser.add_argument("--no-pretrained", action="store_true")
    pipeline_parser.add_argument("--freeze-backbone", action="store_true")
    pipeline_parser.add_argument("--use-gpu", action="store_true")
    pipeline_parser.add_argument("--output-path", type=str, default="models/checkpoint.pth")
    pipeline_parser.add_argument("--num-workers", type=int, default=4)

    infer_parser = subparsers.add_parser("infer", help="Run inference on face images")
    infer_parser.add_argument("--checkpoint", type=str, required=True)
    infer_parser.add_argument("--input-path", type=str, required=True)
    infer_parser.add_argument("--output-path", type=str, default=None)
    infer_parser.add_argument("--image-size", type=int, default=224)
    infer_parser.add_argument("--use-gpu", action="store_true")
    infer_parser.add_argument("--label-names", type=str, default="fake,real")

    setup_parser = subparsers.add_parser("setup", help="Create empty dataset directory structure")
    setup_parser.add_argument("--root-dir", type=str, required=True)
    setup_parser.add_argument("--splits", type=str, default="train,val")
    setup_parser.add_argument("--classes", type=str, default="real,fake")

    validate_parser = subparsers.add_parser("validate", help="Validate and print dataset statistics")
    validate_parser.add_argument("--root-dir", type=str, required=True)
    validate_parser.add_argument("--train-split", type=str, default="train")
    validate_parser.add_argument("--val-split", type=str, default="val")

    args = parser.parse_args()

    if args.command == "extract":
        extract_frames_dataset(args.dataset_root, args.output_root, fps=args.fps, max_frames_per_video=args.max_frames_per_video)
    elif args.command == "detect":
        device = get_device(use_gpu=args.use_gpu)
        process_frame_directories(args.input_root, args.output_root, device=device, image_size=args.image_size)
    elif args.command == "train":
        result = train_model(
            root_dir=args.root_dir,
            train_split=args.train_split,
            val_split=args.val_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            pretrained=not args.no_pretrained,
            freeze_backbone=args.freeze_backbone,
            use_gpu=args.use_gpu,
            output_path=args.output_path,
            num_workers=args.num_workers,
        )
        print(f"Training complete. Best validation F1: {result['best_val_f1']:.4f}")
    elif args.command == "pipeline":
        print("Step 1/3: extracting frames...")
        extract_frames_dataset(
            args.dataset_root,
            args.frames_root,
            fps=args.fps,
            max_frames_per_video=args.max_frames_per_video,
        )
        extracted_frames = list(Path(args.frames_root).rglob("*.jpg"))
        if len(extracted_frames) == 0:
            raise ValueError(
                f"No extracted frames found in {args.frames_root}. "
                f"Check that {args.dataset_root} exists and contains videos (.mp4/.avi/.mov/.mkv/.webm)."
            )
        print("Step 2/3: detecting faces...")
        device = get_device(use_gpu=args.use_gpu)
        process_frame_directories(
            args.frames_root,
            args.faces_root,
            device=device,
            image_size=args.image_size,
        )
        detected_faces = list(Path(args.faces_root).rglob("*.jpg"))
        if len(detected_faces) == 0:
            raise ValueError(
                f"No face crops found in {args.faces_root}. "
                "Face detection did not produce training samples; verify frame quality and detector settings."
            )
        print("Step 3/3: training classifier...")
        result = train_model(
            root_dir=args.faces_root,
            train_split=args.train_split,
            val_split=args.val_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            pretrained=not args.no_pretrained,
            freeze_backbone=args.freeze_backbone,
            use_gpu=args.use_gpu,
            output_path=args.output_path,
            num_workers=args.num_workers,
        )
        print(f"Pipeline complete. Best validation F1: {result['best_val_f1']:.4f}")
    elif args.command == "infer":
        label_names = [name.strip() for name in args.label_names.split(",") if name.strip()]
        results = run_inference(
            checkpoint_path=args.checkpoint,
            input_path=args.input_path,
            output_path=args.output_path,
            image_size=args.image_size,
            use_gpu=args.use_gpu,
            label_names=label_names,
        )
        print(results)
    elif args.command == "dataset":
        dataset = DeepfakeFaceDataset(root_dir=args.root_dir, split=args.split, image_size=args.image_size, augment=args.augment)
        print(f"Dataset is ready with {len(dataset)} samples")
        if len(dataset) > 0:
            image, label = dataset[0]
            print(f"Sample shape={image.shape}, label={label}")
    elif args.command == "setup":
        splits = [s.strip() for s in args.splits.split(",")]
        classes = [c.strip() for c in args.classes.split(",")]
        create_dataset_structure(args.root_dir, splits=splits, classes=classes)
        print(f"Dataset structure created at {args.root_dir}")
    elif args.command == "validate":
        print_dataset_info(args.root_dir, args.train_split, args.val_split)


if __name__ == "__main__":
    main()
