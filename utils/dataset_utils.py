from pathlib import Path
from typing import Dict, List


def create_dataset_structure(root_dir: str, splits: List[str] = None, classes: List[str] = None) -> None:
    """Create empty dataset directory structure."""
    if splits is None:
        splits = ["train", "val"]
    if classes is None:
        classes = ["real", "fake"]
    
    root = Path(root_dir)
    for split in splits:
        for cls in classes:
            class_dir = root / split / cls
            class_dir.mkdir(parents=True, exist_ok=True)
            print(f"Created: {class_dir}")


def validate_dataset_structure(root_dir: str, train_split: str = "train", val_split: str = "val") -> Dict[str, int]:
    """Validate dataset structure and count samples."""
    root = Path(root_dir)
    counts = {}
    
    for split in [train_split, val_split]:
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        
        split_counts = {}
        total = 0
        
        for class_dir in sorted(split_dir.iterdir()):
            if class_dir.is_dir():
                # Face crops may be nested by source video folders; count recursively.
                images = []
                for pattern in ("*.jpg", "*.jpeg", "*.png"):
                    images.extend(class_dir.rglob(pattern))
                count = len(images)
                split_counts[class_dir.name] = count
                total += count
        
        if total == 0:
            raise ValueError(
                f"No images found in {split_dir}. "
                f"Please organize your dataset into:\n"
                f"  {split_dir}/real/\n"
                f"  {split_dir}/fake/\n"
                f"Each class folder should contain image files (.jpg, .jpeg, or .png), "
                f"including in nested subfolders."
            )
        
        counts[split] = {
            "total": total,
            "classes": split_counts,
        }
    
    return counts


def print_dataset_info(root_dir: str, train_split: str = "train", val_split: str = "val") -> None:
    """Print dataset statistics."""
    counts = validate_dataset_structure(root_dir, train_split, val_split)
    
    print(f"\nDataset Statistics:")
    print(f"{'='*50}")
    for split, info in counts.items():
        print(f"\n{split.upper()} split: {info['total']} samples")
        for cls, count in info['classes'].items():
            print(f"  {cls:10s}: {count:4d} samples")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Dataset utility functions.")
    subparsers = parser.add_subparsers(dest="command")
    
    create_parser = subparsers.add_parser("create", help="Create empty dataset directory structure")
    create_parser.add_argument("--root-dir", type=str, required=True)
    create_parser.add_argument("--splits", type=str, default="train,val")
    create_parser.add_argument("--classes", type=str, default="real,fake")
    
    validate_parser = subparsers.add_parser("validate", help="Validate and print dataset statistics")
    validate_parser.add_argument("--root-dir", type=str, required=True)
    validate_parser.add_argument("--train-split", type=str, default="train")
    validate_parser.add_argument("--val-split", type=str, default="val")
    
    args = parser.parse_args()
    
    if args.command == "create":
        splits = [s.strip() for s in args.splits.split(",")]
        classes = [c.strip() for c in args.classes.split(",")]
        create_dataset_structure(args.root_dir, splits=splits, classes=classes)
        print(f"Dataset structure created at {args.root_dir}")
    elif args.command == "validate":
        print_dataset_info(args.root_dir, args.train_split, args.val_split)
