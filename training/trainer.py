import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

from models.resnet50_classifier import build_resnet50_binary_classifier
from training.dataset import DeepfakeFaceDataset
from utils.dataset_utils import validate_dataset_structure


def get_device(use_gpu: bool = True) -> torch.device:
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_dataloader(
    root_dir: str,
    split: str,
    batch_size: int,
    image_size: int,
    augment: bool,
    class_to_idx: Optional[Dict[str, int]] = None,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    dataset = DeepfakeFaceDataset(
        root_dir=root_dir,
        split=split,
        image_size=image_size,
        augment=augment,
        class_to_idx=class_to_idx,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(split == "train"),
    )


def initialize_model(device: torch.device, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    model = build_resnet50_binary_classifier(
        pretrained=pretrained,
        num_classes=2,
        dropout_rate=0.5,
        freeze_backbone=freeze_backbone,
    )
    return model.to(device)


def binary_f1_score(preds: torch.Tensor, targets: torch.Tensor, positive_label: int = 1) -> float:
    preds = preds.view(-1)
    targets = targets.view(-1)
    tp = torch.sum((preds == positive_label) & (targets == positive_label)).item()
    fp = torch.sum((preds == positive_label) & (targets != positive_label)).item()
    fn = torch.sum((preds != positive_label) & (targets == positive_label)).item()
    denom = (2 * tp + fp + fn)
    return float((2 * tp) / denom) if denom > 0 else 0.0


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    running_tp = 0
    running_fp = 0
    running_fn = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        preds = torch.argmax(outputs, dim=1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == targets).item()
        running_tp += torch.sum((preds == 1) & (targets == 1)).item()
        running_fp += torch.sum((preds == 1) & (targets != 1)).item()
        running_fn += torch.sum((preds != 1) & (targets == 1)).item()
        total_samples += inputs.size(0)

    epoch_loss = running_loss / max(total_samples, 1)
    epoch_acc = running_corrects / max(total_samples, 1)
    epoch_f1 = float((2 * running_tp) / (2 * running_tp + running_fp + running_fn)) if (2 * running_tp + running_fp + running_fn) > 0 else 0.0
    return epoch_loss, epoch_acc, epoch_f1


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    running_tp = 0
    running_fp = 0
    running_fn = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            preds = torch.argmax(outputs, dim=1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == targets).item()
            running_tp += torch.sum((preds == 1) & (targets == 1)).item()
            running_fp += torch.sum((preds == 1) & (targets != 1)).item()
            running_fn += torch.sum((preds != 1) & (targets == 1)).item()
            total_samples += inputs.size(0)

    epoch_loss = running_loss / max(total_samples, 1)
    epoch_acc = running_corrects / max(total_samples, 1)
    epoch_f1 = float((2 * running_tp) / (2 * running_tp + running_fp + running_fn)) if (2 * running_tp + running_fp + running_fn) > 0 else 0.0
    return epoch_loss, epoch_acc, epoch_f1


def save_checkpoint(model: nn.Module, output_path: str, epoch: int, optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None) -> None:
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
    }
    torch.save(state, output_path)


def train(
    root_dir: str,
    train_split: str = "train",
    val_split: str = "val",
    image_size: int = 224,
    batch_size: int = 16,
    epochs: int = 5,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    use_gpu: bool = True,
    output_path: str = "models/checkpoint.pth",
    num_workers: int = 4,
) -> Dict[str, float]:
    # Validate dataset structure before training
    validate_dataset_structure(root_dir, train_split, val_split)
    
    device = get_device(use_gpu=use_gpu)
    pin_memory = device.type == "cuda"
    train_loader = build_dataloader(
        root_dir,
        train_split,
        batch_size,
        image_size,
        augment=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = build_dataloader(
        root_dir,
        val_split,
        batch_size,
        image_size,
        augment=False,
        class_to_idx=train_loader.dataset.class_to_idx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = initialize_model(device, pretrained=pretrained, freeze_backbone=freeze_backbone)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=3, gamma=0.1)

    best_val_f1 = 0.0
    best_checkpoint_path = Path(output_path)
    best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "train_acc": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
    }

    for epoch in range(1, epochs + 1):
        train_loss, train_acc, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_f1"].append(train_f1)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(
            f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, train_f1={train_f1:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_checkpoint(model, str(best_checkpoint_path), epoch, optimizer=optimizer, scheduler=scheduler)
            print(f"Saved best model checkpoint to {best_checkpoint_path} (val_f1={best_val_f1:.4f})")

    return {
        "best_val_f1": best_val_f1,
        "last_epoch": epochs,
        "history": history,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train deepfake face classifier.")
    parser.add_argument("--root-dir", type=str, required=True, help="Root directory containing train/ and val/ splits")
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--output-path", type=str, default="models/checkpoint.pth")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    result = train(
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
