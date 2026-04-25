from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.resnet50_classifier import build_resnet50_binary_classifier


def get_device(use_gpu: bool = True) -> torch.device:
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_image_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def load_model(
    checkpoint_path: str,
    device: torch.device,
    pretrained: bool = False,
    num_classes: int = 2,
    dropout_rate: float = 0.5,
) -> torch.nn.Module:
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(
            f"Checkpoint file not found: {checkpoint_path}. "
            "Please verify the path or train the model first."
        )

    model = build_resnet50_binary_classifier(
        pretrained=pretrained,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        freeze_backbone=False,
    )
    checkpoint = torch.load(str(checkpoint_file), map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def predict_image(
    model: torch.nn.Module,
    image_path: Path,
    transform: transforms.Compose,
    device: torch.device,
    label_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu()
        pred_idx = int(torch.argmax(probs))

    label = label_names[pred_idx] if label_names is not None else str(pred_idx)
    return {
        "image_path": str(image_path),
        "predicted_label": label,
        "predicted_index": pred_idx,
        "confidence": float(probs[pred_idx]),
        "probabilities": [float(p) for p in probs.tolist()],
    }


def predict_directory(
    model: torch.nn.Module,
    input_root: str,
    transform: transforms.Compose,
    device: torch.device,
    label_names: Optional[List[str]] = None,
) -> List[Dict[str, object]]:
    input_root = Path(input_root)
    results: List[Dict[str, object]] = []
    for image_path in sorted(input_root.rglob("*.jpg")):
        results.append(predict_image(model, image_path, transform, device, label_names=label_names))
    return results


def run_inference(
    checkpoint_path: str,
    input_path: str,
    output_path: Optional[str] = None,
    image_size: int = 224,
    use_gpu: bool = True,
    label_names: Optional[List[str]] = None,
) -> List[Dict[str, object]]:
    device = get_device(use_gpu=use_gpu)
    model = load_model(checkpoint_path, device=device)
    transform = build_image_transform(image_size=image_size)
    results = []

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input path not found: {input_path}. Provide an existing image file or directory."
        )

    if input_path.is_dir():
        results = predict_directory(model, str(input_path), transform, device, label_names=label_names)
    else:
        results = [predict_image(model, input_path, transform, device, label_names=label_names)]

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        import json

        with output_file.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run inference on face images using a saved ResNet50 checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--label-names", type=str, default="fake,real")
    args = parser.parse_args()

    label_names = [name.strip() for name in args.label_names.split(",") if name.strip()]
    results = run_inference(
        checkpoint_path=args.checkpoint,
        input_path=args.input_path,
        output_path=args.output_path,
        image_size=args.image_size,
        use_gpu=args.use_gpu,
        label_names=label_names,
    )
    print(json.dumps(results, indent=2))
