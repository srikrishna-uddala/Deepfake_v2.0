# Deepfake Video Detection Pipeline

A local, production-ready PyTorch pipeline for deepfake detection dataset preparation and face extraction.

## Project Structure

- `data/` - dataset storage and intermediate outputs
- `models/` - model definitions and saved checkpoints
- `preprocessing/` - frame extraction and face detection pipelines
- `training/` - dataset classes and training utilities
- `utils/` - helper utilities
- `app/` - application and inference modules
- `main.py` - CLI entrypoint for dataset preparation tasks

## Installed Packages

The project depends on the following open-source Python libraries:

- `torch`
- `torchvision`
- `opencv-python`
- `Pillow`
- `facenet-pytorch`

> Whenever new packages are installed, update this section and add the package to `requirements.txt`.

## Usage

### Setup (Optional helper)

If you want empty train/val class folders created first:

```bash
python main.py setup --root-dir data --splits train,val --classes real,fake
```

This creates:
- `data/train/real/`
- `data/train/fake/`
- `data/val/real/`
- `data/val/fake/`

Then, populate these folders with face images (`.jpg`, `.jpeg`, or `.png`), including nested subfolders if needed.

### Validate Dataset

Verify your dataset is properly structured:

```bash
python main.py validate --root-dir data --train-split train --val-split val
```

This prints:
- Total sample counts
- Per-class counts
- Error if any split is empty
- Supports nested image folders under each class

### Extract frames from raw videos:

```bash
python main.py extract --dataset-root data/raw --output-root data/frames --fps 1
```

### Detect faces and save crops:

```bash
python main.py detect --input-root data/frames --output-root data/faces --use-gpu --image-size 224
```

### Run full pipeline (extract -> detect -> train):

```bash
python main.py pipeline --dataset-root data --frames-root data/frames --faces-root data/processed --use-gpu --epochs 5
```

The pipeline fails fast if:
- no videos are found in `--dataset-root`
- no frames are produced in `--frames-root`
- no face crops are produced in `--faces-root`

### Train the deepfake classifier:

```bash
python main.py train --root-dir data/processed --train-split train --val-split val --batch-size 16 --epochs 5 --lr 2e-4 --use-gpu --output-path models/checkpoint.pth
```

The trainer logs validation metrics each epoch, including `accuracy` and `F1`, and saves the checkpoint with the best validation F1.

### Run inference on face crops:

```bash
python main.py infer --checkpoint models/checkpoint.pth --input-path data/faces --output-path inference_results.json --use-gpu --label-names fake,real
```

### Inspect the dataset loader:

```bash
python main.py dataset --root-dir data --split train --augment
```

## Notes

- The current pipeline uses `MTCNN` for face detection and is optimized for GPU when available.
- Keep package versions in sync by updating `requirements.txt` after adding dependencies.
- `requirements.txt` is the canonical dependency list for this project.
- Use `DEBUG.md` for logging mistakes, fixes, or notes during development.

## Expected Dataset Layout

### Raw videos for extraction

- `data/train/fake/*.mp4`
- `data/train/real/*.mp4`
- `data/val/fake/*.mp4`
- `data/val/real/*.mp4`

### Processed faces for training

- `data/processed/train/fake/<video_name>/face_*.jpg`
- `data/processed/train/real/<video_name>/face_*.jpg`
- `data/processed/val/fake/<video_name>/face_*.jpg`
- `data/processed/val/real/<video_name>/face_*.jpg`
