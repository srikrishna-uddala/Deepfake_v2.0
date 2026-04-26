# Debug Notes

This file records mistakes, debugging notes, and corrective actions taken during development.

- 2026-04-24: Initial project structure created.
- 2026-04-24: Added dataset extraction, face detection, and PyTorch dataset loader modules.
- 2026-04-24: Installed packages: torch, torchvision, opencv-python, pillow, facenet-pytorch.
- 2026-04-24: Added training metrics and checkpoint saving (accuracy + F1) to the trainer.
- 2026-04-24: Added inference module and requirements tracking.
- 2026-04-24: Added checkpoint and input-path validation to inference module.
- 2026-04-26: **BUG FIX**: trainer.py line 249 had KeyError accessing `best_val_acc` instead of `best_val_f1`. Fixed to match the actual return value from the `train()` function.
- 2026-04-26: All packages verified installed and available.
- 2026-04-26: **FEATURE**: Added dataset validation utilities (`dataset_utils.py`) to catch empty datasets early with clear error messages.
- 2026-04-26: **FEATURE**: Added `setup` command to create empty dataset directory structure.
- 2026-04-26: **FEATURE**: Added `validate` command to verify dataset integrity and print statistics.
- 2026-04-26: **FIX**: Added `validate_dataset_structure()` call at the start of `train()` function to prevent cryptic PyTorch DataLoader errors.
- 2026-04-26: **SYNTAX BUG FIX**: trainer.py line 215 had invalid line break `return \n{`. Fixed by moving `{` to the same line as `return` and adding back missing dictionary keys: `best_val_f1`, `last_epoch`, and history spread.

> Future mistakes, fixes, or troubleshooting notes should be appended here.
- Date: 2026-04-26
  Timestamp: 05:02
  Issue: Full pipeline continued to training even when no videos existed in the dataset root, causing a late failure.
  Root cause: `pipeline` command did not validate intermediate outputs after extraction and detection.
  Fix applied: Added fail-fast checks in `main.py` for extracted frame count and detected face crop count with actionable error messages.
  Files modified: `main.py`
  Status: Resolved

- Date: 2026-04-26
  Timestamp: 05:08
  Issue: Face detection crashed with `AttributeError: 'Tensor' object has no attribute 'save'`.
  Root cause: `MTCNN.extract(...)` returned tensor crops, but code assumed PIL images and called `.save()` directly.
  Fix applied: Added tensor-to-PIL conversion before saving face crops in `face_detection.py`.
  Files modified: `preprocessing/face_detection.py`
  Status: Resolved

- Date: 2026-04-26
  Timestamp: 05:13
  Issue: Dataset validation incorrectly reported no images under processed train/val splits.
  Root cause: Validator only counted files directly under class folders and ignored nested per-video directories.
  Fix applied: Switched validation image discovery to recursive search and included `.jpeg` extension support.
  Files modified: `utils/dataset_utils.py`
  Status: Resolved

- Date: 2026-04-26
  Timestamp: 05:18
  Issue: Training crashed with `KeyError: 'fake'` in DataLoader worker.
  Root cause: Dataset class map was built from image parent folder names (video IDs) instead of true labels (`fake`, `real`).
  Fix applied: Built `class_to_idx` from collected labels and added a guard for missing label keys.
  Files modified: `training/dataset.py`
  Status: Resolved
