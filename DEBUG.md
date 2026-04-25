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
