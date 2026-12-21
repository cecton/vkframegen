---
title: train/: PyTorch side of the tiny network
summary: TinyIFNet model, dataset windows, RIFE 4.6 distillation, training, export to tiny_weights.rs and the parity fixture.
refs: train/README.md, train/student.py, train/dataset.py, train/teacher.py, train/train.py, train/export.py, train/fixture.py, train/compare.py, train/probes.py, train/common.py, train/models/tiny.pt
---

`train/` trains `tiny` by distillation from RIFE 4.6. `train/README.md` is the guide and model card.

- `student.py`: `TinyIFNet`, which the shaders in `shaders/fgi/src/tiny.rs` mirror pass for pass, including the `static_copy` and `static_occlude` switches.
- `dataset.py`: turns recordings into 5-frame windows. `teacher.py`: RIFE's targets for each timestep case. `common.py`: warp, teacher loader, PSNR.
- `train.py`: writes a run's `model.pt` and `result.json`. `compare.py` and `probes.py` score checkpoints and find where they lose to RIFE.
- `export.py`: writes a checkpoint to `shaders/fgi/src/tiny_weights.rs`. `fixture.py`: writes `tests/data/tiny/`. After retraining, run both together, or `tiny_parity` fails.
- `models/tiny.pt`: the shipped checkpoint, with its log in `models/result.json`.

Datasets and the teacher are not in the repository: `--root` defaults to `VKFG_TRAIN_ROOT`. On the developer's machine everything lives under `~/Recordings`.
