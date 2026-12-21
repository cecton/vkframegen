---
title: Training data: where the files and tools live
summary: Venv, TMPDIR and root layout for the tiny training experiments, and which scripts resume or write results.
refs: train/README.md, train/teacher.py, train/train.py, train/compare.py
---

- Use the venv `~/Recordings/vkfg-train-venv`. Every file goes under `~/Recordings`, with `TMPDIR=~/Recordings/tmp`.
- The experiment roots are `~/Recordings/vkfg/v2`, `v3`, `v4` and `sn2` (an eval root for Subnautica 2). Each root links `rife46` to `../rife46`.
- `teacher.py` resumes after an interruption. `train.py` saves `model.pt` every 1000 steps but writes `result.json` only at the end; `compare.py` reads the model's shape from that file.
