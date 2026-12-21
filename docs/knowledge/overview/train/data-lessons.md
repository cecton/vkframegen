---
title: Training data: what has helped tiny and what has not
summary: Measured lessons on datasets for tiny: variety beats more of one game, RAM bounds dataset size, the ship rule, and why mixing Subnautica 2 in failed.
refs: train/README.md, train/dataset.py, train/train.py, train/compare.py
---

Read this before planning a training round. The numbers are in `train/README.md`, under "Experiments". Venv, roots and resume behaviour are in the child entry.

- **More sessions of one game teach little.** v3 added five Helldivers 2 sessions (1500 windows). From scratch it scored worse than the model trained on one recording (31.14 against 31.84 dB); fine-tuned, it tied. New footage helps when it looks different (contrast, sharpness, colour, HUD), so ask for a few minutes each of other games.
- **Keep a dataset near 340 windows (about 23 GB).** The machine has 31 GB of RAM. A larger set falls out of the page cache, and `train.py` then reads from disk at a seventh of its speed. Training is budgeted in wall-clock time, so that loss is lost learning.
- **Recordings need a steady 120 fps.** `dataset.py` keeps only windows whose four steps all move. The Subnautica 2 recording has 34% repeated frames, and only 110 of its 150 test windows qualified.
- **Ship rule used so far:** a new model must beat the shipped one on the target test set and lose no more than 0.1 dB in any v3 case. v3 is the Helldivers 2 23 Nov session plus Species: Unknown. Rank models with `compare.py` on each root.
- **Subnautica 2 (v4, December 2026) failed to ship.** The shipped `tiny` gains least over the blend there: the footage is soft and low-contrast, which leaves its features weak. It moves less than Helldivers, so speed is not the cause. Two runs on 177 Helldivers and 163 Subnautica windows: a fine-tune of the shipped weights, and one from scratch. Both gained 0.1 to 0.5 dB on Subnautica 2 and lost 0.15 to 0.36 dB on the 23 Nov session. At 62k parameters the network trades one look for the other. Next to try: a wider network, or weighting the Subnautica windows less.
