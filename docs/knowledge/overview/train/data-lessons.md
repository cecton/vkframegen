---
title: Training data: what has helped tiny and what has not
summary: Measured lessons on datasets for tiny: more of one game teaches little, training time matters for a mix, augmentation did not help, RAM bounds dataset size, the ship rule.
refs: train/README.md, train/dataset.py, train/train.py, train/compare.py
---

Read this before planning a training round. The numbers are in `train/README.md`, under "Experiments". Venv, roots and resume behaviour are in the child entry.

- **More sessions of one game teach little.** v3 added five Helldivers 2 sessions (1500 windows): from scratch it scored worse than the model trained on one recording (31.14 against 31.84 dB); fine-tuned, it tied. The value of other games is still being measured: at the same 3-hour budget, the Subnautica 2 mix lost 0.17 dB on Species: Unknown at x2.
- **A mix needs proportionally more training time.** On v4 (177 Helldivers 2 and 163 Subnautica 2 windows), 3 hours from scratch (`r0`) lost 0.15 to 0.33 dB on Helldivers 2, which it saw in only half its steps. 6 hours (`r0long`, about 250k Helldivers steps against the old model's 201k) beat the previous model everywhere and shipped: the 62k-parameter network was short of steps; whether capacity also limits it is untested. Its curve still rose at the end.
- **Photometric augmentation did not help.** `train.py --aug 0.5` trailed `r0long` in every case at the same 6-hour budget.
- **Keep a dataset near 340 windows (about 23 GB).** The machine has 31 GB of RAM. A larger set falls out of the page cache and `train.py` reads from disk at a seventh of its speed: lost learning under a wall-clock budget.
- **Recordings need a steady 120 fps.** `dataset.py` keeps only windows whose four steps all move. The Subnautica 2 recording has 34% repeated frames; only 110 of its 150 test windows qualified.
- **Ship rule used so far:** beat the shipped model on the target test set and lose no more than 0.1 dB in any v3 case (the Helldivers 2 23 Nov session plus Species: Unknown). Rank with `compare.py` on each root, then check through the engine with `cargo xtask eval --baseline`.
- **Where `tiny` still loses:** on Subnautica 2 the ring of moving pixels around static ones is 0.7 dB behind LSFG even after `r0long`: the HUD and still-scenery leak, which more footage has not fixed.
