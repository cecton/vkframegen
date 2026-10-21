# Vendored DXBC translator

`cargo xtask extract` turns the `RCDATA` resources of Lossless Scaling's DLL
into SPIR-V with DXVK's DXBC translator. This directory is the source of that
translator, built with the system C++ compiler; nothing here ships in the layer.

| path | from | upstream |
|---|---|---|
| `include/`, `src/` (except `src/extract/`) | DXVK's `dxbc` library | [PancakeTAS/dxbc](https://github.com/PancakeTAS/dxbc) 78ab59a, as vendored by lsfg-vk |
| `include/extract/trans.hpp`, `src/extract/trans.cpp` | [PancakeTAS/lsfg-vk](https://github.com/PancakeTAS/lsfg-vk) 7e1d461 and 728626d | MIT |
| `translate.cpp` | written for this repository | — |

Unmodified from upstream except `translate.cpp`, which is the command-line
front end around `Extract::translateShader`. `LICENSE.md` holds the licence of
the DXBC sources (zlib/libpng), and below it the MIT licence of lsfg-vk's two
files, copied from lsfg-vk's `LICENSE.md`.
