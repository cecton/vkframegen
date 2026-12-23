# Third-party notices

vkframegen is licensed under MIT OR Apache-2.0 (`LICENSE-MIT`,
`LICENSE-APACHE`). It includes or derives from the third-party work below,
whose notices must travel with it.

## lsfg-vk

`libvkframegen.so` contains a Rust port of the performance-mode (3.1p) backend
of [lsfg-vk](https://lsfg-vk.dev): the engine under `src/fgi/`, and parts of
`src/swapctx.rs`, `src/hooks.rs`, `src/devctx.rs`, `src/mini.rs` and
`src/layer.rs`. lsfg-vk is distributed under the MIT
licence:

```text
MIT License

Copyright (c) 2025 lsfg-vk

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## DXVK's DXBC translator and Khronos headers

`xtask/vendor/dxbc/` holds DXVK's DXBC translator (zlib/libpng), two files of
lsfg-vk (MIT) and Khronos headers (MIT-style, in the files themselves). Their
licences are in [`xtask/vendor/dxbc/LICENSE.md`](xtask/vendor/dxbc/LICENSE.md)
and the file headers. This code is build-time only: `cargo xtask extract` runs
it, and none of it ships in the layer.

## RIFE

The `tiny` network was distilled from RIFE 4.6 of
[Practical-RIFE](https://github.com/hzwer/Practical-RIFE) and follows the
coarse-to-fine design of RIFE's IFNet. Its weights come from this project's own
training; no RIFE weights or code are included. Practical-RIFE is distributed
under the MIT licence:

```text
MIT License

Copyright (c) 2021 hzwer

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Test frames

The frames under `tests/data/tiny/` are crops of a Helldivers 2 recording
(developed by Arrowhead Game Studios, published by PlayStation Publishing LLC),
used for testing only; `fixture.json` names the recording and frame.
vkframegen's licence does not cover them.
