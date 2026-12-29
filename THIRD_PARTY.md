# Third-party material

The code of this project is under the Apache License 2.0 (`LICENSE`). These parts come from others:

| what | where from | terms |
|---|---|---|
| measured pigment spectra in `data/pigments.csv` | Y. Okumura, "Developing a Spectral and Colorimetric Database of Artist Paint Materials", RIT thesis, 2005; taken from github.com/rubenwiersma/painting_tools, resampled by `tools/import_pigments.py` | MIT, as granted by that repository (text below). The thesis itself was not checked for terms of its own. |
| YuNet face detector, not in this repository, fetched by `make models` | github.com/opencv/opencv_zoo, revision f12e1279 | MIT, (c) 2020 Shiqi Yu |
| Depth Anything V2 Small, not in this repository, fetched by `make models` | huggingface.co/onnx-community/depth-anything-v2-small, revision 4472b736 | Apache 2.0. The larger Depth Anything V2 models have other terms (CC BY-NC 4.0). |
| run-time library inside `tools/replay.wasm` | Emscripten | MIT and University of Illinois/NCSA |
| `photos/collins_large.jpg` | Eileen Collins, astronaut; NASA, commons.wikimedia.org/wiki/File:Commander_Eileen_Collins_-_GPN-2000-001177.jpg | public domain |
| `photos/webb.jpg` | James E. Webb, administrator of NASA, June 1966; NASA, by commons.wikimedia.org/?curid=1157856, reduced | public domain |
| `photos/salomaa.jpg` | Arto Salomaa, mathematician and computer scientist, 2005; photograph by Alexander Okhotin, commons.wikimedia.org/?curid=18674787, reduced | public domain, released by the photographer |

The photographs are free, but the likeness of the persons is not free for advertising.
`data/old_masters.csv` only lists links to pictures on Wikimedia Commons; the pictures are not included.

## Licence of painting_tools

MIT License

Copyright (c) 2025 rubenwiersma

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
