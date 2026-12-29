# oil-painting

Paints a photograph as an oil portrait, one brush stroke at a time, with a physical model of paint.

    make && make models
    ./paint.py photos/collins_large.jpg --out out/collins --film 40
    ./paint.py photo.jpg --style rembrandt --support board --strokes 6000

Needs g++, libpng, Python with OpenCV 5 and numpy, ffmpeg for `--film`, and a browser with WebGPU for the viewer.

## What comes out

`painting.png`, `raking_light.png`, `height.png` (relief), `viewer.html` (turn it, move the lamp, change lamp and varnish),
`film.mp4` (with `--film N`), `stages/` (with `--stages`), `strokes.csv` (each stroke), `piles.csv` (each mixture of tube colours),
`target.png` (what the painter wanted), `flat.png` (the painting in even light, for the judges).

## Paint

- Lengths are in metres, K and S in 1/m, 16 spectral bands from 400 to 700 nm.
- Pigments have measured two-constant Kubelka-Munk spectra (`data/pigments.csv`, source in its head). They were measured in an
  acrylic binder. The absolute scale (S of titanium white = 1e5 1/m) and the absorption of the oil are estimates.
- A pixel has a wet film (thickness of 15 pigments and of the oil), a dry relief, and the spectral reflectance of all that is dry.
  Films over films give glazes. Light spreads sideways in a film by its diffusion length when the film dries.
- Brushes are rows of tufts with their own load and mixture: they deposit, pick up, press down, plough and run dry. The knife is
  a blade that fills up to its edge and scrapes above it. Both conserve paint. Oil makes paint flow, level and shine.
- A lean support (linen, cotton, board; primed or `--raw`) and a toned ground lie below.

## Painter

- `paint.py` finds the face (YuNet), what is near and far (Depth Anything V2) and gives finish to the eyes, mouth, face, sitter.
- The extent of each thing, continued under what stands before it, is measured first. The background is painted once on that
  extent and the sitter on top. Each coat sets before the next: fresh paint may be smoothed with a clean knife or a soft
  brush, dry paint is only ever painted over or varnished.
- Order: toned ground, underdrawing, dead colour, then body colour from far to near, big tools before small ones, shadow
  before light, modelling, drawing, glazes, accents, thick lights. Fat over lean is kept for each stroke.
- Each stroke is tried in up to five ways (smaller, thicker, with more oil, with a brush loaded with two tones), judged, and wiped off
  if none helps. `src/judge.h` is the eye: the layers of butteraugli, split into log-polar Gabor bands, with masking and a
  3-norm. Texture can count by its envelope only, so streaks may stand for hair.
- `--strokes` is the budget (10000). It goes where it promises most.
- `--style` classical, loose, expressive, fauve, rembrandt, vermeer; `--freedom` 0 (the photograph rules) .. 1 (a guideline);
  `--abstraction` of the background.

## Checks

`make test` (physics, conservation, rules of the work, determinism), `tools/score.py DIR...` (butteraugli and a log-polar Gabor
norm), `tools/shoot_viewer.py` (the viewer in a headless Chrome).

## Watching it being painted

`viewer.html` has a timeline: *Paint* repeats the painting stroke by stroke while you turn it and move the light, and the
slider goes to any stroke. The strokes are in `strokes.bin` (format: `src/recording.h`); the same C++ engine, compiled to
WebAssembly (`tools/replay.wasm`, made by `make replay` with Emscripten), paints them again in a worker, on a canvas of at
most 1000 rows, so fine detail is softer than in the finished picture shown at the end. `--film N` writes `film.mp4` too.
`build/replay_test DIRECTORY [SHRINK]` compares such a replay with the original painting.
