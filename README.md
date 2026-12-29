# oil-painting

Paints a photograph as an oil portrait, one brush stroke at a time, with a physical model of paint.

    make && make models
    ./paint.py photos/webb.jpg --style rembrandt --out out/webb --film 40
    ./paint.py photo.jpg --style rembrandt --support board --strokes 6000

Three photographs to try are in `photos/`: Eileen Collins, James E. Webb and Arto Salomaa.

Needs g++, libpng, Python with OpenCV 5 and numpy, ffmpeg for `--film`, and a browser with WebGPU for the viewer.

## What comes out

`painting.png`, `raking_light.png`, `height.png` (relief; `height.csv` has the heights of its black and white, m), `viewer.html` (turn it, move the lamp, change lamp and varnish),
`film.mp4` (with `--film N`), `stages/` (with `--stages`), `strokes.csv` (each stroke), `piles.csv` (each mixture of tube colours),
`target.png` (what the painter wanted; `--goal` makes only this), `flat.png` (the painting in even light, for the judges).
Also `photo.png` (cropped), `masks.png` (blue: order from far to near, green: the sitter, red: importance), `light.png` (the
lamp), `strokes.bin`, `object.bin`, `palette.bin` (for the viewer) and `run.json` (options, versions and checksums).

`--crop` bust (default), head or none: the eyes come a little above two fifths of the height; tall hats need `none`. One sitter
is supported, the largest face. Without a face there is no crop and no lamp, and the finish goes to the middle. Photographs with
a colour profile (Display P3 and others) are converted to sRGB.

## Paint

- Lengths are in metres, K and S in 1/m, 16 spectral bands from 400 to 700 nm.
- Pigments have measured two-constant Kubelka-Munk spectra (`data/pigments.csv`, source in its head). They were measured in an
  acrylic binder. The absolute scale (S = 1e5 1/m, near lead white; modern titanium white hides about four times better) and the
  absorption of the oil are estimates.
- Lead white, lead-tin yellow, vermilion, red lake, smalt and bone black, in the palettes rembrandt and vermeer, are not measured:
  `tools/period_pigments.py` estimates them from the measured paints.
- A pixel has a wet film (thickness of 15 pigments and of the oil), a dry relief, and the spectral reflectance of all that is dry.
  Films over films give glazes. Light spreads sideways in a film by its diffusion length when the film dries.
- Brushes are rows of tufts with their own load and mixture: they deposit, pick up, press down, plough and run dry. The knife is
  a blade that fills up to its edge and scrapes above it. Both conserve paint. Oil makes paint flow, level and shine.
- A lean support (linen, cotton, board; primed or `--raw`) and a toned ground lie below.

## Palette

- `src/palette.h`: a wooden board, 0.30 m x 0.40 m. Tubes squeeze beads of paint on its rim. For a colour, the solver
  (`src/mixing.h`) gives the recipe, at most four tubes (three in the old styles) and oil; the knife cuts these volumes from the beads and folds them:
  press to half the height, fold over, turn, each time only the strip under the blade. A pile is 20 x 20 columns of 8 layers.
- Few folds (background) leave lamellae of the tube colours, many (face) mix to the end. A brush takes paint off the top of a pile at
  eight places across its width; these are the streaks of the stroke. A try that is wiped off gives its paint back.
- The piles lie in order, the light tints at the left and the darks at the right. There is room for 48. A pile of nearly the wanted colour is used again; the one unused for longest is scraped off.
- `palette.png`, `palette.html` (the palette at the end, in 3D), `paint_used.csv` (m^3 from each tube, on brushes, scraped off,
  left). With `--film` the palette is beside the painting.

## Painter

- `paint.py` finds the face (YuNet), what is near and far (Depth Anything V2) and gives finish to the eyes, mouth, face, sitter.
- The extent of each thing, continued under what stands before it, is measured first. The background is painted once on that
  extent and the sitter on top. Each coat sets before the next: fresh paint may be smoothed with a clean knife or a soft
  brush, dry paint is only ever painted over or varnished, with one exception, in the place of the sitter:
  the palette knife scrapes down the ridges before the first colour, and those of the first coat of the face before the
  modelling. It never scrapes the visible background.
- Order: toned ground, underdrawing, dead colour, then body colour from far to near, big tools before small ones, shadow
  before light, modelling, drawing, glazes, accents, thick lights. Fat over lean is kept for each stroke but the thick
  lights, which are stiff, lean white. The glaze is wiped while wet and stays in the hollows. All styles share this order.
- Each brush has a goal without what is too thin for it (`src/scales.h`): a median takes a spectacle frame away and leaves the
  skin around it, where a blur would smear it into the skin. The sitter's colours and the background's never mix in it.
- An optimization decides which brush works where on the sitter: for each place the cheapest sequence of brushes, as a shortest path, with the
  strokes as cost against the error that stays. So skin with a frame on it gets the broad brush and then at once the finest one. It is
  decided again before each brush, from what is really on the canvas. Thick lights keep away from finished thin features.
- Thin things of the sitter that stand before the background (loose hair, a spectacle frame, an earring, glints on a lens) are found by
  `outline.py`: how far each point is from the background as it would be without the sitter. The background is painted without them, and
  they are set on top of it at the end, each along its own middle and with a lighter hand the less they cover. Wires, houses and
  horizons are left to the background: they run on into it, or differ in colour, or lie where it is restless.
- Each stroke is tried in up to five ways (smaller, thicker, with more oil, with a brush loaded with two tones), judged, and wiped off
  if none helps. `src/judge.h` is the eye: the layers of butteraugli, split into log-polar Gabor bands, with masking and a
  3-norm. Texture can count by its envelope only, so streaks may stand for hair.
- `--strokes` is the budget (10000). It goes where it promises most.
- One lamp from the side models the form (`light.png`): normals come from the depth map. It is strong in the style rembrandt,
  where the ground behind the shaded side of the head is lighter and the contour on that side sinks into it.
- `--style` classical, loose, expressive, fauve, rembrandt, vermeer; `--freedom` 0 (the photograph rules) .. 1 (a guideline);
  `--abstraction` of the background.

## Old masters

The style rembrandt was set by the statistics of 39 portraits by Rembrandt, Titian, van Dyck, Velazquez and others
(`data/old_masters.csv`, measured by `tools/old_masters.py`; quartiles of Oklab values over the pictures):

| | portraits |
|---|---|
| lightness, darkest 1 % / median | 0.13-0.19 / 0.22-0.33 |
| lightness of the ground behind the head | 0.22-0.36 |
| fall of the light over that ground | 0.06-0.13 |
| light side of the face less shaded side | 0.04-0.16 |
| b (yellow) of the flesh | 0.053-0.069 |
| scatter of hue in the ground | 0.002-0.005 |

## Words

- *Toned ground*: a thin colour over the white priming. *Dead colour*: the first lay-in, values only, in umber, black and white.
- *Body colour*: opaque paint. *Glaze*: transparent colour in much oil over dry paint. *Impasto*: paint so thick that it stands up.
- *Fat over lean*: no layer has less oil than the one below, or it cracks.
- *Finish*: how far a place is worked out; the importance map. *Freedom*: how far the picture may go from the photograph.

## Checks

`make test` (physics, conservation, rules of the work, determinism), `tools/score.py DIR...` (butteraugli, by the program that
`BUTTERAUGLI` names, and a log-polar Gabor norm; both against the painter's own goal, at a fixed scale, while the painter's judge
works at the scale of each stroke), `tools/shoot_viewer.py` (the viewer in a headless Chrome).

## Watching it being painted

`viewer.html` has a timeline: *Paint* repeats the painting stroke by stroke while you turn it and move the light, and the
slider goes to any stroke. The strokes are in `strokes.bin` (format: `src/recording.h`); the same C++ engine, compiled to
WebAssembly (`tools/replay.wasm`, made by `make replay` with Emscripten), paints them again in a worker, on a canvas of at
most 1000 rows, so fine detail is softer than in the finished picture shown at the end. `--film N` writes `film.mp4` too.
`build/replay_test DIRECTORY [SHRINK]` compares such a replay with the original painting.

## Licence

Copyright 2026 Jyrki Alakuijala. Apache License 2.0, see `LICENSE`. Data and models of others: `THIRD_PARTY.md`.
