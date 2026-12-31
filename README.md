# oil-painting

Paints a photograph as an oil portrait, one brush stroke at a time, with a physical model of paint.

    make && make models
    ./paint.py photos/webb.jpg --style rembrandt --out out/webb --film 40
    ./paint.py photo.jpg --style rembrandt --support board --strokes 6000

Three photographs to try are in `photos/`: Eileen Collins, James E. Webb and Arto Salomaa.

A portrait with the default 2000 rows and 10000 strokes takes 130 to 160 s on a Ryzen 9 9950X3D, about 480 s with a film.

Needs g++, libpng, Python with OpenCV 5 and numpy, ffmpeg for `--film`, and a browser with WebGPU for the viewer.

## What comes out

`painting.png`, `raking_light.png`, `height.png` (relief; `height.csv` has the heights of its black and white, m), `viewer.html` (turn it, move the lamp, change lamp and varnish),
`film.mp4` (with `--film N`), `stages/` (with `--stages`), `strokes.csv` (each stroke), `piles.csv` (each mixture of tube colours),
`target.png` (what the painter wanted; `--goal` makes only this), `flat.png` (the painting in even light, for the judges).
Also `photo.png` (cropped), `masks.png` (blue: order from far to near, green: the sitter, red: importance), `light.png` (the
lamp), `relief.png`, `over.png`, `cover.png` and `drawn.txt` (what else the painter is given), `strokes.bin`, `object.bin`, `palette.bin` (for the viewer) and `run.json` (options, versions and checksums).

`--crop` bust (default), head or none: the eyes come a little above two fifths of the height; a tall hat or crown, found by the depth map, gets more room above. One sitter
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
- A brush is a bundle of hairs in a ferrule. Each hair has its place, its own paint, the pressure at which it first touches, and a
  tip that trails behind the hand. Flat and filbert are hog bristle, round and rigger sable, soft is badger, and the fan is a spread
  row of separate tufts; `make build/swatches` and `build/swatches data/pigments.csv sheet.png` paint a sheet with all of them.
  The knife is a blade that fills up to its edge and scrapes above it. All of them conserve paint. A clean soft brush smudges: it
  carries wet paint along for a part of its width. Oil makes paint flow, level and shine.
- A lean support (linen, cotton, jute, board, panel, copper, cardboard; primed or `--raw`) and a toned ground lie below. Raw cloth and wood soak up oil: the first
  paint sinks in and goes matte. Paint in oil keeps its volume when it dries; only the toned ground is a wash and loses solvent.

## Palette

- `src/palette.h`: a wooden board, 0.30 m x 0.40 m. Tubes squeeze beads of paint on its rim. For a colour, the solver
  (`src/mixing.h`) gives the recipe, at most four tubes (three in the old styles) and oil; the knife cuts these volumes from the beads and folds them:
  press to half the height, fold over, turn, each time only the strip under the blade. A pile is 20 x 20 columns of 8 layers.
- Few folds (background) leave lamellae of the tube colours, many (face) mix to the end. A brush takes paint off the top of a pile at
  eight places across its width; these are the streaks of the stroke. A try that is wiped off gives its paint back.
- The piles lie in order, the light tints at the left and the darks at the right. There is room for 48. A pile of nearly the wanted colour is used again; the one unused for longest is scraped off.
- `palette.png`, `palette.html` (the palette at the end, in 3D), `paint_used.csv` (m^3 from each tube, on brushes, scraped off,
  left; oil from the dipper; what stayed on the canvas, without the toned ground: the rest is wiped out of the brushes). With `--film` the palette is beside the painting.

## Painter

- `paint.py` finds the face (YuNet), what is near and far (Depth Anything V2) and gives finish to the eyes, mouth, face, sitter.
- The extent of each thing, continued under what stands before it, is measured first. The background is painted once on that
  extent and the sitter on top. Each coat sets before the next: fresh paint may be smoothed with a clean knife or a soft
  brush, dry paint is only ever painted over or varnished, with one exception, in the place of the sitter:
  the palette knife scrapes down the ridges before the first colour, and those of the first coat of the face before the
  modelling. It never scrapes the visible background.
- Order: toned ground, underdrawing, dead colour, then body colour from far to near, big tools before small ones, shadow
  before light, modelling, drawing, glazes, accents, thick lights. Fat over lean is kept for each stroke but the thick
  lights and the paste of the form, which are stiff, lean white. The glaze is wiped while wet and stays in the hollows. All styles share this order.
- Each brush has a goal without what is too thin for it (`src/scales.h`): a median takes a spectacle frame away and leaves the
  skin around it, where a blur would smear it into the skin. The sitter's colours and the background's never mix in it.
- An optimization decides which brush works where on the sitter: for each place the cheapest sequence of brushes, as a shortest path, with the
  strokes as cost against the error that stays. So skin with a frame on it gets the broad brush and then at once the finest one. It is
  decided again before each brush, from what is really on the canvas. Thick lights keep away from finished thin features.
- Thin things of the sitter that stand before the background (loose hair, a spectacle frame, an earring, glints on a lens) are found by
  `outline.py`: how far each point is from the background as it would be without the sitter. The background is painted without them, and
  they are set on top of it at the end, each along its own middle and with a lighter hand the less they cover. Wires, houses and
  horizons are left to the background: they run on into it, or differ in colour, or lie where it is restless.
  `strands.py` traces the loose hairs one by one, joins the pieces of a hair across gaps, and leads each back to the hair on the
  head. A hair is one stroke of a rigger, from the head to its tip; a second one, lighter, goes over a stretch that shines. Faint
  hairs get a paler, oilier mixture. Where the background is full of fine sharp lines itself (a far shore), no hair is traced.
- Long hairs on the head, and the eyes, are strokes thought out beforehand too (`drawn.txt`).
- Eyes (`eyes.py`): the irises are found, their colour (blue, green or brown) is made somewhat stronger than in the photograph,
  light goes through the iris opposite the lamp, and the catchlight comes last. This is an interpretation: in a dark photograph the
  colour is a guess. Irises that are light in the photograph already, as after retouching, get little more. `--eyes` 0 (as they are) .. 1,
  0.75 by default, `--eye-colour` sets the colour, `--irises x,y,x,y` their places.
- Relief built on purpose (`relief.py`, `--relief` 0 .. 2, 1 by default): a bas-relief of what stands out, from the depth map (nose,
  brows, cheeks, jaw, folds, up to about 0.0015 m), is built on the sitter in stiff, lean paste in the tones of the dead colour before
  the body colour: knife, shaving, filling of the hollows. Rims of spectacles, lips, lids and creases of cloth are raised later, in
  their own colour. The knife never shaves off what was built. `relief.png` is the wanted height (red the form, green the
  details). The lamp of the still pictures and of the viewer is on the side from which the painted light comes.
- In two of three paintings, by the seed, one corner is painted so thinly that the cloth shows: `--weave` auto, none or corner.
- Eyes, nose and mouth weigh most in the plan of the brushes and get two passes of fine brushes of their own.
- Noise and false bands of the camera (red against green in the dark, steps of 8 bits) are taken out before the painter looks
  (`cleaning.py`; `--keep-noise` keeps them). Steps between wet strokes are smudged into gradients.
- Each stroke is tried in up to five ways (smaller, thicker, with more oil, with a brush loaded with two tones), judged, and wiped off
  if none helps. `src/judge.h` is the eye: the layers of butteraugli, split into log-polar Gabor bands, with masking and a
  3-norm. Texture can count by its envelope only, so streaks may stand for hair.
- `--strokes` is the budget (10000). It goes where it promises most.
- One lamp from the side models the form (`light.png`): normals come from the depth map. It is strong in the style rembrandt,
  where the ground behind the shaded side of the head is lighter and the contour on that side sinks into it.
- `--style` (see Styles); `--freedom` 0 (the photograph rules) .. 1 (a guideline);
  `--abstraction` of the background.

## Styles

`./paint.py --styles` lists 30. Six are in `src/style.h`: classical, loose, expressive, fauve, rembrandt, vermeer. The other 24 are in
`data/styles.ini`, each a list of what differs from one of the six, so a new style needs no new code:

| style | |
|---|---|
| flemish | oak panel with a white chalk ground, thin glazes, no mark of a brush, clear deep colours before a dark plain ground |
| sfumato | soft smoke-like passages without lines on a poplar panel, brown-green shadows, veils of glaze |
| venetian | coarse linen, red-brown ground, colour in many glazes, broken touches laid with a loose wrist |
| mannerist | figures stretched like flames, acid colours and cold white lights over a dark ground |
| tenebrist | one hard lamp in a black room, few earths, opaque and smooth, hardly any drawing before |
| baroque | oak panel with a streaky grey-brown ground, rosy flesh with blue-grey halftones, long curved juicy strokes |
| spanish | silver-grey air, long thin fluid strokes that fall together at a distance, a few thick touches at the end |
| rococo | pearl and rose on a light ground, feathery small strokes, powder in the shadows, nothing dark |
| neoclassical | drawing first: a clean contour, skin like enamel, cool even light, a slightly longer neck, no visible stroke |
| romantic | storm light: hot against cold, sweeping strokes, bitumen brown depths and glowing glazes |
| realist | heavy earth colours over a dark ground, laid with the palette knife as much as with the brush, no flattery |
| tonalist | one grey harmony, thin dry paint that lets the canvas breathe, soft edges, silence |
| impressionist | white canvas, short wet commas of colour, violet shadows and no black, matte like a chalk drawing |
| pointillist | round dots of few pure colours side by side, mixed by the eye; still contours, an even cool light |
| constructive | form built of small slanted parallel patches, warm planes against cool ones, blue contours found again and again |
| swirling | ropes of thick paint that follow the form and run in rings around the head, blue-green against orange |
| cloisonnist | sackcloth with a thin white ground, flat fields of dull strong colour inside dark blue contours, no cast shadow |
| nabi | bare brown cardboard between dry matte touches, the sitter half lost in a patterned room |
| bravura | few tubes and few strokes: broad flat brushes, wet and sure, sharp accents, no second thought |
| secession | pale flesh in a flat field of golden tiles and rings, thin outlines, a precious square surface |
| elongated | a long neck, a tilted oval head, simple warm planes with one soft contour, chalky paint before a plain wall |
| cubist | the head taken apart into leaning planes, each with its own light, in browns and greys with straight dark edges |
| convulsive | the sitter writhes: twisted drawing, fat red and green paint dragged through itself over a dark ground |
| knife | no brush but for the eyes: slabs of stiff paint laid and scraped with the palette knife on a hard board |

A style is what belongs together, and what is given on the command line goes before it:

- *Drawing* (`distortion.py`): a longer neck or figure, a narrow or leaning head, larger eyes, wavering outlines, facets, flat areas. One map
  from the painting to the photograph, so the depth map and the places of the eyes go along. `--distort` 0 .. 1 turns it down.
- *Support and ground*: linen, cotton, jute (sackcloth), panel (oak, chalk ground), board, copper, cardboard; primed or raw; the colour of the ground.
- *Tubes*: up to 15 names of `data/pigments.csv`; the impressionist has no black and no earths, bravura has four tubes.
- *Hand*: the brush that models, or the knife; its size, length, oil and body; strokes along the form, all in one slope, in eddies, or in rings around
  the head; touches side by side, off in hue to both sides, which the eye mixes; contours.
- *Finish*: glazes, smoothing, varnish, thick paint built on purpose, how much of the cloth stays in view.

They are interpretations of a manner, set by eye from what is generally known, and not measured (only rembrandt was, see below).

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

`make -j6 test` (physics, conservation, rules of the work, determinism, replay of a recording, another grid, the driver), `tools/score.py DIR...` (butteraugli, by the program that
`BUTTERAUGLI` names, and a log-polar Gabor norm; both against the painter's own goal, at a fixed scale, while the painter's judge
works at the scale of each stroke; and the likeness of the forms to the photograph, which the painter does not optimize), `tools/shoot_viewer.py` (the viewer in a headless Chrome).

## Watching it being painted

`viewer.html` has a timeline: *Paint* repeats the painting stroke by stroke while you turn it and move the light, and the
slider goes to any stroke. The strokes are in `strokes.bin` (format: `src/recording.h`); the same C++ engine, compiled to
WebAssembly (`tools/replay.wasm`, made by `make replay` with Emscripten), paints them again in a worker, on a canvas of at
most 1000 rows, so fine detail is softer than in the finished picture shown at the end. `--film N` writes `film.mp4` too.
`build/replay_test DIRECTORY [SHRINK]` compares such a replay with the original painting.

## Licence

Copyright 2026 Jyrki Alakuijala. Apache License 2.0, see `LICENSE`. Data and models of others: `THIRD_PARTY.md`.
