# ingame/ — in-game icon library

Roster-screen icon crops with growth status (frame, ring, stars) for recognition and display.

- `raw/<date>/<acc1|acc2>/<Hero_Name>.png` — native-resolution crops, owned heroes only.
  `manifest.json` next to them: file, name, confirmed, match score, faction tab.
- `labels/<date>.csv` — ground truth per icon: ascension, stars, star colour, engraving, source (image/sheet).
- `config.json` — relative coordinates and colour thresholds for reading stars.
- `recognize.py` — `python3 recognize.py raw/2026-12-16/acc1/Jerome.png` -> stars / colour / engraving.
- `samples/star_bands.png` — what each star count/colour looks like (star band only).

## Star rules (verified on 246 icons, 2026-12-16)
- Star count = Ascended n Star (1-5).
- Star colour = engraving: yellow 0, orange 30, red 60. Measured as Lab *a* (redness) in a small window at each star centre: yellow 121-125, orange 144-147, red 173-180 (threshold 133.5). Tier = frame colour + corner ornaments ("+"). All geometry is relative to the detected frame, so image size does not matter.
- Tier: frame colour = Lab (a,b) averaged on the four edges, majority vote (Ascended/Elite/Legendary/Mythic), then corner ornaments (top-right + bottom-left) => "+". Stars (Ascended frames only): presence -> count -> colour, cross-checked by the dark bottom bar. SI (ring/wings): 3 steps on a few pixels of the ring region (A wings or not, B 0 vs 10-or-20 on 60 Fisher pixels (leave-one-out: 0 errors on 119 SI0 + 47 SI10/20, smallest margin 0.70), C 30/40), models in si_stages.npz, rebuilt by tools/build_si_stages.py from labels (si column). When B says 10 or 20, a fourth step D decides between them on the grayscale diamond of the ornament under the emblem (si_diamond.npz, tools/build_si_diamond.py): per-pixel closeness to the SI20 model weighted by min(d_FI0, d_FI3)^3 (d = SI20-vs-SI10 effect size within each FI group); logit(score) of SI20 icons is ~normal (leave-one-out mean 1.58, sd 0.85): score >= -1.04 (0.1% point) -> 20, score < -1.57 (0.01% point) -> 10, in between -> warning, decided by the usual ring-region score outside the diamond (400 Fisher pixels, nearest SI10/SI20 centre). Leave-one-out on 8 SI10 + 34 SI20 icons: 0 errors, 1 warning (Isabella, correct). FI (gem, Ascended and above only; below Ascended it is "-"): frame box resized to 200x200 Lab; per spot (centre / left / right) one red colour score = edge-distance^2 weighted mean over the gem-shape pixels of exp(-0.5*sum(((Lab-mean)/sigma)^2)) against the gem-present colour model (fi_red.npz, sigma floored at 16, rebuilt by tools/build_fi_red.py from labels (fi column) and the shapes in fi_masks.npz from tools/build_fi_masks.py). logit(score) of gem-present spots is ~normal (mean 1.56, sd 0.61): red >= 0.42 (0.1% point) -> gem, red < 0.33 (0.01% point) -> no gem; only a spot with 0.33 <= red < 0.42 gets the grayscale check: weighted correlation with the gem pattern (fi_gray.npz, tools/build_fi_gray.py; Fisher z ~ normal), correlation < 0.06 (0.01% point) -> no gem, 0.06 to 0.31 (0.1% point) -> gem with a warning, >= 0.31 -> gem. left+right -> 9, centre only -> 3, none -> 0. On 207 labelled Ascended icons: gem-present min 0.56, gem-absent max 0.04.

## Adding new screenshots
1. Crop each 5x5 roster tile (frame + ~20px margin) at native resolution; skip Lv.1 icons without stars (not owned) and half-cut rows.
2. Match hero names against `../match/` (grayscale template matching); confirm doubtful ones by eye.
3. Save under `raw/<date>/<acc>/`, run `recognize.py`, compare with the sheet and report differences.
