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
- Tier: frame colour = Lab (a,b) averaged on the four edges, majority vote (Ascended/Elite/Legendary/Mythic), then corner ornaments (top-right + bottom-left) => "+". Stars (Ascended frames only): presence -> count -> colour, cross-checked by the dark bottom bar. SI (ring/wings): 3 steps on a few pixels of the ring region (A wings or not, B 0/10/20 by ring shape incl. the ornament under the ring, C 30/40), models in si_stages.npz, rebuilt by tools/build_si_stages.py from labels (si column). FI (gem, Ascended and above only; below Ascended it is "-"): frame box resized to 200x200, red and gold maps (HSV), matched against weighted masks (fi_masks.npz) at 3 spots (centre / left / right); a spot has a gem when red match >= 0.3 and gold match >= 0.15; left+right -> 9, centre only -> 3, none -> 0. Masks rebuilt by tools/build_fi_masks.py from labels (fi column).

## Adding new screenshots
1. Crop each 5x5 roster tile (frame + ~20px margin) at native resolution; skip Lv.1 icons without stars (not owned) and half-cut rows.
2. Match hero names against `../match/` (grayscale template matching); confirm doubtful ones by eye.
3. Save under `raw/<date>/<acc>/`, run `recognize.py`, compare with the sheet and report differences.
