---
name: render-letters
description: Render glossy 3D letter sprites (light passes) for one or more fonts/glyphs via Blender, resumably. Use when adding a font, re-rendering after a look change, or starting the overnight full set.
---
1. `python cli.py build-assets --what legibility --fonts <id>` (OCR gate; review `out/review/anchors_<id>.png`, add forced fails to `catalog/legibility_overrides.json`).
2. Start small and time it: `python cli.py build-assets --what letters --fonts nunito,lilita --glyphs AaBbIi` (~6 s/view on this laptop, EEVEE).
3. Full overnight set: `python cli.py build-assets --what letters --fonts all --glyphs all` — resumable; progress in `assets/letters/_progress.json`. Safe to Ctrl-C and re-run.
4. Look-dev changes go through `python tools/lookdev_letters.py --variants "a=light=0.75" "b=coat=0.6"`, then freeze values in `blender/common.py` (`LOOK`). Never re-tune in production scripts.
5. Check `python cli.py build-assets --what sheets` → `out/review/*.png`. Glyph dirs are `U_A` / `L_a` (Windows is case-insensitive).
