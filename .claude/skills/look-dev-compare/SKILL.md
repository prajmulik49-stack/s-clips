---
name: look-dev-compare
description: Compare our render against the reference contact sheets and decide what to fix. Use after any visual change.
---
1. `python cli.py render --target block --draft`
2. `python cli.py sheet out/test_A_block_draft.mp4 --ref reference/block_B_5fps.jpg` → `out/review/*_vs_ref.jpg` (reference on top, ours below, same 8×320×180 layout).
3. Measure, don't eyeball: cap height / baseline / caption size / background RGB (ref stage ≈ 213,227,246) against `reference/*.jpg`.
4. Interactive tweaks via MCP for Blender (look-dev only), then freeze into code (`blender/common.py` LOOK, `engine/compose/stage.py` Layout).
