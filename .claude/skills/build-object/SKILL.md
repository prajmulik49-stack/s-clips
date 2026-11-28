---
name: build-object
description: Build the 3D object sprites (turntable + still + face anchor) for a catalog word. M2 supports the Lathe Kit builder (apple); M4 adds Emoji Toy / Library / Poly Pizza / Primitive.
---
`python cli.py build-object --word a_apple` → `assets/objects/a_apple/{frame_00..23.png,front.png,meta.json}`.
Builder choice is `model_source` in `catalog/words.yaml` (pick order: lathe_kit → emoji_toy → library → polypizza/sketchfab → primitive). New lathe recipes go in `blender/objects/lathe_kit.py` (`RECIPES`). Objects are 1.0 BU tall, base on z=0, front −Y; eyes are NOT baked in (compositor draws them at `meta.face.head_px`). Contact-sheet and approve before queuing batches.
