---
name: perf-check
description: Measure render speed (fps) and peak RAM on this laptop and project the 8-minute render time.
---
`python cli.py render --target block --workers 2` prints fps + peak RSS (sum over workers); `out/*.perf.json` has details. Projection: 14,400 frames ÷ measured fps. Close other CPU-heavy jobs first (a concurrent batch skews numbers). Encoder comes from `machine.json` (`python cli.py check-machine`).
