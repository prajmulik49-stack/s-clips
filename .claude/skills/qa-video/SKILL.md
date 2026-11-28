---
name: qa-video
description: Run integrity QA on a rendered video and inspect its contact sheet before anything goes to out/ready/.
---
`python cli.py qa out/<video>.mp4` (fps, A/V length ≤1 frame, LUFS, clipping) then `python cli.py sheet out/<video>.mp4`. Full gates (OCR of caption letter, CLIP stock check, ΔE, duration 480.000 s, golden re-render) arrive in M7. Run `python -m pytest` for the golden-frame determinism tests.
