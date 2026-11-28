---
name: add-word
description: Add or edit a word in catalog/words.yaml (id, letter, phonics, category, model source/ref, stock queries, TTS lines) and validate it.
---
Edit `tools/seed_catalog.py` tables (emoji codepoint, `~` prefix = approximate stand-in) and run `python tools/seed_catalog.py` — it validates against `engine/models.py` and rewrites `catalog/words.yaml` keeping stock clips. Check `catalog/emoji_match_report.txt` for unmatched words. id = `<letter>_<slug>`; X end-position words keep `phonics: end-position`.
