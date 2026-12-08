# LLM Usage Log

Each significant use of an LLM tool, as required by the course (Section 6).

| Date | Member | Tool | What we asked | How we used / changed the answer |
|------|--------|------|---------------|----------------------------------|
| 2026-11-20 |  | Claude Code | Set up the repository skeleton (folders, `environment.yml`, `.gitignore`, README/LLM_USAGE templates, empty notebooks) | Used as the starting structure; all analysis and content written by the team |
| 2026-12-08 | Phạm Tấn Nhật Thịnh | Claude Code | Review the research questions against the brief (D1–D6, ML rules); write data download script (`src/data_sources.py`) and helper modules (`src/cleaning.py`, `features.py`, `stats_utils.py`, `viz.py`); rewrite README and regenerate notebook skeletons | Questions revised after review (causal wording removed, Q5 adds municipal/coop utilities, Q1 adds within-maker control). Helpers must be read and explained by each owner before use; analysis text is written by the owners |
| 2026-12-08 | Phạm Tấn Nhật Thịnh | Claude Code | Write the exploration part of Notebook 01 (sections 2.1–2.6, summary and preprocessing plan) | Used as a reference draft; numbers checked against the executed outputs and reviewed by the owner. Q1 wording updated after finding that every BEV of model year ≥ 2022 has range = 0 |
| 2026-12-08 | Phạm Tấn Nhật Thịnh | Claude Code | Compare our use of auxiliary data with other groups in the class sheet; switch census data from ACS 2017 (Kaggle mirror) to ACS 2024 5-year (Census Reporter API); write the "Why auxiliary datasets" section | Adopted because ACS 2024 matches the EV snapshot period and the 2020 tract IDs (100% join instead of 69%). Loader definitions in `src/features.py` reviewed by the owner |
| 2026-12-08 | Phạm Tấn Nhật Thịnh | Claude Code | Plan and write the Q6 ML notebook (`03_ml_question.ipynb`): feature table, year-based CV, baseline + two models, test evaluation, error analysis, permutation importance and write-up | Used as a reference draft; design choices (no model year, threshold from CV, model chosen on CV not test) and all numbers to be checked and explained by the owner |
