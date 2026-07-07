# Project: Ray Audio Learning Audit

## Architecture
This project is an audit of the Ray codebase (examples 1-12) located in `/home/shaolin/Muse/ray_examples` and `src/` to verify compliance with:
- Anyscale Ray documentation (for data preprocessing, training, tuning, and serving)
- `music.pdf` (for curriculum training stages, Gemma 4, Muon optimizer, and bfloat16 precision)
- HuggingFace datasets compatibility using the `hf` CLI.

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| 1 | Initial Exploration | Run `teamwork_preview_explorer` to inspect `music.pdf`, `notebook_audit.txt`, `ray_examples/`, and HuggingFace datasets via CLI. | None | DONE |
| 2 | Codebase Audit & Gap Analysis | Cross-reference notebook contents and `src/` files against `music.pdf` and Anyscale Ray docs. | M1 | DONE |
| 3 | HF Dataset Verification | Confirm compatibility of data loaders with HF bucket formats. | M1 | DONE |
| 4 | Final Report Synthesis | Generate comprehensive audit report documenting findings, discrepancies, and required code changes. | M2, M3 | DONE |

## Code Layout
- Audited notebooks: `/home/shaolin/Muse/ray_examples/*.ipynb`
- Audited scripts: `/home/shaolin/Muse/src/**/*.py`
- Reference documents:
  - `/home/shaolin/Muse/music.pdf`
  - `/home/shaolin/Muse/notebook_audit.txt`
  - `/home/shaolin/Muse/ORIGINAL_REQUEST.md`
