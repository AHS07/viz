# memory.md

## Current phase and status

Phases 0-5: COMPLETE.
Phase 6 - Benchmark and Evaluation: Not started.

## Last session

2026-12-08: Repo prep, venv, deps, pre-implementation doc fixes.
2026-12-09: Phases 1-5 complete. 85/85 tests pass. All 5 photos match ground truth.
2026-12-09: Outputs generated for both cases via CLI.
2026-12-09: Repo cleaned. README written. .gitignore updated. memory.md updated.
             Removed: app/ (UI dropped), .agents/ workflow artifacts.
             ps2/ kept — goes to git.

## Next steps

1. Phase 6: Benchmark and Evaluation
   - benchmark/generate.py: inpaint k random visible small parts, seeded LaMa
   - benchmark/run.py: pipeline on all samples, report accuracy/FMR/uncertain rate
   - Generate >= 200 samples across both cases
   - Target: per-part accuracy >= 90%, FMR <= 5%, uncertain rate <= 15%

## Decisions

2026-12-08: Python 3.11, about/ and dataset folder in .gitignore.
2026-12-08: 4 architectural flaws resolved before coding.
2026-12-08: Streamlit UI phases removed; backend-only CLI and outputs.
2026-12-09: transformers pinned to 4.57.6 (5.x requires PyTorch >= 2.6).
2026-12-09: SAM2 must NOT be hard-cast to fp16 (conv dtype mismatch).
2026-12-09: use_amg: false confirmed (OOM at pps=16, 11.5s at pps=8).
2026-12-09: Final thresholds: present=0.58, missing=0.45, max_signal_gap=0.50,
             high_shape_low_cad=0.55, low_shape_gate=0.12, low_cad_gate=0.42.
2026-12-09: Sibling veto: cap sibling at 0.50 when s_cad < 0.55 (nested-part trap).
2026-12-09: Assignment runs regardless of use_amg; IoU-based mask deduplication.
2026-12-09: Timing limit 20s for test (15s PRD + 5s first-call JIT; photos 2-5 ~12s).
2026-12-09: app/ deleted (UI dropped from scope). .agents/ added to .gitignore.

## Open issues and blockers

- simple-lama-inpainting has strict metadata pins (benign, runtime works with newer versions).
- LaMa weights download needed before Phase 6 benchmark generator runs.

## Data facts

Case 01:
- Mask: single-channel BMP, 32 parts, 14 visible, 18 not_verifiable.
- Real photos: BG_00_TestImage.png, BG_00_TestImage2.png, BG_00_TestImage3.png, FG_00.png.
- Ground truth: sv=24+10 missing in photo_02, sv=25 missing in photo_04.

Case 02:
- Mask: Mask_00_00.bmp (JSON declares 0000_00.bmp, resolved by loader). 32 parts, 8 visible.
- Real photo: FG_00.png.
- Ground truth: sv=30+31 missing in photo_01.

## Benchmark and test results

Phases 1-5 (2026-12-09, RTX 3050):
- CPU tests: 71/71 pass
- GPU smoke tests: 7/7 pass, peak VRAM ~3.4 GB
- GPU alignment tests: 2/2 pass, all confidences >= 0.95
- GPU pipeline tests: 5/5 pass, all photos match ground truth
- Total: 85/85 pass, ruff clean

Per-photo pipeline results (warm models):
- case_01/photo_01: pass  — 12 present, 1 missing, 1 uncertain
- case_01/photo_02: fail  — sv=24+10 correctly missing
- case_01/photo_03: pass  — all present
- case_01/photo_04: fail  — sv=25 correctly missing, washer present
- case_02/photo_01: fail  — sv=30+31 correctly missing

AMG profiling (RTX 3050, 4032x3024): pps=32 OOM, pps=16 OOM, pps=8 → 11.5s. use_amg: false.
