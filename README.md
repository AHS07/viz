# CADSight

CAD-to-real part availability verification. Given a CAD assembly (JSON parts list, segmentation mask, render) and a real photograph, CADSight reports whether every part is Present, Missing, Uncertain, or Not Verifiable, and produces annotated overlay images.

The system is training-free. It uses SAM 2, DINOv2, and OWLv2 as pretrained feature extractors. No labelled data is needed for new assemblies.

---

## Requirements

- Python 3.11
- NVIDIA GPU with CUDA 12.x, at least 6 GB VRAM (tested on RTX 3050)
- CPU-only mode is supported but slow (~5 min per photo)

---

## Installation

**1. Create a virtual environment**

```
py -3.11 -m venv .venv
.venv\Scripts\activate
```

**2. Install PyTorch with CUDA 12.1**

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**3. Install remaining dependencies**

```
pip install -e ".[dev]"
pip install "git+https://github.com/facebookresearch/sam2.git"
pip install "git+https://github.com/cvg/LightGlue.git"
```

**4. Download SAM 2 weights**

```
python scripts/download_weights.py
```

---

## Usage

**Run a case (all photos)**

```
cadsight run data/cases/case_01
```

**Run a specific photo**

```
cadsight run data/cases/case_01 --photo FG_00.png
```

**GPU or CPU**

```
cadsight run data/cases/case_01 --device cuda
cadsight run data/cases/case_01 --device cpu
```

**Check environment**

```
cadsight check-setup
```

---

## Outputs

Each photo writes four files to `outputs/<case_id>/<photo_stem>/`:

| File | Description |
|---|---|
| `report.json` | Full report: per-part status, score, signal values, timings, peak VRAM |
| `parts.csv` | Table of all parts with status and signal scores |
| `cad_overlay.png` | CAD render with coloured contours per status |
| `real_overlay.png` | Real photo with green/red/amber outlines per part |
| `alignment_overlay.png` | CAD render warped onto the real photo at 50% opacity |

**Status colours**

| Status | Colour |
|---|---|
| Present | Green |
| Missing | Red dashed |
| Uncertain | Amber |
| Not Verifiable | Grey (legend only) |

---

## Data layout

```
data/cases/
  case_01/
    0000.json           CAD part list
    Mask_00_00.bmp      Segmentation mask
    BG_00.png           CAD render
    real/
      BG_00_TestImage.png
      BG_00_TestImage2.png
      BG_00_TestImage3.png
      FG_00.png
    ground_truth.json
  case_02/
    0000.json
    Mask_00_00.bmp
    BG_00.png
    real/
      FG_00.png
    ground_truth.json
```

---

## Test results (RTX 3050, 6 GB)

| Metric | Result |
|---|---|
| Test suite | 85/85 pass |
| Answer key accuracy | 5/5 photos correct |
| Peak VRAM | ~3.4 GB |
| Runtime per photo (warm models) | 10–14 s (first photo ~19 s, JIT warmup) |

**Per-photo results**

| Case | Photo | Expected | Result |
|---|---|---|---|
| case_01 | BG_00_TestImage.png | All present | pass |
| case_01 | BG_00_TestImage2.png | Bolt + washer missing | fail (correct) |
| case_01 | BG_00_TestImage3.png | All present | pass |
| case_01 | FG_00.png | Bolt head missing | fail (correct) |
| case_02 | FG_00.png | Two top bolts missing | fail (correct) |

---

## Project structure

```
src/cadsight/
  config.py           Config loader (configs/default.yaml)
  schemas.py          Pydantic data models
  errors.py           Custom error types
  pipeline.py         End-to-end pipeline orchestration
  cli.py              Typer CLI (cadsight run / check-setup)
  io/                 Input loading and zip extraction
  cad/                Mask decoder, inventory, naming
  real/               Assembly localiser, candidate generation
  align/              Layout aligner, LightGlue refinement
  models/             SAM2, DINOv2, OWLv2, LightGlue wrappers
  verify/             Signal extraction, siblings, fusion, assignment
  viz/                Overlay rendering
  report/             Report writer (JSON, CSV, PNG)
  utils/              GPU retry, timing, logging, geometry
scripts/
  check_setup.py      Verify Python, CUDA, GPU, VRAM
  download_weights.py Download SAM 2 weights
  debug_inventory.py  Save colourised mask and contour overlays
  debug_alignment.py  Save warped CAD overlays for all photos
configs/
  default.yaml        All thresholds, weights, model names
tests/                Unit tests (CPU) and integration tests (GPU)
ps2/                  Architecture document
```

---

## Configuration

All thresholds and weights are in `configs/default.yaml`. Key values:

```yaml
fusion:
  present_threshold: 0.58
  missing_threshold: 0.45
  weights: {sibling: 0.40, shape: 0.25, detect: 0.20, cad: 0.15}
amg:
  use_amg: false        # SAM2 automatic mask generation off by default (OOM risk)
```

---

## Running tests

CPU-only tests (no GPU needed):

```
pytest tests/ -m "not gpu"
```

Full suite including GPU integration tests:

```
pytest tests/
```
