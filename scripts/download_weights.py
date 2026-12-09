"""Download model weights for SAM 2.1 Hiera Small.

DINOv2 and OWLv2 weights are fetched automatically by transformers on first use.
LightGlue/SuperPoint weights are fetched automatically by the lightglue package.
Only SAM2 requires a manual download because it uses a local checkpoint path.

Usage:
    python scripts/download_weights.py
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_WEIGHTS_DIR = Path(__file__).parent.parent / "weights"

_SAM2_DOWNLOADS = [
    ("facebook/sam2.1-hiera-small", "sam2.1_hiera_small.pt"),
    ("facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt"),
]


def download_sam2_weights() -> None:
    """Download SAM 2.1 checkpoint files from HuggingFace.

    Downloads sam2.1_hiera_small.pt (and tiny variant) into the weights/
    directory. Already-downloaded files are skipped.
    """
    from huggingface_hub import hf_hub_download

    _WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    for repo_id, filename in _SAM2_DOWNLOADS:
        dest = _WEIGHTS_DIR / filename
        if dest.exists():
            print(f"Already present: {dest}")
            continue
        print(f"Downloading {filename} from {repo_id} ...")
        hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(_WEIGHTS_DIR))
        print(f"Saved to: {dest}")


def download_all_weights() -> None:
    """Download all weights that require manual fetching.

    DINOv2 and OWLv2 are downloaded automatically by transformers on first use.
    LightGlue/SuperPoint are downloaded automatically by the lightglue package.
    Only SAM2 checkpoints need a manual download.
    """
    download_sam2_weights()
    print("All weights ready.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_all_weights()
