"""
Maintainer only: publish data/full/ and models/unet_fold_*.pth to the Hugging Face dataset repo.

One-time setup:
    pip install huggingface_hub
    hf auth login                 # paste a token with "write" access

Then:
    python scripts/upload_data.py            # creates the dataset repo if needed, uploads data/full/
    python scripts/upload_data.py --private  # same, but the dataset is private
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

DATASET_CARD = """---
license: other
pretty_name: DNP-3DDMR-IR processed DMR-IR cohort
---
# DNP-3DDMR-IR — processed DMR-IR cohort

Processed subset of the DMR-IR breast thermography database
(Visual Lab, Universidade Federal Fluminense: https://visual.ic.uff.br/dmi/),
used by https://github.com/toomuchmarlboro/DNP-3DDMR-IR.

| Folder | Content |
|---|---|
| `organized_by_patient/<pid>/<benign or malignant>/` | 5 IR views per patient (.tiff, °C) |
| `organized_by_patient_unet/` | U-Net breast masks (.png) |
| `GroundTruth_Masks/` | manual masks used to train the U-Net |
| `meshes/` | TherMAM-NeRF surface (`<pid>.stl`) and 3 mm tetrahedral mesh (`<pid>_3mm.msh`) |
| `models/` | U-Net weights, 5-fold cross-validation (`unet_fold_{1..5}.pth`) |

Download with `python scripts/get_data.py` from the code repository.
Cite the original DMR-IR database when using this data.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(config.ROOT / "data" / "full"))
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    src = Path(args.src)
    if not (src / "organized_by_patient").exists():
        sys.exit(f"{src} does not look like the dataset folder (no organized_by_patient/).")

    api = HfApi()
    api.create_repo(config.HF_DATASET, repo_type="dataset", private=args.private, exist_ok=True)
    (src / "README.md").write_text(DATASET_CARD)
    api.upload_large_folder(repo_id=config.HF_DATASET, repo_type="dataset", folder_path=str(src))
    api.upload_folder(repo_id=config.HF_DATASET, repo_type="dataset", folder_path=str(config.MODEL_DIR),
                      path_in_repo="models", allow_patterns=["unet_fold_*.pth"])
    print(f"Uploaded -> https://huggingface.co/datasets/{config.HF_DATASET}")


if __name__ == "__main__":
    main()
