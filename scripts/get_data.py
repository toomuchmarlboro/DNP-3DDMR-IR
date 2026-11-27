"""
Download the full DMR-IR cohort (137 patients) into data/full/ and the U-Net
weights into models/, both from Hugging Face.

    python scripts/get_data.py

After it finishes, every notebook and script uses the full cohort automatically
(config.py prefers data/full over data/sample).

What you get (about 0.8 GB for images + masks, more with meshes):
    data/full/organized_by_patient/        IR thermograms, 5 .tiff views per patient
    data/full/organized_by_patient_unet/   U-Net breast masks (.png)
    data/full/GroundTruth_Masks/           manual masks used to train the U-Net
    data/full/meshes/                      <pid>.stl and <pid>_3mm.msh for Stage 4
    models/unet_fold_{1..5}.pth            U-Net weights, 5-fold (600 MB)

Options:
    --no-meshes    skip the meshes (smaller download; Stage 4 rebuilds them from the STL)
    --models-only  only download the U-Net weights
    --dest PATH    download the data somewhere else, then point config.local.yaml data_dir at it
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default=str(config.ROOT / "data" / "full"))
    parser.add_argument("--no-meshes", action="store_true")
    parser.add_argument("--models-only", action="store_true")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("Missing package. Run:  pip install huggingface_hub")

    print(f"Downloading U-Net weights -> {config.MODEL_DIR}")
    snapshot_download(
        repo_id=config.HF_DATASET,
        repo_type="dataset",
        local_dir=str(config.ROOT),
        allow_patterns=["models/*"],
    )
    if args.models_only:
        return

    ignore = ["models/*"] + (["meshes/*.msh"] if args.no_meshes else [])
    print(f"Downloading {config.HF_DATASET} -> {args.dest}")
    snapshot_download(
        repo_id=config.HF_DATASET,
        repo_type="dataset",
        local_dir=args.dest,
        ignore_patterns=ignore,
    )
    print("\nDone. Check with:  python config.py")


if __name__ == "__main__":
    main()
