"""
Project paths — the ONLY place paths are defined.

Every notebook and script imports from here, so the project runs from any
folder and any user account without editing code.

Defaults (no setup needed):
    data      -> <repo>/data/full     if you ran `python scripts/get_data.py`
                 <repo>/data/sample   otherwise (Patient_159 only, ships with the repo)
    outputs   -> <repo>/outputs       (gitignored)

To use other folders (e.g. data on a shared disk), either
    1. copy config.local.example.yaml to config.local.yaml and edit it, or
    2. set environment variables DNP_DATA / DNP_OUTPUTS.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Make `import run_cohort`, `import run_engine`, ... work from notebooks and scripts.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _local_config():
    path = ROOT / "config.local.yaml"
    if not path.exists():
        return {}
    import yaml
    return yaml.safe_load(path.read_text()) or {}


_cfg = _local_config()


def _pick(env_name, key, default):
    value = os.getenv(env_name) or _cfg.get(key)
    return Path(value).expanduser().resolve() if value else default


_default_data = ROOT / "data" / "full"
if not _default_data.exists():
    _default_data = ROOT / "data" / "sample"

DATA_DIR = _pick("DNP_DATA", "data_dir", _default_data)
OUTPUT_DIR = _pick("DNP_OUTPUTS", "output_dir", ROOT / "outputs")
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"          # tracked thesis results (read-only reference)

# ── Inputs (inside DATA_DIR) ─────────────────────────────────
TIFF_DIR = DATA_DIR / "organized_by_patient"          # raw IR thermograms (.tiff), 5 views/patient
UNET_MASK_DIR = DATA_DIR / "organized_by_patient_unet"  # U-Net breast masks (.png)
GT_MASK_DIR = DATA_DIR / "GroundTruth_Masks"          # manual masks for U-Net training
MESH_DIR = DATA_DIR / "meshes"                        # <pid>.stl and <pid>_3mm.msh
MANIFEST = ROOT / "data" / "patient_manifest.csv"     # DMR-IR patient list + labels (tracked)

# ── Hugging Face dataset holding the full cohort ─────────────
HF_DATASET = "toomuchmarlboro/dnp-3ddmr-ir"

# ── Models ───────────────────────────────────────────────────
UNET_CKPTS = [MODEL_DIR / f"unet_fold_{i}.pth" for i in range(1, 6)]
NERF_CKPT_TRAINED = MODEL_DIR / "thermamnerf_v3.0_best.pth"  # Stage 3 thesis model
NERF_CKPT_STAGE4 = MODEL_DIR / "thermamnerf_v2.9_best.pth"   # used to produce the Stage 4 thesis results

# ── Outputs (inside OUTPUT_DIR) ──────────────────────────────
SEG_OUT = OUTPUT_DIR / "stage2_segmentation"
NERF_OUT = OUTPUT_DIR / "stage3_reconstruction"
BIOHEAT_OUT = OUTPUT_DIR / "stage4_inverse"


def summary():
    """Print where everything is. Run `python config.py` to check your setup."""
    rows = [
        ("DATA_DIR", DATA_DIR), ("TIFF_DIR", TIFF_DIR), ("UNET_MASK_DIR", UNET_MASK_DIR),
        ("MESH_DIR", MESH_DIR), ("MODEL_DIR", MODEL_DIR), ("OUTPUT_DIR", OUTPUT_DIR),
    ]
    for name, path in rows:
        print(f"{name:14s} {'ok     ' if path.exists() else 'MISSING'} {path}")
    if DATA_DIR.name == "sample":
        print("\nUsing the 1-patient sample. For all 137 patients run: python scripts/get_data.py")


if __name__ == "__main__":
    summary()
