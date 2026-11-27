# DNP-3DDMR-IR — 3D Breast Thermography Reconstruction & Inverse Bioheat

From five 2D infrared (IR) breast images, this project:

1. **segments** the breast in each view (U-Net),
2. **reconstructs** the 3D breast shape and its skin temperature (TherMAM-NeRF),
3. **estimates** where a tumour could be inside the breast by solving the inverse Pennes bioheat
   equation with the finite element method (FEM) and Levenberg–Marquardt (LM) optimisation.

Data: the public [DMR-IR database](https://visual.ic.uff.br/dmi/) (137 patients with all five views).

```
 5 IR views (.tiff)  →  [2] U-Net masks  →  [3] TherMAM-NeRF 3D surface + temperature
                                                     ↓
                               [4] FEM mesh → LM inverse → tumour position / depth / size
```

---

## Quick start (first time, ~15 minutes)

You need: Linux (or WSL), [Git](https://git-scm.com/), [Git LFS](https://git-lfs.com/),
[uv](https://docs.astral.sh/uv/) and [Miniconda](https://docs.conda.io/en/latest/miniconda.html).
Run each block in a terminal, from top to bottom.

**1. Get the code** (Git LFS downloads the model weights)
```bash
git lfs install
git clone https://github.com/toomuchmarlboro/DNP-3DDMR-IR.git
cd DNP-3DDMR-IR
```

**2. Create the two Python environments** (one-time)
```bash
# Stages 1–3: U-Net and NeRF  →  creates .venv/
uv venv --python 3.11
uv pip install -r requirements.txt
uv pip install torch torchvision          # see pytorch.org for the CUDA build that matches your GPU

# Stage 4: FEM (FEniCSx only installs through conda)  →  creates the "bioheat" env
conda env create -f environment.yml
```

**3. Check that everything is found**
```bash
.venv/bin/python config.py
```
Every line should say `ok`. The repo ships with **one sample patient** (`data/sample/`, Patient_159),
so you can run the whole pipeline right away.

**4. Download the U-Net weights and the full cohort** (~1.6 GB, from Hugging Face)
```bash
.venv/bin/python scripts/get_data.py               # weights + all 137 patients
.venv/bin/python scripts/get_data.py --models-only # only the U-Net weights (600 MB)
```
After this, all code uses `data/full/` automatically. Stage 4 on the sample patient works without this step.

**5. Open the notebooks in order** (VS Code or Jupyter) and pick the kernel shown below.

| Notebook | What it does | Kernel |
|---|---|---|
| `notebooks/1_data_verification.ipynb` | Explore the dataset: which patients are complete, benign/malignant split | `.venv` |
| `notebooks/2_unet_segmentation.ipynb` | Train / run the U-Net that masks the breast in each view | `.venv` |
| *Stage 3 is a script* (see below) | Train TherMAM-NeRF (3D shape + temperature) | `.venv` |
| `notebooks/4_inverse_bioheat.ipynb` | Build the FEM mesh for one patient and recover a tumour with LM | `bioheat` |

Stage 3 training (needs a GPU, takes hours, **not needed** to run Stage 4: the trained model is in `models/`):
```bash
.venv/bin/python src/thermamnerf.py                       # 1 GPU
.venv/bin/torchrun --nproc_per_node=2 src/thermamnerf.py  # 2 GPUs
```

Stage 4 for the whole cohort (long; run inside `tmux`):
```bash
conda activate bioheat
python -u src/run_engine.py --list                 # which patients are ready
python -u src/run_engine.py --synthetic --n-scenarios 20
python -u src/run_engine.py --real --all
```

---

## Where things are

```
config.py                    ← ALL paths are defined here (nothing else hard-codes a path)
config.local.example.yaml    ← copy to config.local.yaml to use your own folders
requirements.txt             ← Stages 1–3 (.venv)
environment.yml              ← Stage 4 (conda "bioheat")

notebooks/                   ← start here, run in order
src/                         ← the code the notebooks import
  thermamnerf.py               Stage 3: TherMAM-NeRF training
  run_cohort.py                shared toolbox: dataset, NeRF loading, meshing, FEM helpers
  run_engine.py                Stage 4: LM inverse, batch runner for the cohort
  make_thesis_plots.py, synthetic_recovery_plots.py, display_bioheat.py, visualize_dice_score.py
scripts/
  get_data.py                  download the full cohort + U-Net weights from Hugging Face
  upload_data.py               maintainer only: publish data/full/ + U-Net weights to Hugging Face
models/                      ← trained weights
  unet_fold_{1..5}.pth         U-Net, 5-fold cross-validation (from get_data.py, not in Git)
  thermamnerf_v3.0_best.pth    TherMAM-NeRF thesis model (Stage 3)
  thermamnerf_v2.9_best.pth    NeRF model that produced the Stage 4 thesis results
data/
  sample/                      Patient_159 only (tracked, so the repo works offline)
  full/                        all 137 patients (gitignored, from get_data.py)
  patient_manifest.csv         patient list with labels
results/                     ← thesis results (CSV tables, figures) for reference; do not overwrite
docs/                        ← method write-ups for each stage, thesis chapters, project history
outputs/                     ← everything YOU run writes here (gitignored)
```

### Paths on your own account

You do not need to edit any code. By default:
- data comes from `data/full/` (or `data/sample/` if you have not downloaded the full set),
- results go to `outputs/`.

If your data lives elsewhere (e.g. a shared disk), copy `config.local.example.yaml` to
`config.local.yaml` and set `data_dir`. Or, for one run only:
```bash
DNP_DATA=/path/to/data DNP_OUTPUTS=/path/to/outputs python src/run_engine.py --list
```
In a notebook, use `config.DATA_DIR`, `config.MESH_DIR`, `config.OUTPUT_DIR`, … instead of writing paths.

---

## Rules that keep results correct

- **View order is fixed**: RL, RO, F, LO, LL (−90°, −45°, 0°, +45°, +90°). Changing it breaks Stages 3–4.
- **The NeRF reconstructs both breasts on purpose.** The healthy side is the control for the
  bilateral cost. Do not segment it away.
- **Only use NeRF surface temperatures.** The NeRF interior temperature is not reliable.
- **Fix the tumour heat magnitude, estimate only its geometry.** The magnitude cannot be recovered
  from skin temperature (Bezerra et al. 2013).
- **On real patients use the bilateral (left − right) cost**, not the absolute one. The absolute cost
  pushes the radius to its 40 mm upper bound.

Full method, history of what was tried and why it was dropped: [docs/project_history.md](docs/project_history.md).

---

## Working together (Git)

- `main` is protected: never commit to it directly.
- For each task, make a branch, push it, open a pull request, and ask for review:
  ```bash
  git switch main && git pull
  git switch -c zifa/better-masks        # <your-name>/<topic>
  # ...edit, then:
  git add -p && git commit -m "Improve U-Net masks for lateral views"
  git push -u origin zifa/better-masks
  ```
- Never commit data, meshes (`*.msh`), `*.html` plots, `outputs/` or `.venv/` (`.gitignore` blocks them).
- Commit notebooks **without outputs** (in VS Code: *Clear All Outputs* before saving).
- Only commit a model checkpoint when it replaces one in `models/`.
- The exact thesis version is frozen as the tag `thesis-final` (`git checkout thesis-final`).

## Citation

If you use this code, cite the thesis and the DMR-IR database:
L. F. Silva et al., *A new database for breast research with infrared image*,
J. Med. Imaging Health Inform. 4 (2014) 92–100.
