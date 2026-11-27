# Working on this project

## Where things are

```
config.py                    all paths are defined here (nothing else hard-codes a path)
config.local.example.yaml    copy to config.local.yaml to use your own folders
requirements.txt             Python packages for steps 1–3 (.venv)
environment.yml              conda environment for step 4 ("bioheat")

notebooks/                   the pipeline, run in order
src/                         the code the notebooks use
  thermamnerf.py               step 3: train TherMAM-NeRF
  run_cohort.py                shared toolbox: dataset, NeRF loading, meshing, FEM helpers
  run_engine.py                step 4: tumour search, batch runner for all patients
  make_thesis_plots.py, synthetic_recovery_plots.py, display_bioheat.py, visualize_dice_score.py
scripts/
  get_data.py                  download all patients + U-Net weights from Hugging Face
  upload_data.py               maintainer only: publish data/full/ + U-Net weights
models/
  unet_fold_{1..5}.pth         U-Net weights (downloaded by get_data.py, not in Git)
  thermamnerf_v3.0_best.pth    TherMAM-NeRF thesis model (step 3)
  thermamnerf_v2.9_best.pth    NeRF model behind the step 4 thesis results
data/
  sample/                      one patient (Patient_159), comes with the repo
  full/                        all 137 patients (from get_data.py, not in Git)
  patient_manifest.csv         patient list with labels
results/                     thesis tables and figures, for reference: don't overwrite
docs/                        method write-ups per step, thesis chapters, project history
outputs/                     everything you run writes here (not in Git)
```

## Using your own folders

You don't need to change any code. By default data comes from `data/full/`
(or `data/sample/` if you haven't downloaded the full set), and results go to `outputs/`.

If your data lives somewhere else, copy `config.local.example.yaml` to `config.local.yaml`
and set `data_dir`. Or for a single run:

```bash
DNP_DATA=/path/to/data DNP_OUTPUTS=/path/to/outputs python src/run_engine.py --list
```

In your own code, use `config.DATA_DIR`, `config.MESH_DIR`, `config.OUTPUT_DIR` and so on
instead of typing paths.

## Things that will quietly break the results

- **Keep the view order** RL, RO, F, LO, LL (−90°, −45°, 0°, +45°, +90°). Steps 3 and 4 depend on it.
- **Keep both breasts in the reconstruction.** The healthy side is what the tumour side is compared against.
- **Only trust the NeRF's skin temperatures**, not the temperatures it predicts inside the breast.
- **Don't try to estimate how much heat the tumour makes.** It can't be recovered from skin
  temperature (Bezerra et al. 2013), so it is fixed and only the tumour's position and size are estimated.
- **On real patients, compare left with right** (the bilateral cost). Fitting one breast on its own
  pushes the tumour radius to its 40 mm limit.

The full story of what was tried and why it was dropped is in [project_history.md](project_history.md).

## Git workflow

- Don't commit straight to `main`. Make a branch for each task, push it, and open a pull request:
  ```bash
  git switch main && git pull
  git switch -c zifa/better-masks        # <your-name>/<topic>
  # ...make your changes, then:
  git add -p
  git commit -m "Improve U-Net masks for lateral views"
  git push -u origin zifa/better-masks
  ```
- Don't commit data, meshes (`*.msh`), `*.html` plots, `outputs/` or `.venv/`. `.gitignore` already blocks them.
- Clear notebook outputs before committing (VS Code: *Clear All Outputs*).
- Only commit a model checkpoint when it replaces one in `models/`.
- The exact thesis version is on the branch `thesis-archive` and the tag `thesis-final`.
