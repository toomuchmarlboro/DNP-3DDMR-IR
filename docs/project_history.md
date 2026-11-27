> **Note:** this is the original thesis README, kept for the method history.
> Paths to legacy code (`UNET_Segmentation/`, `TherMAM-NeRF/`, PINN versions, …) refer to the
> git tag `thesis-final`: run `git checkout thesis-final` to see them. The current layout is in the main [README](../README.md).

# 3D Breast Thermography Reconstruction & Inverse Bioheat

This repository documents a multi-stage research pipeline that reconstructs breast **shape and surface temperature** from multi-view thermographic images, and then estimates deep-tissue **tumour parameters** (position, depth, size) from that reconstruction by solving the inverse Pennes bioheat problem.

This README is written as a handoff document for future contributors, especially Zifa and Jessie. It explains what the **current** pipeline does, what **previous** approaches existed and **why each was superseded**, and how the pieces connect.

The project is guided by the canonical five-view acquisition protocol:

* Frontal: 0°
* Right oblique: +45°
* Left oblique: -45°
* Right lateral: +90°
* Left lateral: -90°

The sign convention above is used throughout the repository and matches the paper-aligned registration notes in the reconstruction code.

---

## Current Pipeline at a Glance

```
16-bit thermal TIFFs
        │
        ▼
 U-Net breast-region segmentation  ──►  binary masks
        │
        ▼
 TherMAM-NeRF (thermal neural field)  ──►  watertight BILATERAL geometry (both breasts, STL)  +  per-vertex surface temperature
        │
        ▼
 FEM-FEM inverse bioheat (FEniCSx grid search + Nelder-Mead, BILATERAL-asymmetry cost)  ──►  tumour depth z_t, radius r_t
        │
        ▼
 Lateral pin from IR hot-spot centroid  ──►  tumour lateral (x, y) position
```

The inverse cost is a **left–right (bilateral) asymmetry** comparison: the healthy breast is a built-in control whose subtraction cancels the common-mode model-mismatch. This is what makes real-data depth/radius *identifiable* — an absolute-temperature cost collapses the radius to its bound (see "Cost-function progression" below).

The **active** components are: preprocessing + U-Net (masks), TherMAM-NeRF (reconstruction), and the FEM-FEM inverse bioheat (`mukhmetov_recover.py`, `run_cohort.py`). PINN variants (v1, v3, Mukhmetov-PINN) are under "Previous Work" as documented negative results — each entry explains why it was superseded.

### Status & headline results (2026-06-17)

The full **122-patient cohort** (96 benign, 26 malignant — the complete usable DMR-IR set) is processed. Two-sided result:

- **Positive (significant):** the *model-free* bilateral asymmetry |A| is higher in malignancy — benign median **1.37 °C** vs malignant **1.56 °C**, **Mann–Whitney U p = 0.0088 (two-sided), 0.0044 (one-sided)**; survives Bonferroni across the 5 metrics tested.
- **Negative (rigorously characterised):** the inverse *geometry* (depth/radius) does **not** separate the classes (all p > 0.3), and the radius rails — the **depth–size degeneracy published by Jahani et al. (2023)**, reproduced here, not a bug.
- **Numerics verified:** the FEM solver converges optimally (CG/GAMG, ~17 iterations independent of mesh) and the skin signal is mesh-converged at 3 mm (<0.01 °C change through 1.0 mm refinement) — so the ~5 °C model-mismatch is BC physics, not a numerical artefact.
- **BCs are literature-standard:** identical to Jahani et al. 2023 (37 °C chest wall, Robin $h{=}10$, $T_\infty{\approx}21$ °C, Gautherie law); our 3D mesh (587 k elements) is ~56× finer than their 2D study.

Full detail and statistics: [docs/Stage4_InverseBioheat.md](Stage4_InverseBioheat.md) §0, §2.5, §6.5, §7.3. Dataset funnel (268→137→122) and FEM-input checklist: [notebooks/1_data_verification.ipynb](notebooks/1_data_verification.ipynb).

---

## Foundational Stages (still used)

### 1. Preprocessing — [watershed_background_removal.py](watershed_background_removal.py)

Removes the background from organized thermograms via watershed segmentation, producing binary masks and optional radiometric masked arrays that preserve thermal values while zeroing the background. All later stages assume the breast region is isolated from room background and imaging artifacts.

### 2. U-Net breast-region segmentation

A **semantic segmentation** U-Net delineates the breast region from single-channel thermal images. Its binary masks are the backbone input for everything downstream: they define the **silhouette contours** the reconstruction consumes, and they isolate the **region of interest**, removing background thermal noise before bioheat analysis. Source notebook: [UNET_Segmentation_newest.ipynb](<UNET_Segmentation/Masking and Segmentation/UNET_Segmentation_newest.ipynb>); trained checkpoints in [UNET_Segmentation/HybridPlan/](UNET_Segmentation/HybridPlan/). Full write-up: [docs/Stage2_UNet_Segmentation.md](Stage2_UNet_Segmentation.md).

* **Input / normalisation:** 16-bit calibrated TIFFs resized to $256\times256$ (area interpolation to preserve thermal energy), min–max normalised $m_{i,j} = (P_{i,j}-\min P)/(\max P-\min P)$ so kernels learn morphology invariant to the patient's absolute baseline temperature.
* **Ground truth:** manual polygon annotation (`MANUAL MASKING.ipynb`) with anatomical priors — exclude neck/upper torso, truncate at the lateral fold (no axillary leakage), trace the inframammary fold — rasterised with `cv2.fillPoly`. 162 samples split 78 % train / 22 % test.
* **Augmentation:** horizontal flip ($p=0.5$, applied to image+mask) and brightness jitter $\gamma\sim U[0.8,1.2]$ (image only, to simulate ambient thermal variation).
* **Architecture:** 4-level encoder–decoder U-Net with skip connections (contracting path for semantic context, expanding path for precise localisation), Kaiming/He initialisation.
* **Loss:** hybrid $\mathcal{L} = 0.6\,\mathcal{L}_{\text{BCE}} + 0.4\,\mathcal{L}_{\text{Dice}}$ — BCE for smooth pixel-level gradients, soft Dice for class-imbalance robustness (small breast regions in lateral views).
* **Training:** AdamW ($\eta_0=3\times10^{-4}$, weight decay $10^{-4}$), `ReduceLROnPlateau`, early stop ≈ epoch 40. **Test Dice $0.8935 \pm 0.0542$.**
* **Inference:** sigmoid + threshold 0.5, then keep the largest connected component (a breast is one continuous mass), and Canny edge detection isolates the silhouette boundary. The checkpoint is used **frozen** at runtime by the reconstruction stage to generate masks on demand.

---

## Current Work: TherMAM-NeRF Thermal Neural Field

Reconstruction has progressed from mask-based occupancy (BreastNet3D, see Previous Work) to **TherMAM-NeRF**, a neural radiance-style field that learns *both* breast geometry and a continuous surface-temperature field from the five aligned IR views. Code lives in [TherMAM-NeRF/](TherMAM-NeRF/); the current stable training script is [thermamnerf_v2.9.py](TherMAM-NeRF/thermamnerf_v2.9.py).

* A **Siamese encoder** fuses the five-view IR + mask inputs into per-view features; a **ThermamNeRF MLP** decodes a volumetric field giving, at each point, an occupancy density `sigma` and a temperature `T`.
* Geometry is extracted by **marching cubes** on the `sigma` grid (128³), repaired to a watertight mesh with trimesh, and exported as STL.
* The temperature field is sampled onto the surface vertices to produce a per-vertex **surface IR map** (`T_measured`).

**Why TherMAM-NeRF replaced BreastNet3D for this project:** the bioheat stage needs a per-surface-vertex *temperature*, not just a silhouette. BreastNet3D learns geometry from binary masks only and discards the thermal signal during reconstruction. TherMAM-NeRF jointly learns geometry and temperature, which is exactly the input the inverse-bioheat solver consumes.

**What the downstream solver trusts:** TherMAM-NeRF produces a *volumetric* temperature field, but only its **surface** values are used. A NeRF trained on outside-in IR views cannot observe the breast interior — its interior temperature is an unconstrained extrapolation. The bioheat solver therefore consumes the reliable **surface** output and lets physics determine the interior.

---

## Current Work: FEM-FEM Inverse Bioheat

The goal is a **screening** estimate of a tumour's **position, depth, and size** inside the reconstructed breast, by coupling the NeRF surface temperature to the **Pennes bioheat equation**:

$$ \nabla\cdot(k\nabla T) + \omega_b c_b (T_a - T) + Q_m + Q_{tumour} = 0 $$

The current implementation is [mukhmetov_recover.py](TherMAM-NeRF/mukhmetov_recover.py) (synthetic validation) and [run_cohort.py](src/run_cohort.py) (real cohort). Full write-up: [docs/Stage4_InverseBioheat.md](Stage4_InverseBioheat.md).

### Why PINN variants failed (documented negative results)

Three PINN formulations were tried before reaching the current approach:

1. **PINN v1 (free 5-param):** tumour source escapes to skin boundary; $Q_{max}$ frozen at init (unidentifiable from surface — Bezerra et al. 2013).
2. **PINN v3 (forward-matching):** 6-layer Tanh MLP saturates at **7.3 °C BC-fitting RMSE** on synthetic data. Tumour signal is 0.67 °C → SNR 0.09:1. Cost surface flat even on ideal self-consistent data; planted tumour unrecoverable.
3. **Mukhmetov-PINN (Dirichlet-skin):** same Tanh saturation floor; tumour gradient invisible.

All three share the same root cause: a deep Tanh network cannot represent the bioheat field accurately enough for a 0.67 °C tumour perturbation to be detected.

### The FEM-FEM fix

Replace the PINN with **FEniCSx itself** as the forward model inside the optimiser:

| | PINN (all variants) | FEM-FEM |
|---|---|---|
| Forward model noise | 7.3 °C (Tanh saturation) | ~0.001 °C (FEM precision) |
| Tumour signal | 0.67 °C | 0.67 °C |
| SNR | **0.09:1 — undetectable** | **670:1 — trivial** |

### Algorithm

* **Fixed:** lateral $(x_0,y_0)$ from IR hot-spot centroid (top 10 % warmest vertices); magnitude $Q_0(r_t)$ from Gautherie law.
* **Optimised:** $(z_t, r_t)$ only (2 DOF).
* **Cost:** **bilateral asymmetry** — $J=\text{mean}((A_\text{FEM}-A_\text{IR})^2)$ on the affected breast, where $A(\mathbf{v})=T(\mathbf{v})-T(\text{mirror}(\mathbf{v}))$ subtracts the contralateral breast. Cancels the common-mode mismatch floor *and* removes the radius rail (a cross-midline source cancels in $A$ and earns no reward).
* **Step 1:** coarse 5×4 grid = 20 FEM solves.
* **Step 2:** Nelder-Mead refine (≤30 iterations) from grid best.
* **Mesh:** generated once from TherMAM-NeRF STL via Gmsh, reused across all evaluations.

### Cost-function progression (why bilateral)

On real data the *cost function*, not the forward model, decides whether geometry is identifiable:

| Cost | Patient_1 $r_{hat}$ | Cohort behaviour | Verdict |
|---|---|---|---|
| Absolute skin MSE | 40.0 mm (rail) | 6/6 at upper bound — radius abused as heating knob ($Q\propto r^3$) | degenerate |
| Mean-centred MSE | 40.0 mm (rail) | both bounds, flat cost surface | degenerate |
| **Bilateral asymmetry** | **20.4 mm (interior)** | unique interior minimum | **identifiable** |

(Baselines preserved under `results/raw_baseline/` and `results/mean_centered_baseline/`.)

### Synthetic validation (Patient_1, bilateral cost)

9 scenarios (3 depths × 3 radii), run under the **same bilateral cost used on real data**:

| Depth range | r = 8 mm | r = 14 mm | r = 20 mm |
|---|---|---|---|
| Deep (z = −61.9 mm) | 0.20 % / 0.22 % | 0.09 % / 0.02 % | 0.07 % / 0.00 % |
| Mid (z = −38.0 mm) | 0.39 % / 0.76 % | 0.28 % / 0.09 % | 0.04 % / 0.05 % |
| Shallow (z = −14.1 mm) | 0.47 % / 0.04 % | 0.57 % / 0.06 % | 0.41 % / 0.00 % |

*(depth err % / radius err %)* — **mean 0.28 % / 0.14 %**, max 0.57 % / 0.76 %; no single outlier (shallow tumours run slightly higher in depth error). Cost → machine zero in every scenario.

### Numerical verification (solver + mesh convergence)

A standalone check ([convergence_test2.py](TherMAM-NeRF/convergence_test2.py)) confirms each FEM solve is itself correct, evaluated at a fixed 8 000-point probe across meshes:

* **Solver:** CG/GAMG reaches `CONVERGED_RTOL` ($10^{-10}$) in **16–23 iterations** at every resolution, iteration count flat across a 54× DOF range — mesh-independent multigrid, no silent failure.
* **Mesh:** probe-mean skin temperature stable at **24.56 ± 0.01 °C**; RMS change between successive meshes shrinks 38.9 → 35.2 → 24.3 → **9.5 m°C** (4.0 → 1.0 mm) — converged well before the 3 mm production setting. The 0.01 °C wobble is ~300× below the 5 °C mismatch, so that mismatch is BC physics, not discretisation.

Figures: `results/thesis_figures/fig7_fem_convergence.png`, `fig8_konvergensi_mesh.png`.

### Full cohort results (122 patients)

Complete usable DMR-IR set, 96 benign / 26 malignant (`results/cohort_femfem_ALL122.csv`):

| Metric | Benign median | Malignant median | p (Mann–Whitney U) |
|---|---|---|---|
| Depth $\hat z$, Radius $\hat r$, cost, FEA residual | — | — | all **> 0.3** (no separation) |
| **\|A\| bilateral asymmetry** (model-free) | **1.37 °C** | **1.56 °C** | **0.0088** two-sided / **0.0044** one-sided |

The inverse *geometry* carries no class information (radius rails in both classes — the published depth–size degeneracy). The *bilateral asymmetry* the pipeline extracts **does** separate the classes, significantly. Figure: `results/thesis_figures/fig9_asimetri_bilateral.png`.

### Honest scope

Bilateral subtraction cancels the **common-mode** model-mismatch floor (4.5–5.6 °C, shared by both reconstructed breasts), exposing the real ~2 °C left–right asymmetry — flipping the SNR that defeated the absolute-cost formulations. This establishes **identifiability** (a unique interior depth/radius minimum, validated end-to-end on synthetic data), **not absolute accuracy**: DMR-IR has no co-registered MRI/CT, so real-patient depth/radius cannot be checked against truth, and residual non-tumour tissue asymmetry bounds the fit. Mukhmetov et al. (2025) report 18.67 % radius error (depth unverifiable) on one real patient using a 3D scanner and single-breast model; we reach identifiability from **2D IR alone** by turning the second breast into the control their setup lacks. Lateral position, per-patient `mirror_snap` symmetry quality, and FEA residuals are reportable across the cohort.

### Running

```bash
PYTHON=/path/to/miniconda3/envs/bioheat/bin/python
cd TherMAM-NeRF

# Synthetic validation (9 scenarios, Patient_1) — bilateral cost
$PYTHON -u mukhmetov_recover.py --idx 0 | tee mukhmetov_syn.log

# Real cohort — balanced 40 patients, 2-GPU split (separate tmux panes)
CUDA_VISIBLE_DEVICES=0 $PYTHON -u mukhmetov_recover.py --real --subset 40 \
    --stride 2 --offset 0 --out results/femfem_gpu0.csv | tee femfem_gpu0.log
CUDA_VISIBLE_DEVICES=1 $PYTHON -u mukhmetov_recover.py --real --subset 40 \
    --stride 2 --offset 1 --out results/femfem_gpu1.csv | tee femfem_gpu1.log

# Merge + plot after both finish
$PYTHON -u mukhmetov_recover.py --plot-csv results/cohort_femfem_all.csv
```

### Outputs

* Synthetic (under `TherMAM-NeRF/PINNpdeSolver/results/`): `mukhmetov_recovery.csv`, `mukhmetov_recovery.png` (planted-vs-recovered scatter), `mukhmetov_error_breakdown.png` (bar + heatmaps); `{Patient_ID}/{Patient_ID}_syn.stl` / `.msh`.
* Real cohort (under `results/stage4_inverse/cohort/`): `femfem_gpu{0,1}.csv` → merged `cohort_femfem_all.csv` with `patient_id, label, x0_mm, y0_mm, z_hat_mm, r_hat_mm, grid_cost, final_cost, fea_mean_residual, fea_max_residual, n_fem_evals`; `cohort_femfem_results.png` (6-panel by-class figure); `cohort_femfem_summary.csv`; per-patient `{Patient_ID}_fea_vs_ir.html` and `{Patient_ID}_tumor_localisation.html`.
* Cost-function baselines retained for comparison: `results/raw_baseline/`, `results/mean_centered_baseline/`.
* Full 122-patient cohort: `results/cohort_femfem_ALL122.csv`, `results/asymmetry_ALL.csv` (model-free |A| signal); thesis figures under `results/thesis_figures/` (`fig7`/`fig8` convergence, `fig9` asymmetry p=0.0044, `fig1…6` dataset verification); reproducible verification in [notebooks/1_data_verification.ipynb](notebooks/1_data_verification.ipynb).

---

## Previous Work

These components shaped the project and are kept for reference, but are **not on the current path**. Each notes why.

### Classical 2.5D geometric reconstruction — [KPE_Current.ipynb](UNET_Segmentation/KPE_Current.ipynb)

A structured geometric pipeline: extract anatomical curves and anchor points from five-view masks, register them in a common coordinate system, and loft a breast surface from ordered geometry. It defines the project's anatomical logic (view interpretation, contour ordering, pivot mapping).

**Why superseded:** contour extraction and keypoint/curve matching are brittle across patients, views, and image quality — small segmentation errors or a mislabeled view break the registration. Learned reconstruction (below) was adopted to remove this fragility.

Phases, for the record:
1. **Segmentation & refinement** — U-Net silhouette + morphological cleanup.
2. **Inframammary fold extraction** — trace and order the lower boundary into a continuous polyline.
3. **Anatomical keypoint extraction** — anchors $P1,P2,P3$. Frontal/oblique: $P2=\arg\min y,\ P1=\arg\max x,\ P3=\arg\min x$; lateral views use the rotated-axis convention.
4. **3D geometric transformation** — rigid rotation about $Y$ relative to pivot $P2$: $x_{rot}=x'\cos\theta,\ z_{rot}=-x'\sin\theta$.
5. **B-spline fitting** — degree-4 smoothing of each lifted curve.
6. **Visualization & lofted surface** — assemble boundary curves into a surface.

### Exploratory representation learning — [CNNVAE_test.py](CNNVAE_test.py)

A convolutional variational autoencoder for thermal images with latent sampling and t-SNE tools.

**Why superseded:** this was a feasibility experiment to see whether thermal images support latent representation learning. It was never a production reconstruction component and led into, rather than being part of, the shape-reconstruction work.

### Learned 3D occupancy reconstruction — BreastNet3D (v4 → v5)

[breastnet3d_v4.ipynb](UNET_Segmentation/3DBreastnet/breastnet3d_v4.ipynb) and the upgraded [breastnet3d_v5.ipynb](UNET_Segmentation/3DBreastnet/breastnet3d_v5.ipynb) encode five-view binary masks into a latent vector, decode a $128^3$ occupancy volume, and render differentiable projections back into the five views for self-supervised training.

* **Differentiable projection:** $Projection(h,w) = 1 - \exp\left(-\sum_d V_{rot}(d,h,w)\right)$ over a rotated volume.
* **Loss:** Dice between projections and target masks, $\mathcal{L}_{Dice}(P,T) = 1 - \frac{2\sum (P\cdot T)}{\sum P^2 + \sum T^2 + \epsilon}$.
* **v5 improvements:** `DoubleConv3D` blocks, gradient checkpointing, strict patient curation (122 complete sets from 137). Reported val Dice ≈ 0.848, HD95 ≈ 12.46.
* It also included a post-hoc **thermal overlay** (Sec 2.2.5): view-angle estimation by Dice minimisation, ray-cast visibility, absolute-temperature sampling from RAW `.tiff`, KNN gap-filling, and Gaussian pre-smoothing before marching cubes.

**Why superseded:** BreastNet3D reconstructs *geometry from silhouettes only* and discards the IR signal during reconstruction; its temperature was a post-hoc projection, not a learned field. The bioheat stage needs a jointly-learned surface temperature, so reconstruction moved to **TherMAM-NeRF**. BreastNet3D remains the reference for the occupancy/projection formulation and the asymmetry features.

### Legacy inverse PINN v1 — [PINN_Pipeline.py](UNET_Segmentation/PINNpdeSolver/PINN_Pipeline.py)

A multi-start inverse PINN that tried to estimate $(x_t, r_t, Q_{max})$ jointly with an Adam→L-BFGS scheme, plus dolfinx FEM verification.

**Why superseded:** learns tumour magnitude $Q_{max}$ as a free parameter — unidentifiable from surface data (Bezerra et al. 2013, confirmed on DMR-IR). Free source also escapes to skin boundary. Replaced by PINN v3.

### Forward-matching PINN v3 — [Thermamnerf_PINN_v3.ipynb](TherMAM-NeRF/Thermamnerf_PINN_v3.ipynb)

PINN used as a *forward* solver inside a depth-radius grid search. Fixed magnitude (Gautherie), lateral pinned to IR hot-spot, Nelder-Mead minimising mean-centred skin pattern mismatch.

**Why superseded:** 6-layer Tanh MLP saturates at 7.3 °C BC-fitting RMSE on synthetic data. Tumour signal 0.67 °C → SNR 0.09:1. Cost surface nearly flat even on self-consistent synthetic data; planted tumour unrecoverable. Replaced by FEM-FEM inverse.

### Mukhmetov-PINN — [run_cohort.py](src/run_cohort.py) `--method mukhmetov` (PINN variant)

Dirichlet skin BC, single Adam optimisation of $(z_t, r_t)$, 70 % tumour-biased collocation resampling. Addressed collocation sparsity but not Tanh saturation. Same 7.3 °C floor, same 0.09:1 SNR. Replaced by FEM-FEM inverse.

---

## Mathematical Notes

### Rotation matrix
Both the geometric and learned pipelines rotate about the $Y$ axis:

$$
R_y(\theta) =
\begin{bmatrix}
\cos\theta & 0 & \sin\theta & 0 \\
0 & 1 & 0 & 0 \\
-\sin\theta & 0 & \cos\theta & 0
\end{bmatrix}
$$

### Asymmetry feature
A left-right asymmetry score from the binary volume (used in the BreastNet3D feature export):

$$
Asymmetry_{LR} = \frac{|V_{left} - V_{right}|}{V_{left} + V_{right} + \epsilon}
$$

### Tumour magnitude vs. size (current bioheat stage)
The Gautherie doubling-time relation fixes the tumour metabolic heat from its size, removing the unidentifiable magnitude DOF: $Q_m\,\tau = C$ with $C = 3.27\times10^6$ W·day/m³, and $D = 0.01\,e^{[0.002134(\tau-50)]}$.

---

## Output Artifacts

From preprocessing & U-Net: binary masks (PNG, mirroring the TIFF hierarchy), masked radiometric arrays, dataset distribution plots, U-Net checkpoints in `UNET_Segmentation/HybridPlan/`.

From BreastNet3D (previous): `3dbreastnet_best.pth`, `training_history.png`, per-patient `.npy` volumes, angle `.json`, projection comparison images, asymmetry feature CSVs.

From TherMAM-NeRF + PINN v3 (current): see the "Outputs" list under PINN v3 above — watertight STL/MSH, trained weights, the $J(\text{depth},\text{radius})$ cost surface, interactive HTML viewers, and per-patient position/depth/size.

---

## Practical Notes for Future Contributors

Zifa and Jessie: the main things to preserve are the **view convention** and **patient grouping** logic — most reconstruction errors come from mislabeled views, incomplete patient sets, or changing the angle sign convention mid-workflow.

* Keep the five-view ordering fixed as RL, RO, F, LO, LL unless you update every dependent stage.
* Keep the angle convention consistent with the repository notes and paper-aligned registration.
* The U-Net masks are the foundation — if you change the segmentation checkpoint, re-verify that mask generation stays compatible with reconstruction (it is consumed frozen at runtime).
* For the bioheat stage, two rules carry the method: (1) **fix the tumour magnitude, estimate only geometry** — magnitude is unidentifiable from the surface (Bezerra 2013); (2) on real data use the **bilateral asymmetry cost**, not absolute or mean-centred MSE — only the left–right difference cancels the common-mode model-mismatch and keeps the radius off its bound. The single-breast assumption (absolute cost) silently rails the radius to 40 mm; this was the main methodological trap.
* The NeRF reconstructs **both breasts** — this is required, not incidental: the contralateral breast is the control for the bilateral cost. Do not segment it away.
* The NeRF interior temperature is not trustworthy — only use its surface values downstream.

---

## Suggested Workflow

To run the **current** pipeline end-to-end:

1. Run [watershed_background_removal.py](watershed_background_removal.py) for background-cleaned inputs, and generate breast masks with the frozen U-Net ([UNET_Segmentation_newest.ipynb](<UNET_Segmentation/Masking and Segmentation/UNET_Segmentation_newest.ipynb>)).
2. Train / load the thermal neural field with [thermamnerf_v2.9.py](TherMAM-NeRF/thermamnerf_v2.9.py) to obtain geometry + surface temperature.
3. Run the FEM-FEM inverse: `python -u mukhmetov_recover.py --idx 0` for synthetic validation (9 scenarios, one patient), then `python -u mukhmetov_recover.py --real --subset 40 --stride 2 --offset {0,1}` (2-GPU split) for the real cohort under the bilateral cost.

To understand the **history / methodology** (not the active path):

4. [KPE_Current.ipynb](UNET_Segmentation/KPE_Current.ipynb) — classical geometric reconstruction and the project's anatomical logic.
5. [breastnet3d_v5.ipynb](UNET_Segmentation/3DBreastnet/breastnet3d_v5.ipynb) — learned occupancy reconstruction and asymmetry features.
6. [CNNVAE_test.py](CNNVAE_test.py) — exploratory latent-space experiment.

---

## DMR-IR Dataset

Dataset verification is captured in [datasettest.ipynb](<Previous Works (VAE, legacy stuff, misc)/datasettest.ipynb>): streaming metadata from `SemilleroCV/DMR-IR` via the Hugging Face `datasets` library without downloading the full 5 GB, and programmatically extracting/verifying the `ClassLabel` categories for downstream classification/labeling.

---

## Selected References

* Olzhas Mukhmetov et al. (2025), *Non-Invasive Breast Cancer Detection Using Physics-Informed Neural Networks with Thermal Imaging and 3D Patient-Specific Breast Models* — the closest method to the v3 inverse (fixes magnitude, estimates geometry).
* Olzhas Mukhmetov et al. (2023), *Physics-Informed Neural Network for Fast Prediction of Temperature Distributions in Cancerous Breasts* — PINN as a forward bioheat solver.
* L.A. Bezerra (2013), *Estimation of breast tumor thermal properties using infrared images* — FEM-in-loop inverse + the sensitivity analysis showing magnitude/perfusion are unidentifiable from the surface.
* F. Jahani, M. Shafieian, M. Nabaei (2023), *Estimation of Size and Depth of a Breast Tumor Using Thermal Analysis; A Numerical Study*, IEEE ICBME — axisymmetric FEM with the same Pennes BCs and Gautherie law; explicitly reports the depth–size degeneracy and proposes the hotspot half-width `L` as a second feature. Validates our boundary conditions and frames our radius rail as a known limit.
* M. Gautherie (1980/1983), tumour doubling-time vs. metabolic-heat relation used to fix $Q$ from size.
* Arka Prabha Saha (2023), *3D-BreastNet: A Self-supervised Deep Learning Network for Reconstruction of 3D Breast Surface from 2D Thermal Images*.
* Gleidson M. Costa (2023), *Modeling the 3D Breast Surface Using Thermography*.
* Thaweesak Trongtirakul (2023), *Automated tumor segmentation in thermographic breast images*.
* AAT Standard of Breast Thermography; HIKMICRO Pocket Series 2 Datasheet.
* DMR-IR dataset — https://huggingface.co/datasets/SemilleroCV/DMR-IR

---

## Repository Files Worth Reading First

**Current path:**
* [mukhmetov_recover.py](TherMAM-NeRF/mukhmetov_recover.py) — FEM-FEM inverse bioheat, synthetic validation
* [run_cohort.py](src/run_cohort.py) — real patient cohort runner (`--method mukhmetov`)
* [thermamnerf_v2.9.py](TherMAM-NeRF/thermamnerf_v2.9.py) — thermal neural field reconstruction
* [UNET_Segmentation_newest.ipynb](<UNET_Segmentation/Masking and Segmentation/UNET_Segmentation_newest.ipynb>) — breast-region segmentation (foundational)

**History / methodology:**
* [breastnet3d_v5.ipynb](UNET_Segmentation/3DBreastnet/breastnet3d_v5.ipynb) — learned occupancy reconstruction
* [KPE_Current.ipynb](UNET_Segmentation/KPE_Current.ipynb) — classical geometric reconstruction
* [CNNVAE_test.py](CNNVAE_test.py) — exploratory latent-space experiment
* [view_patient_tiffs.py](UNET_Segmentation/3DBreastnet/view_patient_tiffs.py) — CLI for viewing absolute per-patient temperatures
