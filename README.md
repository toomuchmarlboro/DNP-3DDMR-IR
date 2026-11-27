# DNP-3DDMR-IR

Can we find a breast tumour using only a thermal camera?

Tumours are slightly warmer than the tissue around them, and some of that heat reaches the skin.
This project takes five infrared photos of a patient's chest, taken from different angles,
and works backwards from the skin temperature to where a tumour could be inside the breast,
and how big it is.

It does this in four steps:

1. **Check the data.** Look at which patients have all five photos, and which are benign or malignant.
2. **Find the breast in each photo.** A U-Net (a type of neural network) draws an outline around the breasts.
3. **Build a 3D breast.** TherMAM-NeRF turns the five outlined photos into a 3D shape with the skin
   temperature painted on it.
4. **Search for the tumour.** A heat simulation (the Pennes bioheat equation, solved with FEM) tries
   different tumour positions and sizes until the simulated skin temperature matches the real one.

The photos come from the public [DMR-IR database](https://visual.ic.uff.br/dmi/).

**Learn more**
- [Thesis presentation (Figma)](https://www.figma.com/deck/7ND55EKb13z5lUEg31ueJo): the whole project in slides
- [Papers and articles consulted (Google Drive)](https://drive.google.com/drive/folders/1s-slTCYFqjQLBiQUScEUyAl3l1V3lPeR?usp=drive_link): the reading list behind the method

**Who's working on this.** The project started as Faiz Akbar Parinduri's thesis. **Zifa ([@difa123](https://github.com/difa123)) now leads the
research**, with Jessie contributing. Faiz will likely keep working on TherMAM-NeRF training (step 3).
This repository is the handoff: everything from the thesis is here, cleaned up so the next phase can start from it.

---

## How to run it

You'll need Linux (or WSL on Windows), [Git LFS](https://git-lfs.com/), [uv](https://docs.astral.sh/uv/)
and [Miniconda](https://docs.conda.io/en/latest/miniconda.html). Type each block into a terminal, in order.

**1. Download the code**
```bash
git lfs install
git clone https://github.com/toomuchmarlboro/DNP-3DDMR-IR.git
cd DNP-3DDMR-IR
```

**2. Install Python packages.** You only do this once. Two environments are needed, because the
heat simulation in step 4 only installs through conda.
```bash
# for steps 1–3
uv venv --python 3.11
uv pip install -r requirements.txt
uv pip install torch torchvision        # for a GPU, get the right command from pytorch.org

# for step 4
conda env create -f environment.yml
```

**3. Check that everything is in place**
```bash
.venv/bin/python config.py
```
Every line should say `ok`. The project comes with one example patient (Patient_159),
so you can try every step straight away.

**4. Download all 137 patients and the U-Net weights** (about 1.6 GB, optional for a first try)
```bash
.venv/bin/python scripts/get_data.py
```
From then on, everything uses the full data automatically.

**5. Open the notebooks in VS Code or Jupyter, in order**

| Step | Open this | Kernel |
|---|---|---|
| 1. Check the data | `notebooks/1_data_verification.ipynb` | `.venv` |
| 2. Find the breast | `notebooks/2_unet_segmentation.ipynb` | `.venv` |
| 3. Build a 3D breast | *a script, see below* | `.venv` |
| 4. Search for the tumour | `notebooks/4_inverse_bioheat.ipynb` | `bioheat` |

You can skip step 3: the trained model is already in `models/`. Training it again takes
a GPU and a few hours:
```bash
.venv/bin/python src/thermamnerf.py
```

To run step 4 on every patient rather than one at a time (it takes a while, so use `tmux`):
```bash
conda activate bioheat
python -u src/run_engine.py --real --all
```

All your results end up in `outputs/`.

---

## What's next

| # | Planned upgrade | Why it matters |
|---|---|---|
| 1 | **Our own patient data** from RSUD dr. Soetomo or RS Universitas Airlangga, Surabaya, with the help of Prof. Imam Susilo | Real, locally collected cases instead of relying only on DMR-IR. This data is collected under ethical clearance, so it **will not be open-sourced**. |
| 2 | **Use the colour (RGB) images too**, not only the radiometric TIFFs | Thermal Cameras capture both white light image and radiometric TIFFs per capture, in that way we have more information per photo (such as shadows which indicates depth in white light pictures), so the 3D breast mesh comes out more accurate |
| 3 | **Capture with a FLIR A70 thermal camera** | Better, consistent photos under our control. Camera software: [CUI_GigEVision](https://github.com/toomuchmarlboro/CUI_GigEVision) |
| 4 | **Train on two RTX 5090 GPUs** | Room for higher-resolution images and finer ray marching, for sharper 3D shapes and temperature maps |
| 5 | **Replace the slow FEM simulation with a PINN** | A physics-informed neural network could make the tumour search much faster than running FEM over and over |
| 6 | **Diversify possible tumor lcoation and characteristics** | We shall no longer explain outputs as coordinates as if the user is also an engineer, but explain it like a doctor, use Prof. Imam's recommendation of tumor quadrant and tumor grading and staging (theres alot of those) |

---

## Want to change something?

Read [docs/contributing.md](docs/contributing.md) first. It covers where everything is,
how to point the code at your own folders, the few rules that keep the results correct,
and how we use Git.

The method for each step is explained in [docs/](docs/).

## Questions or ideas?

For questions about the thesis work, this handoff or TherMAM-NeRF, email Faiz at
[faizakbarparinduri@gmail.com](mailto:faizakbarparinduri@gmail.com). For everything else in the ongoing research, talk to Zifa ([@difa123](https://github.com/difa123)).

## License

The code is open source under the [MIT License](LICENSE): you can use, change and share it freely,
as long as you keep the copyright notice. The patient images belong to the
[DMR-IR database](https://visual.ic.uff.br/dmi/) and follow its own terms. Please cite it if you use them.
