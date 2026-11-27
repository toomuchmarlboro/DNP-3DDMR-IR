# Data

| Folder | In Git? | Content |
|---|---|---|
| `sample/` | yes | Patient_159 only, so the pipeline runs right after cloning |
| `full/` | no (gitignored) | all 137 patients; download with `python scripts/get_data.py` |
| `patient_manifest.csv` | yes | DMR-IR patient list with benign / malignant labels |

Both `sample/` and `full/` have the same layout:

```
organized_by_patient/<Patient_ID>/<benign|malignant>/   5 IR views, .tiff (temperature in °C)
    Right Lateral (90°).tiff, Right Oblique (45°).tiff, Anterior (Front).tiff,
    Left Oblique (45°).tiff, Left Lateral (90°).tiff
organized_by_patient_unet/<Patient_ID>/<label>/          U-Net breast mask per view (.png)
GroundTruth_Masks/<Patient_ID>/<label>/                  manual masks (U-Net training; full/ only)
meshes/<Patient_ID>.stl                                  TherMAM-NeRF breast surface
meshes/<Patient_ID>_3mm.msh                              3 mm tetrahedral FEM mesh (built from the .stl)
```

Code never uses these paths directly. It reads them from `config.py`
(`config.TIFF_DIR`, `config.UNET_MASK_DIR`, `config.GT_MASK_DIR`, `config.MESH_DIR`).

Source: DMR-IR database, Visual Lab, Universidade Federal Fluminense — https://visual.ic.uff.br/dmi/
