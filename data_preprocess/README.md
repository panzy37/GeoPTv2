# Data Preprocessing

Here we detail the downstream physics simulation data and its preprocessing scripts.

## NASA-CRM

Download data from Case 4 - NASA CRM in this [Google Drive](https://drive.google.com/drive/folders/1KhoZiEHlZhGI8omMwHrp2mZRKGiSAydO)

```bash
python data_preprocess/NASACRM_process.py \
  --train_h5 ./nasa_crm/trainingData_NASA-CRM.h5 \
  --test_h5  ./nasa_crm/testData_NASA-CRM.h5 \
  --outdir ./nasa_npys
```

## AirCraft

```bash
python data_preprocess/AirCraft_process.py \
  --hf_repo GeoPT/Downstream_Physics_Simulation \
  --hf_subdir AirCraft \
  --outdir ./aircraft_npys \
  --pattern "*0.h5" \
  --seed 42
```

## DTCHull

```bash
python data_preprocess/DTCHull_process.py \
  --hf_repo GeoPT/Downstream_Physics_Simulation \
  --hf_subdir DTCHull \
  --outdir ./dtchull_npys \
  --i_start 1 \
  --i_end 130
```

## Car-Crash

```bash
python data_preprocess/CarCrash_process.py \
  --hf_repo GeoPT/Downstream_Physics_Simulation \
  --hf_subdir Car_Crash \
  --outdir ./car_crash_npys \
  --train_start_index 0 \
  --test_start_index 97 \
  --shuffle --seed 42
```

## DrivAerML

Download full data from [Huggingface](https://huggingface.co/datasets/neashton/drivaerml) (31TB).
For the default GeoPT DrivAerML split (`ntrain=100`, `ntest=20`), the true minimum is the 120 used runs, roughly 6TB of raw boundary+volume files:

```bash
bash scripts/data/download_drivaerml_120runs.sh
```

If you use the upstream loader unchanged, set `MODE=loader` to download all 127 hard-coded runs because the loader currently reads every listed run before slicing train/test:

```bash
MODE=loader bash scripts/data/download_drivaerml_120runs.sh
```

By default, the script writes data and Hugging Face cache under `/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data`.
It defaults to `HF_ENDPOINT=https://hf-mirror.com` and downloads exact files one by one to avoid `snapshot_download` repo-tree proxy failures. If your site requires the official endpoint, override it:

```bash
HF_ENDPOINT=https://huggingface.co bash scripts/data/download_drivaerml_120runs.sh
```

For paper-compatible DrivAerML preprocessing, first convert raw `.vtp` / `.vtu.*.part` files into the `Surface_data` / `Volume_data` `part0.npy` layout expected by `DrivAerML_process.py`, then run `DrivAerML_process.py`:

```bash
RUN_IDS=1 REPO_ROOT=$(pwd) yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_official_127runs.sh
```

After `run_1` succeeds, preprocess the 127-run loader set:

```bash
REPO_ROOT=$(pwd) yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_official_127runs.sh
```

The paper-compatible output is `/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data/drivAerml_npys_official`. Training scripts default to this directory. To preprocess only the true 120-run default split, override `MODE`:

```bash
MODE=used REPO_ROOT=$(pwd) yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_official_127runs.sh
```

The default preprocessing uses `PART0_MODE=full` and `SAMPLE_MODE=stratified`, which keeps both surface and volume points in each 70000-point sample. Do not use `PART0_MODE=full` with `SAMPLE_MODE=tail`, because the surface points can fill all 70000 retained rows and drop the volume field.

The older `DrivAerML_raw_process.py` script is a direct raw-to-`x/y` shortcut. It is useful for quick smoke tests, but it does not match the repository's `Surface_data` / `Volume_data` `part0` preprocessing path.

We suggest splitting the surface data into 20 subsets and the volume data into 400 subsets for more efficient data loading, resulting in the following data structure:

```
Surface_data/
├── run_1/
│   ├── boundary_1_points_part0.npy
│   ├── boundary_1_normals_part0.npy
│   ├── boundary_1_pMeanTrim_part0.npy
│   ├── boundary_1_points_part1.npy
│   ├── boundary_1_normals_part1.npy
│   ├── boundary_1_pMeanTrim_part1.npy
│   └── ...
├── run_2/
│   ├── boundary_2_points_part0.npy
│   ├── boundary_2_normals_part0.npy
│   ├── boundary_2_pMeanTrim_part0.npy
│   └── ...
├── ...
├── run_500/
│   └── ...
```

```
Volume_data/
├── run_1/
│   ├── run_1_cell_centers_part0.npy
│   ├── run_1_pMeanTrim_part0.npy
│   ├── run_1_UMeanTrim_part0.npy
│   ├── run_1_cell_centers_part1.npy
│   ├── run_1_pMeanTrim_part1.npy
│   ├── run_1_UMeanTrim_part1.npy
│   └── ...
├── run_2/
│   └── ...
├── ...
├── run_500/
│   └── ...
```

Next, normalize data geometry with:

- X-direction length of 5
- X-Y center as zero
- Z-min as zero
- Front orientation as -X

Check script `DrivAerML_process.py` for details.
