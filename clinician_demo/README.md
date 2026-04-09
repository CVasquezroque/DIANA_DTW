# Clinician Demo

This folder contains the scripts dedicated to clinician-facing and presentation-facing outputs built on top of the QAQA/DTW pipeline.

## Main files

- `common.py`: shared loading, preprocessing, DTW and pose-render utilities
- `build_clinician_package.py`: package generator
- `build_presentation_html.py`: converts any generated package into a single HTML presentation
- `run_clinician_demo.bat` / `run_clinician_demo.sh`: clinical package wrappers
- `run_technical_demo.bat` / `run_technical_demo.sh`: technical package wrappers

## Package types

### 1. Clinical package

Purpose: 3 cases per age group with the narrative `close / typical / distant`.

Output:
- `results/clinician_demo/index.md`
- `results/clinician_demo/presentation.html`

### 2. Technical package

Purpose: 1 representative case per `(age, act)` pair, useful for technical defense and method coverage.

Output:
- `results/clinician_demo_technical/index.md`
- `results/clinician_demo_technical/presentation.html`

## What each case includes

- raw pose video
- labeled-joint pose video
- reference medoid pose video
- labeled reference video
- focus-feature comparison video
- signal comparison plot
- DTW temporal alignment plot
- phase comparison plot
- distance distribution plot
- `summary.md` with Spanish captions and a ready-to-say presentation sentence

## Direct commands

Clinical package:

```powershell
& 'C:\Users\LEGION CARLOS\anaconda3\envs\DL-env\python.exe' clinician_demo\build_clinician_package.py --data_root data --template_root artifacts/templates --ages A,B,C --split valid --strategy medoid --out_dir results/clinician_demo
```

Technical package:

```powershell
& 'C:\Users\LEGION CARLOS\anaconda3\envs\DL-env\python.exe' clinician_demo\build_clinician_package.py --data_root data --template_root artifacts/templates --ages A,B,C --split valid --strategy medoid --selection_mode per_action --out_dir results/clinician_demo_technical --cache_dir results/clinician_demo/cache
```

Build HTML presentation from an existing package:

```powershell
& 'C:\Users\LEGION CARLOS\anaconda3\envs\DL-env\python.exe' clinician_demo\build_presentation_html.py --package_dir results/clinician_demo --title 'QAQA / DTW Presentacion Clinica'
```

## Wrapper shortcuts

Clinical package:

```powershell
clinician_demo\run_clinician_demo.bat
```

```bash
bash clinician_demo/run_clinician_demo.sh
```

Technical package:

```powershell
clinician_demo\run_technical_demo.bat
```

```bash
bash clinician_demo/run_technical_demo.sh
```

## Selection logic

### Clinical package

For each age group, the script scores all samples from the chosen split against the medoid reference of the same action and selects:

- `close`: low DTW distance percentile
- `typical`: middle DTW distance percentile
- `distant`: high DTW distance percentile

### Technical package

For each `(age, act)` pair, the script selects one representative case near the median percentile of DTW distance. This avoids picking only extremes and gives a balanced technical walkthrough.
