# Smart Helmet Panorama Research Application

This distribution contains the research application used to compare four spherical panorama reconstruction modes on eight-camera C1-C8 captures.

## Modes

- Mapping: pre-calculated undistortion and spherical maps followed by feather blending.
- ORB: Mapping plus ORB correspondences, Lowe-style ratio filtering and a local homography estimated with USAC MAGSAC.
- LoFTR: Mapping plus pretrained LoFTR correspondences and a local USAC MAGSAC homography. Pretrained weights must be available locally.
- Proposed: Mapping plus ORB residual measurement. ResidualAlignmentNet is activated only when the median residual exceeds 5 px. The predicted field is limited to 2 px and applied with strength 0.2. Adaptive seam selection is enabled, photometric correction is disabled, and feather blending is used.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Python 3.11 or 3.12 is recommended. The requirements file intentionally keeps OpenCV below version 5. The adaptive-seam implementation supports both NumPy 1.26 and NumPy 2.x scalar-conversion rules.

## Start

Double-click `run_research_gui.bat`, or run:

```powershell
python scripts\gui.py
```

The launcher and GUI resolve the project directory automatically, so the application does not depend on the PyCharm working-directory setting.

Each capture folder must contain exactly:

```text
C1.jpg C2.jpg C3.jpg C4.jpg C5.jpg C6.jpg C7.jpg C8.jpg
```

Use the Reconstruction tab to select a capture, validate all eight files, choose a method, reconstruct, evaluate and export the panorama.

After a reconstruction, the same tab now shows the measured metrics for the selected capture: alignment error, median overlap error, inlier ratio, SSIM/PSNR when a declared reference exists, seam error, total runtime, spherical-remapping time and AI activation rate. The complete row is also retained in `artifacts/metrics/reconstruction_<mode>.csv`.

For Mode D, use the `Adaptive seam` checkbox to run the same Proposed pipeline with the seam explicitly ON or OFF. The two panoramas and metric rows are stored separately as `proposed_seam_on` and `proposed_seam_off`, so one run cannot overwrite the other. The Reconstruction table reports AI triggering as an explicit overlap-pair count, for example `6/7 (85.71%)`.

The AI trigger rate is defined over configured overlap pairs, not individual cameras or image pixels. A single-capture value describes that capture only. The aggregate Evaluation value is pair-weighted across the selected dataset: total activated pairs divided by total checked pairs. In the held-out synthetic experiment, 14 of 175 pairs were activated, which is exactly 8.00%. A different capture may legitimately show 7/7 (100%) without contradicting the dataset aggregate.

`Benchmark LUT cache` compares direct spherical-map calculation with reuse of the pre-calculated LUT for the currently selected capture. The default protocol performs five measurements of each strategy (ten timed measurements in total). Equal repetition counts are intentional: a 1-versus-4 split would not provide comparable mean and standard-deviation estimates. Numeric results and the chart are saved in `artifacts/metrics/lut_runtime_comparison.csv`, `artifacts/metrics/lut_runtime_raw.csv` and `artifacts/figures/lut_runtime_comparison.png`.

The optional verification demo remains separate and is not required for normal use. A user may open any valid C1-C8 capture directly in the Research GUI.

## Seam ablation

The ablation command explicitly compares the proposed method with the adaptive seam disabled and enabled:

```powershell
python scripts\ablation.py --dataset PATH_TO_CAPTURE_OR_DATASET --config configs\evaluation.yaml
```

Stages C and D are labelled `seam off` and `seam on`. The script stores both per-capture values and an aggregate table. Adaptive seam selection now affects the actual blend mask; it is not merely calculated for visualisation.

The Evaluation tab also shows `Proposed seam OFF` and `Proposed seam ON` as separate rows. This makes the seam ablation visible in the application instead of limiting it to exported CSV files.

## Verification data

The included verification data contain six complete captures. Each capture has all eight C1-C8 images. They are provided only to verify execution and are not real smart-helmet measurements.

Generated installation metadata such as `smart_helmet_panorama.egg-info`, `__pycache__`, build folders and internal ZIP files are not part of the client source archive. They may be recreated locally by Python packaging tools after installation and can be deleted safely when the application is closed.
