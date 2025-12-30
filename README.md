# DepthXdet 

## Overview

This repository implements a geometry-based pipeline for analyzing 3D tire point clouds reconstructed from depth sensor data.  
The core objective is to **reconstruct a stable base tire surface** from noisy 3D measurements and then **compute refined point-wise distances** between the original point cloud and the reconstructed base tire.

The pipeline is designed to:
- Robustly extract a representative base tire geometry
- Suppress noise and outliers via connectivity and statistical aggregation
- Support large-scale hyper-parameter sweeps for algorithm tuning
- Save all intermediate artifacts for debugging, visualization, and analysis

This project is particularly suitable for industrial inspection, tire surface analysis, and defect measurement tasks.

---

## Repository Structure

```
.
├── main.py                 # Main pipeline entry point
├── run_bash.sh            # Bash script for hyper-parameter sweeps
├── distance.py             # Refined distance computation logic
├── basetire.py             # Projection, base curve, and base plane construction
├── dataload.py             # MIM depth loading and point cloud conversion
├── visualization.py        # Open3D / matplotlib visualization helpers
├── utils.py                # IO utilities, PCA, directory helpers
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── sweep_out/              # Output directory (auto-generated)
```

---

## Installation


### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run

### Single Run (Manual)

```bash
python main.py \
  --mim_path path/to/input.mim \
  --out_root ./sweep_out \
  --run_tag test_run
```

### Large-Scale Hyper-Parameter Sweep (Recommended)

This repository is designed to be run via a bash-based sweep launcher.

```bash
chmod +x run_bash.sh
./run_bash.sh
```

The script will automatically iterate over combinations of:

- stride
- number of X-axis sections
- projection resolution
- connectivity filter parameters
- distance thresholds
- refined distance parameters (KNN, sigma, gating, median)

Each run is isolated in its own output directory.


Before running the sweep script, you must configure the input data path and output directory inside run_bash.sh.

Open run_bash.sh and set the following variables:

```bash
# (use /mnt/<drive_letter>/... style paths)
MIM_PATH="/mnt/e/research/final_bk/1662638688/125120510434096/16_SWD_Sh_L_D.mim"

# Root directory where all sweep results will be saved
OUT_ROOT="/mnt/e/research/depthXdet_Test"

# Tag name used as a prefix for output directories
TAG="depthX_sweep"
```

---

## Output Directory Layout

```
depthXdet/
└── depthXdet__STRIDE=1_SECS=1_PW=800_PH=50_...
    └── 20250101_123456__run0003/
        ├── args.json
        ├── section_00/
        │   ├── projection.png
        │   ├── weighted.png
        │   ├── pca_aligned_cloud.ply
        │   ├── base_curve.ply
        │   ├── plane_points.ply
        │   ├── distance_cloud.ply
        │   ├── mapping_arr.npy
        │   └── meta.json
```

- **Parameter directory**: uniquely determined by hyper-parameters  
- **Run directory**: timestamped, accumulates repeated executions  
- **Section directory**: per X-axis partition  

---

## Algorithm Pipeline (Step-by-Step)

### High-Level Description

1. Convert depth data into a 3D point cloud  
2. Split the cloud along the X-axis  
3. Align each section using PCA  
4. Remove disconnected noise via grid-based connectivity  
5. Project the filtered cloud into a 2D density image  
6. Extract a stable base curve using sliding-window statistics  
7. Reconstruct a base tire surface in 3D  
8. Compute refined distances between the base and original points  

## Algorithm Flow Diagram

![Pipeline Diagram](./pipeline_diagram.svg)

<details>
<summary>📊 Pipeline Overview</summary>

The tire tread depth analysis pipeline consists of 5 major stages:

### 1. Data Loading & Point Cloud Generation
- Load MIM depth file and convert to depth image (H × W)
- Generate point cloud with stride subsampling (N, 5)
- Extract XYZ coordinates (N, 3)

### 2. Section-wise Processing (X-axis)
- Split point cloud along X-axis into sections
- Apply PCA alignment with trimmed PCA
- Filter connectivity using Grid Union-Find algorithm

### 3. Projection & Base Tire Reconstruction
- Create projection image as density map
- Generate mapping array (orig_idx → (u, v))
- Apply sliding window with weighted mean
- Reconstruct base curve using median-based approach
- Make base plane through 3D extrusion

### 4. Refined Distance Analysis
- Compute refined distances using KNN / Gaussian / Gating methods

### 5. Saved Artifacts
The pipeline generates the following output files:
- `projection.png` - Density projection visualization
- `weighted.png` - Weighted mean result
- `base_curve.ply` - Base curve point cloud
- `plane_points.ply` - Base plane points
- `distance_cloud.ply` - Distance-colored point cloud
- `meta.json` - Metadata and parameters

</details>

---

## Refined Distance Computation

The distance between the base tire and original points is computed using:

- K-nearest neighbors on the base plane  
- Gaussian weighting in XY space  
- Optional circular (radius-based) gating  
- Optional median-based base height estimation  

### Key Parameters

| Parameter         | Description                                |
|------------------|--------------------------------------------|
| knn              | Number of nearest base points              |
| sigma_xy         | Gaussian sigma for XY weighting             |
| xy_threshold     | XY gating threshold                         |
| dz_threshold     | Z-distance threshold                        |
| use_radius_gate  | Enable circular gating                     |
| use_median_base  | Use median base height                     |

---

## Saved Artifacts

For each section, the pipeline saves:

- `projection.png`        : 2D density projection  
- `weighted.png`          : sliding-window weighted visualization  
- `pca_aligned_cloud.ply` : PCA-aligned point cloud  
- `base_curve.ply`        : reconstructed base curve  
- `plane_points.ply`      : reconstructed base tire surface  
- `distance_cloud.ply`    : colored distance result  
- `mapping_arr.npy`       : original index → projection pixel mapping  
- `meta.json`             : metadata and statistics  

---

## Visualization

Optional visualization is supported via flags:

```
--show_mpl    # matplotlib visualization
--show_o3d    # Open3D visualization
```

⚠️ These should be disabled during large sweeps.

---

## Use Cases

- Tire base surface reconstruction  
- Geometric defect analysis  
- Industrial inspection pipelines  
- Algorithmic hyper-parameter optimization  
- 3D surface deviation measurement  

---

## Notes

- The pipeline is deterministic per run  
- All intermediate results are preserved for traceability  
- Designed to scale to millions of points per section  
- Safe against partial failures (section-wise isolation)  

---

## Maintainers

RX team

---
