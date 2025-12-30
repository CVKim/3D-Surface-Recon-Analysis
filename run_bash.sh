#!/usr/bin/env bash
set -euo pipefail

# ===== 경로 설정 =====
PY=python
SCRIPT="main.py"

# WSL이면 /mnt/e/... 권장
MIM_PATH="/mnt/e/research/final_bk/1662638688/125120510434096/16_SWD_Sh_L_D.mim"

OUT_ROOT="/mnt/e/research/depthXdet_Test"
TAG="depthX_sweep"

# ===== 스윕 파라미터 =====
STRIDES=(1 2 4 6 8)
NUM_SECTIONS=(1 2 4 5 6)

PROJ_W=(800 1000 1400)
PROJ_H=(50 70 80 100)

WINDOW_SIZES=(10 15 20 30)
STEPS=(3 5 10)

CELL_SIZES=(0.5 1.0 2.0)
MIN_KEEP_SIZES=(50 100 300)

XY_THS=(3.0 5.0)
DZ_THS=(0.5 0.7 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5)

# ===== refined distance sweep params =====
KNN_LIST=(8 16 32)
SIGMA_XY_LIST=(1.0 2.0 3.0)
USE_RADIUS_GATE_LIST=(0 1)
USE_MEDIAN_BASE_LIST=(0 1)

# ===== 고정 파라미터 =====
WIDTH=8192
HEIGHT=1940
X_OFFSET=0.0
Y_OFFSET=0.0
X_SPACING=0.2
Y_SPACING=0.1
Z_UNIT=1.0
INVALID_VAL=-999.0

EX1_MIN=0
EX1_MAX=0
EX2_MIN=1000
EX2_MAX=1000

# 시각화는 스윕에서는 끄는 걸 권장
SHOW_MPL=""   # 켜려면: --show_mpl
SHOW_O3D=""   # 켜려면: --show_o3d
DEBUG=""      # 켜려면: --debug

mkdir -p "${OUT_ROOT}"

for stride in "${STRIDES[@]}"; do
for nsec in "${NUM_SECTIONS[@]}"; do
for pw in "${PROJ_W[@]}"; do
for ph in "${PROJ_H[@]}"; do
for ws in "${WINDOW_SIZES[@]}"; do
for st in "${STEPS[@]}"; do
for cell in "${CELL_SIZES[@]}"; do
for mk in "${MIN_KEEP_SIZES[@]}"; do
for xy in "${XY_THS[@]}"; do
for dz in "${DZ_THS[@]}"; do
for knn in "${KNN_LIST[@]}"; do
for sigma in "${SIGMA_XY_LIST[@]}"; do
for rg in "${USE_RADIUS_GATE_LIST[@]}"; do
for mb in "${USE_MEDIAN_BASE_LIST[@]}"; do

  RG_FLAG=""
  MB_FLAG=""
  if [[ "${rg}" -eq 1 ]]; then RG_FLAG="--use_radius_gate"; fi
  if [[ "${mb}" -eq 1 ]]; then MB_FLAG="--use_median_base"; fi

  echo "=== RUN stride=${stride} nsec=${nsec} pw=${pw} ph=${ph} ws=${ws} step=${st} cell=${cell} mk=${mk} xy=${xy} dz=${dz} knn=${knn} sigma=${sigma} rg=${rg} mb=${mb} ==="

  ${PY} "${SCRIPT}" \
    --mim_path "${MIM_PATH}" \
    --out_root "${OUT_ROOT}" \
    --run_tag "${TAG}" \
    --width "${WIDTH}" \
    --height "${HEIGHT}" \
    --x_offset "${X_OFFSET}" \
    --y_offset "${Y_OFFSET}" \
    --x_spacing "${X_SPACING}" \
    --y_spacing "${Y_SPACING}" \
    --z_unit "${Z_UNIT}" \
    --invalid_val "${INVALID_VAL}" \
    --stride "${stride}" \
    --num_sections "${nsec}" \
    --proj_width "${pw}" \
    --proj_height "${ph}" \
    --window_size "${ws}" \
    --step "${st}" \
    --cell_size "${cell}" \
    --min_keep_size "${mk}" \
    --xy_threshold "${xy}" \
    --dz_threshold "${dz}" \
    --knn "${knn}" \
    --sigma_xy "${sigma}" \
    --ex1_min "${EX1_MIN}" --ex1_max "${EX1_MAX}" \
    --ex2_min "${EX2_MIN}" --ex2_max "${EX2_MAX}" \
    ${RG_FLAG} ${MB_FLAG} \
    ${DEBUG} ${SHOW_MPL} ${SHOW_O3D}

done; done; done; done; done; done; done; done; done; done; done; done; done; done
