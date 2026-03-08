#!/usr/bin/env bash
set -euo pipefail

MODEL_CONFIG="checkpoints/params.json"
MODEL_PATH="checkpoints/wam_mit.pth"
DEVICE="${DEVICE:-auto}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-0}"

DIST_IDENTITY="Identity()"
DIST_VALUEMETRIC="Combined([Jpeg(60), GF(1,3), GN(0,0.05), MF(3), SP(0.05), Resize(0.5), BrightnessAdjustment((0.7, 1.3)), ContrastAdjustment((0.7, 1.3)), HueAdjustment((-0.1,0.1)), SaturationAdjustment((0.7, 1.3))])"
DIST_GEOMETRIC="Combined([Rotate(-30,30),Perspective(0.1,0.3),HorizontalFlip()])"
DIST_VAE_BMSHJ="VAEWMAttacker('bmshj2018-factorized', 5)"
DIST_VAE_CHENG="VAEWMAttacker('cheng2020-anchor', 5)"
DIST_DIFFWM="DiffWMAttacker(10)"

run_test() {
  local dataset_name="$1"
  local dataset_config="$2"
  local ids_path="$3"
  local mode_name="$4"
  local distortions="$5"
  local out_path="outputs/test/wam_${dataset_name}_${mode_name}_val42_seed${SEED}.txt"

  echo "================================================="
  echo "Dataset: ${dataset_name}"
  echo "Mode: ${mode_name}"
  echo "Output: ${out_path}"

  python scripts/test_wam.py \
    --device "${DEVICE}" \
    --model_config_path "${MODEL_CONFIG}" \
    --model_path "${MODEL_PATH}" \
    --dataset_config_path "${dataset_config}" \
    --img_ids_path "${ids_path}" \
    --test_out_path "${out_path}" \
    --distortions "${distortions}" \
    --seed "${SEED}" \
    --skip_global \
    --num_workers "${NUM_WORKERS}"
}

run_test "coco" "data/configs/dataset/coco2014val.yaml" "data/configs/test/coco_val_42.json" "no_distortions" "${DIST_IDENTITY}"
run_test "coco" "data/configs/dataset/coco2014val.yaml" "data/configs/test/coco_val_42.json" "valuemetric_distortions" "${DIST_VALUEMETRIC}"
run_test "coco" "data/configs/dataset/coco2014val.yaml" "data/configs/test/coco_val_42.json" "geometric_distortions" "${DIST_GEOMETRIC}"
run_test "coco" "data/configs/dataset/coco2014val.yaml" "data/configs/test/coco_val_42.json" "vae-bmshj2018-factorized_distortion" "${DIST_VAE_BMSHJ}"
run_test "coco" "data/configs/dataset/coco2014val.yaml" "data/configs/test/coco_val_42.json" "vae-cheng2020-anchor_distortion" "${DIST_VAE_CHENG}"
run_test "coco" "data/configs/dataset/coco2014val.yaml" "data/configs/test/coco_val_42.json" "diffwmattacker_10_distortion" "${DIST_DIFFWM}"

run_test "pascal" "data/configs/dataset/pascal2012val.yaml" "data/configs/test/pascal_val_42.json" "no_distortions" "${DIST_IDENTITY}"
run_test "pascal" "data/configs/dataset/pascal2012val.yaml" "data/configs/test/pascal_val_42.json" "valuemetric_distortions" "${DIST_VALUEMETRIC}"
run_test "pascal" "data/configs/dataset/pascal2012val.yaml" "data/configs/test/pascal_val_42.json" "geometric_distortions" "${DIST_GEOMETRIC}"
run_test "pascal" "data/configs/dataset/pascal2012val.yaml" "data/configs/test/pascal_val_42.json" "vae-bmshj2018-factorized_distortion" "${DIST_VAE_BMSHJ}"
run_test "pascal" "data/configs/dataset/pascal2012val.yaml" "data/configs/test/pascal_val_42.json" "vae-cheng2020-anchor_distortion" "${DIST_VAE_CHENG}"
run_test "pascal" "data/configs/dataset/pascal2012val.yaml" "data/configs/test/pascal_val_42.json" "diffwmattacker_10_distortion" "${DIST_DIFFWM}"
