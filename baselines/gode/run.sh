#!/usr/bin/env bash
# Run GoDe on one trained model with the settings of the paper, then decode every level to a checkpoint.
#
#   GODE=<clone of GoDe> bash baselines/gode/run.sh <model> <dataset> <group> <setting> <output>
#
#   model     output folder of the Triangle Splatting training, with point_cloud/iteration_30000
#   dataset   folder of the scene with its images and its COLMAP model
#   group     indoor, outdoor (Mip-NeRF 360), tandt (Tanks and Temples) or db (Deep Blending)
#   setting   full (released configuration with the full images), released, or defaults (no configuration file)
#
# GoDe: https://github.com/gaussians-on-demand/GoDe, commit c83695cf99f3f3354a7b0e044892e4f9a507fcff, not changed.
set -euo pipefail
MODEL=$(realpath "$1"); DATASET=$(realpath "$2"); GROUP=$3; SETTING=$4; mkdir -p "$5"; OUT=$(realpath "$5")
HERE=$(cd "$(dirname "$0")" && pwd)
BACKBONE=$(realpath "$GODE")/backbones/triangle-splatting

case "$GROUP" in
  indoor|outdoor) COARSEST=300000;;
  tandt|db) COARSEST=100000;;
  *) echo "unknown group $GROUP" >&2; exit 1;;
esac
if [[ "$GROUP" == db ]]; then SETTING=defaults; fi  # there is no released configuration for Deep Blending

CONFIG=()
case "$SETTING" in
  full)
    # The configuration file overrides the command line, so the images are changed in a copy of it.
    python -c 'import json, sys; c = json.load(open(sys.argv[1])); c["images"] = "images"; json.dump(c, open(sys.argv[2], "w"))' \
      "$BACKBONE/config/$GROUP.json" "$OUT/config.json"
    CONFIG=(--config "$OUT/config.json");;
  released) CONFIG=(--config "$BACKBONE/config/$GROUP.json");;
  defaults) ;;
  *) echo "unknown setting $SETTING" >&2; exit 1;;
esac

python "$HERE/train_levels.py" --backbone "$BACKBONE" -- "${CONFIG[@]}" --scene "$(basename "$MODEL")" --eval \
  -s "$DATASET" -m "$OUT" --checkpoint "$MODEL/point_cloud/iteration_30000" \
  --num_levels 8 --hier_min "$COARSEST" --sample_level_ratio 1.1 --ft_iterations 30000
python "$HERE/decode_levels.py" --backbone "$BACKBONE" --run "$OUT"
