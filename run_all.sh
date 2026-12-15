#!/usr/bin/env bash
# Full revision grid. Each call is independent and skips finished runs, so the grid can be
# split across machines / Colab sessions and resumed safely.
#   12 stations x 4 horizons x (3 reference + 6 neural x SEEDS) runs.
# Second city:  SPARC_CITY=losangeles bash run_all.sh   (after python prepare_aqs.py)
# Only the two new control models for Dongsi h=1:
#   STATIONS="Dongsi" HORIZONS="1" NEURAL_MODELS="cnn_local spatial_mean" bash run_all.sh
# Rough CPU cost: ~3-6 min per neural run on the Beijing data -> use a GPU or run in parallel
# (e.g. one station per process:  STATIONS="Dongsi" bash run_all.sh).
set -e
export TF_CPP_MIN_LOG_LEVEL=3   # hide TensorFlow start-up messages
cd "$(dirname "$0")"
STATIONS=${STATIONS:-$(python -c "import common; print(' '.join(common.STATIONS))")}
HORIZONS=${HORIZONS:-"1 6 12 24"}
SEEDS=${SEEDS:-"7 17 27 37 47"}
for st in $STATIONS; do
  for h in $HORIZONS; do
    for m in persistence seasonal arfima; do python run_real.py --station $st --horizon $h --model $m; done
    for s in $SEEDS; do
      for m in ${NEURAL_MODELS:-gru arfima_gru spatial sparc cnn_local spatial_mean pm25gnn}; do python run_real.py --station $st --horizon $h --model $m --seed $s; done
    done
  done
done
python dm_test.py
# synthetic testbed (only when RUN_SYNTH=1), corrected and legacy configuration
if [ "${RUN_SYNTH:-0}" = "1" ]; then
for c in 0.0 0.5 1.0 2.0 4.0; do
  for s in $SEEDS; do
    python run_synthetic_fixed.py --seed $s --coupling $c
    python run_synthetic_fixed.py --seed $s --coupling $c --legacy
  done
done
fi
