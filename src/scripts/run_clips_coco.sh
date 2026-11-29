#!/usr/bin/env bash
# Evaluate original COCO-pretrained detectors on clips-tests-annotations.
# Detection covers all 202 sequences so timing matches the fine-tuned benchmark;
# reviewed-GT metrics cover the 200 clips with manually reviewed annotations.
set -euo pipefail

DATA=${1:?usage: run_clips_coco.sh <data_root> [out_dir]}
OUT=${2:-results/clips_coco}
PY=${PY:-python}
DETS=${DETS:-"yolo11m_coco rfdetr_m_coco"}
cd "$(dirname "$0")/../.."
mkdir -p logs/clips_coco
export PYTHONUNBUFFERED=1

t0=$(date +%s)
for det in $DETS; do
    start=$(date +%s)
    "$PY" -m src.evaluation.clips_coco_baselines --det "$det" --data "$DATA" --out "$OUT" \
        > "logs/clips_coco/detect_${det}.log" 2>&1
    echo "[+] detect $det: $(( $(date +%s) - start )) s  $(grep 'Done ' "logs/clips_coco/detect_${det}.log" | tail -1)"

    "$PY" -m src.evaluation.clips_bench track --det "$det" --tracker bytetrack \
        --data "$DATA" --out "$OUT" > "logs/clips_coco/track_${det}.log" 2>&1
    echo "[+] track $det/bytetrack: $(grep 'Done:' "logs/clips_coco/track_${det}.log" | tail -1)"
done

"$PY" -m src.evaluation.clips_bench eval --gt reviewed --data "$DATA" --out "$OUT" \
    > logs/clips_coco/eval_reviewed.log 2>&1
echo "[+] eval reviewed done"
echo "[+] ALL_DONE in $(( ($(date +%s) - t0) / 60 )) min"
