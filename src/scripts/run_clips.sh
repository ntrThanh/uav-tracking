#!/usr/bin/env bash
# Full benchmark of the 3 detectors + ByteTrack on ntrThanh05/clips-tests-annotations (see src/evaluation/clips_bench.py).
#   tmux new -s clips 'bash src/scripts/run_clips.sh /path/to/clips-tests-annotations'
set -euo pipefail
DATA=${1:?usage: run_clips.sh <data_root> [out_dir]}
OUT=${2:-results/clips}
PY=${PY:-python}
DETS=${DETS:-"yolo11m rfdetr_m frcnn_r50"}
TRACKERS=${TRACKERS:-"bytetrack"}
cd "$(dirname "$0")/../.."
mkdir -p logs
export PYTHONUNBUFFERED=1

declare -A WEIGHTS=([rfdetr_m]=weights/turning/T3det_rfdetr_m_576_det/checkpoint_best_total.pth)
t0=$(date +%s)
for d in $DETS; do
    w=${WEIGHTS[$d]:-}
    s=$(date +%s)
    $PY -m src.evaluation.clips_bench detect --det "$d" ${w:+--weights "$w"} --data "$DATA" --out "$OUT" > "logs/clips_detect_$d.log" 2>&1
    echo "[+] detect $d: $(( $(date +%s) - s )) s  $(grep Done "logs/clips_detect_$d.log")"
    for t in $TRACKERS; do
        $PY -m src.evaluation.clips_bench track --det "$d" --tracker "$t" --data "$DATA" --out "$OUT" > "logs/clips_track_${d}_$t.log" 2>&1
        echo "[+] track $d/$t: $(grep Done "logs/clips_track_${d}_$t.log")"
    done
done
for gt in reviewed auto; do
    $PY -m src.evaluation.clips_bench eval --gt "$gt" --data "$DATA" --out "$OUT" > "logs/clips_eval_$gt.log" 2>&1
    echo "[+] eval $gt done"
done
echo "[+] ALL_DONE in $(( ($(date +%s) - t0) / 60 )) min"
