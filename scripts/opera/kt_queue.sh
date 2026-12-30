#!/bin/bash
set -eu
source /data/opera-review/full3/env.sh
D=$R/kt_bridge/phase3
mkdir -p "$D"
test ! -e "$D/gpu_jobs.tsv"
prev=438
for group in "solve skill" "edges shape" "c19a c19b" "c19c reverse" "extras contrast" "guide-all load" "clean trap" "mean blend" "stemmix"; do
  name=${group%% *}
  j=$(tsp -D "$prev" -L "kt-$name" "$P" job.py "$R/kt_bridge/guard-$name" 850 "$P" -u kt_batch.py "lane-$name" $group)
  echo "$name $j" >> "$D/gpu_jobs.tsv"
  k=$(CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 tsp -D "$j" -L "kt-check-$name" "$P" -u kt_bridge.py eval $group)
  echo "$name $k" >> "$D/cpu_jobs.tsv"
  prev=$j
done
cat "$D/gpu_jobs.tsv"
CUDA_VISIBLE_DEVICES='' "$P" ../qikt_switch/observe_gpu_handoff.py --root "$D" --socket /tmp/socket-ts.0
