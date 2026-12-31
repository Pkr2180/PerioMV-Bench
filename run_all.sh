#!/bin/bash
# Resumable queue: skips finished runs. Usage: bash run_all.sh [parallel jobs]
cd "$(dirname "$0")"; mkdir -p results/preds results/logs
one() { n=$1; s=$2; [ -f results/preds/${n}_s$s.npz ] && exit 0
  case $n in crest*) m=train_crest;; *) m=train;; esac
  case $n in mv_long) st=1800;; *n48*|*n12*) st=450;; *) st=900;; esac
  python3 -m periomv.$m --name $n --seed $s --steps $st > results/logs/${n}_s$s.log 2>&1; }
export -f one
{ for s in 0 1 2; do for n in crest mv mv_xview mv_photo mv_mixstyle single mv3 mv_long mv_sixsite mv_n48 mv_n12 crest_n48_semi crest_n12_semi crest_n48 crest_n12 crest_drop; do echo $n $s; done; done
  for s in 0 1 2; do for n in crest_no_trace crest_no_dist crest_no_aug crest_no_rel crest_no_norm; do echo $n $s; done; done; } | xargs -P${1:-2} -L1 bash -c 'one $0 $1'
