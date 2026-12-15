#!/usr/bin/env bash
set -eu
bin=$(cd "$1" && pwd)
test -f model.femorax.h5
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OMP_PROC_BIND=false FEMORAX_FORCE_SETTINGS=flat_gather
export CASE=$2 DT=.001 ALPHA=2000 GAMMA=.6 BK=0 STEPS=250 LONG_RUN=1
unset REPLAY_ELASTIC AUTO_EST ELASTIC_ONLY
case "$CASE" in
  elastic) ELASTIC_ONLY=1 "$bin/bent_gravity" 1 250 late; exit ;;
  A) ;;
  B) export GAMMA=.9 ;;
  C) export BK=.0005 ;;
  D|dynamic) export AUTO_EST=1 ;;
  limits) exec "$bin/bent_limits" ;;
  *) echo "Expected elastic, A, B, C, D, dynamic or limits" >&2; exit 1 ;;
esac
test -s hybrid-elastic.bin
if [ "$CASE" = dynamic ]; then exec "$bin/bent_dynamic"; fi
REPLAY_ELASTIC=1 "$bin/bent_gravity" 1 250 late
