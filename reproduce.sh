#!/usr/bin/env bash
# Tensor-CSPNet is archive-only.
set -euo pipefail
cd "$(dirname "$0")"

scope=--cross
case ${1:-} in
  --cross|--within|--all) scope=$1; shift ;;
  -*) echo "Usage: $0 [--cross|--within|--all] [key=value ...]" >&2; exit 2 ;;
esac

datasets=(BNCI2014-001 BNCI2015-001 Pan2023)
case ${GEOSPDNET_ACCEPT_SHIN:-true} in
  [Tt][Rr][Uu][Ee]) export GEOSPDNET_ACCEPT_SHIN=true; datasets+=(Shin2017A) ;;
  *) echo "Skipping Shin2017A (GEOSPDNET_ACCEPT_SHIN is disabled)." >&2 ;;
esac

for arg in "$@"; do
  case "$arg" in
    dataset=*|pipeline=*|evaluation=*|model.k=*|+ablations=*|condition=*)
      echo "The sweep sets ${arg%%=*}. Use main.py for a single experiment." >&2
      exit 2 ;;
    *=*) ;;
    *) echo "Expected a Hydra override, got $arg" >&2; exit 2 ;;
  esac
done

benchmark() {
  local dataset=$1 evaluation=$2 model
  shift 2
  for model in GeoSPDNet EEGSPDNet EEGConformer EEGNet TSLR MDRM; do
    uv run python main.py dataset="$dataset" pipeline="$model" evaluation="$evaluation" "$@"
  done
}

if [[ "$scope" != --within ]]; then
  for dataset in "${datasets[@]}"; do
    benchmark "$dataset" cross_session "$@"
  done

  # BNCI2014-001 cross-session ablations.
  for condition in full no_global no_transition no_local only_global only_transition only_local; do
    uv run python main.py +ablations=branches/"$condition" "$@"
  done
  for k in 2 3 4 5 6 7 8 9 10; do
    uv run python main.py +ablations=prefix model.k="$k" "$@"
  done
fi

if [[ "$scope" != --cross ]]; then
  for dataset in "${datasets[@]}" BNCI2014-002; do
    benchmark "$dataset" within_session "$@"
  done
fi
