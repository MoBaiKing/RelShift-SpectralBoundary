#!/usr/bin/env bash
# Seed-42 sentence holdout of RelShift + frozen Qwen2.5-1.5B on AIGTD.
# Usage: bash run.sh [ablation]
#   ablation: none (full model, default) | no_qwen | no_lm_centering | no_spectral | no_supcon | no_relative_residual
# Re-running the same command resumes from the last checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
ABLATION=${1:-none}
PY=${PYTHON:-python}
export PYTHONPATH=relshift_qwen:relshift_bidirectional/src:relshift_bidirectional/scripts
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SPLIT=data/split
LM=outputs/qwen_features
RUN=outputs/seed42_${ABLATION}
LEASE=outputs/LEASE.json
mkdir -p "$LM" "$RUN"
# train_model.py checkpoints and exits (code 75) shortly before a GPU-reservation deadline.
# Outside the original A10 scheduler, give it a deadline one year ahead.
$PY -c "import datetime as d, json; print(json.dumps({'continuous_end': (d.datetime.now(d.timezone.utc) + d.timedelta(days=365)).isoformat()}))" > "$LEASE"

for view in train val; do
  $PY relshift_qwen/qwen_features.py --view $view --split-dir $SPLIT --output $LM/$view.pt
done
$PY relshift_qwen/train_model.py --ablation "$ABLATION" --split-dir $SPLIT --output-dir "$RUN/model" \
  --lease-file "$LEASE" --lm-features-dir $LM --device cuda --resume
$PY relshift_qwen/evaluate.py calibrate --protocol $SPLIT --run "$RUN/model"
# Test text is read only after the checkpoint and decoding settings are frozen.
$PY relshift_qwen/qwen_features.py --view test --split-dir $SPLIT --output $LM/test.pt
$PY relshift_qwen/evaluate.py score --protocol $SPLIT --run "$RUN/model" --model-dir models/roberta-large \
  --lm-features-dir $LM --lease "$LEASE"
$PY relshift_qwen/evaluate.py report --run "$RUN/model" --output "$RUN/REPORT.md"
echo "done: $RUN/REPORT.md"
