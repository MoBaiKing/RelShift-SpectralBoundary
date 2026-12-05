#!/usr/bin/env bash
# Train and evaluate the boundary-spectral RelShift on News-5Fold:
#   M3 outer 5 folds -> best-fold selection -> 20 inner folds -> nested M4 decode.
# Usage: bash run_boundary_spectral.sh [seed=200408] [preprocessing=delexicalized]
# Needs: AIGTD_train_sampled_5000.json in this directory, bert-base-uncased in
# models/bert-base-uncased, one CUDA GPU. Re-running the same command resumes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

seed=${1:-200408}
preprocessing=${2:-delexicalized}
python=${PYTHON:-python3}
model=${MODEL_DIR:-$PWD/models/bert-base-uncased}
scripts="$PWD/relshift_spectral_boundary/scripts"
root="$PWD/outputs/boundary_spectral_${preprocessing}_seed${seed}"
export AIGTD_TRAIN_PATH="$PWD/AIGTD_train_sampled_5000.json" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1

[[ -f "$AIGTD_TRAIN_PATH" ]] || { echo "Missing $AIGTD_TRAIN_PATH" >&2; exit 2; }
[[ -d "$model" ]] || { echo "Missing BERT directory $model" >&2; exit 2; }
mkdir -p "$root"

# The training scripts stop cleanly before a GPU-lease deadline. Without a
# booking system, write a lease that ends LEASE_HOURS from now (default 48).
lease="$root/LEASE.json"
"$python" - "$lease" "${LEASE_HOURS:-48}" <<'PY'
import datetime, json, sys
end = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=float(sys.argv[2]))
open(sys.argv[1], 'w').write(json.dumps({'continuous_end': end.isoformat()}) + '\n')
PY

"$python" "$scripts/run_relshift.py" \
    --benchmark news_5fold --variant M3 --lambda-cl 0.1 \
    --spectral dct_wavelet --best-only --preprocessing "$preprocessing" \
    --model-dir "$model" --output-dir "$root/outer" --lease-file "$lease" \
    --seeds "$seed" --device cuda --precision fp32 --decode-mode argmax \
    --lambda-b 0.5 --boundary-class-weight balanced --temperature 0.1 \
    --batch-size 2 --eval-batch-size 1 --gradient-accumulation 1 \
    --chunk-microbatch 16 --max-length 256 --long-sentence-policy chunk_mean \
    --lr 2e-5 --weight-decay 0.01 --max-epochs 30 --patience 8 \
    --checkpoint-every-steps 50 --lease-save-margin-seconds 180 --resume

CUDA_VISIBLE_DEVICES='' "$python" "$scripts/select_best_validation.py" \
    --outer "$root/outer" --output "$root/BEST_VALIDATION.json"

for fold in 0 1 2 3 4; do
    "$python" "$scripts/run_stage2c_nested.py" train-inner \
        --outer "$root/outer" --inner "$root/inner" \
        --output "$root/inner/seed${seed}-outer${fold}" \
        --model-dir "$model" --lease "$lease" --seed "$seed" --outer-fold "$fold"
done

CUDA_VISIBLE_DEVICES='' "$python" "$scripts/run_stage2c_nested.py" decode \
    --outer "$root/outer" --inner "$root/inner" --output "$root/decode" \
    --model-dir "$model" --lease "$lease"
echo "Done: $root/BEST_VALIDATION.json and $root/decode/NESTED_SUMMARY.json"
