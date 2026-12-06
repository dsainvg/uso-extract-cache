#!/usr/bin/env bash
set -euo pipefail
export USO_STARTED_AT="${USO_STARTED_AT:-$(date +%s)}"

code="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
work="${USO_WORK_DIR:-$HOME/.work/uso-teacher-cache}"
mkdir -p "$work"
work="$(cd -- "$work" && pwd)"

# The same launcher also works when downloaded on its own.
if [[ ! -f "$code/scripts/prepare_extract_cache.py" ]]; then
    code="$(dirname -- "$code")"
fi
if [[ ! -f "$code/scripts/prepare_extract_cache.py" ]]; then
    code="$work/code"
    if [[ ! -d "$code/.git" ]]; then
        git clone --depth 1 https://github.com/dsainvg/uso-extract-cache.git "$code"
    else
        git -C "$code" pull --ff-only
    fi
    exec bash "$code/run.sh" "$@"
fi

exec 9>"$work/preparation.lock"
flock -n 9
export HF_HOME="$work/huggingface" XDG_CACHE_HOME="$work/cache"
export CUDA_CACHE_PATH="$work/cache/cuda"
export PYTHONPATH="$code/model/src:$code/scripts${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$work/tmp" PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"

if [[ -n "${USO_PYTHON:-}" ]]; then
    python="$USO_PYTHON"
else
    python="$work/venv/bin/python"
    if [[ ! -f "$work/venv/.uso-installed" ]]; then
        python3 -m venv "$work/venv"
        "$python" -m pip install --no-cache-dir 'torch==2.8.0' \
            --index-url "${USO_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
        "$python" -m pip install --no-cache-dir 'transformers==5.19.0' 'peft==0.21.3' \
            'pyarrow==25.0.1' 'huggingface_hub==2.6.0'
        touch "$work/venv/.uso-installed"
    fi
fi

output_repo="${USO_OUTPUT_REPO:-dsainvg/uso-teacher-cache}"
if [[ "${1:-}" == --upload-only ]]; then
    exec "$python" "$code/scripts/upload_extract_cache.py" "$work" --repo "$output_repo"
fi

if [[ "$#" -eq 0 && -z "${HF_TOKEN:-}" ]]; then
    printf 'Set HF_TOKEN to a Hugging Face token with write access to %s.\n' "$output_repo" >&2
    exit 2
fi

"$python" "$code/scripts/fetch_teacher_inputs.py" "$work" \
    --revision "${USO_DATA_REVISION:-fb54dc72cea5925dee231fda26aa980f0d5d1370}"
if [[ "${1:-}" == --inputs-only ]]; then
    exit 0
fi
if [[ "$#" -gt 0 && "${1:-}" != --smoke ]]; then
    printf 'Usage: %s [--inputs-only|--smoke|--upload-only]\n' "$0" >&2
    exit 2
fi
# Label generation uses the same candidate protocol as the first public release.
protocol=c87e4adc384adc6abe69971bc826515353d9aa78
options=()
if [[ "$#" -eq 0 ]]; then
    "$python" "$code/scripts/upload_extract_cache.py" "$work" --repo "$output_repo" --restore
    options+=(--upload-repo "$output_repo" --checkpoint-seconds "${USO_CHECKPOINT_SECONDS:-3600}"
              --deadline "$((USO_STARTED_AT + ${USO_SESSION_SECONDS:-13800}))")
fi
if "$python" "$code/scripts/prepare_extract_cache.py" "$work" \
    --protocol "$protocol" --batch-size "${USO_BATCH_SIZE:-64}" "${options[@]}" "$@"; then
    exit 0
else
    status=$?
    if [[ "$#" -eq 0 && -f "$work/extract/manifest.json" ]]; then
        "$python" "$code/scripts/upload_extract_cache.py" "$work" --repo "$output_repo" || true
    fi
    exit "$status"
fi
