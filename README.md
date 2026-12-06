# USO teacher cache preparation

Run on a Linux machine with an NVIDIA GPU, a CUDA-compatible driver, Python 3.11 or 3.12 with `venv`, and `curl`, `git` and `flock`. Allow at least 12 GiB of disk space for the PyTorch environment, inputs, model weights and outputs. The default PyTorch wheel targets CUDA 12.8.

```sh
curl -fLO https://raw.githubusercontent.com/dsainvg/uso-extract-cache/main/run.sh
bash run.sh
```

The launcher downloads its code when run on its own, installs a local Python environment, downloads the public input snapshot, and prepares the full Extract cache under `~/.work/uso-teacher-cache`. It uses one GPU. No credentials or connection to the earlier GPU hosts are required. Public downloads need access to GitHub, Hugging Face and the PyTorch/PyPI package indexes.

- `bash run.sh --inputs-only` fetches the source Parquet, verifies the split revision and unpacks the complete D1 cache.
- `bash run.sh --smoke` fetches those inputs and writes a separate eight-row Extract check.
- `USO_BATCH_SIZE=32 bash run.sh` changes the default batch size of 64. The worker also reduces the batch after an out-of-memory error.
- Set `USO_WORK_DIR` to choose the storage location. Set `USO_PYTHON` to use an existing environment with the documented dependencies, or `USO_TORCH_INDEX` to select a compatible wheel index.
- Run the same command against the same work directory to resume. Complete Extract shards are checked by row ID and skipped. Partially written shards are rebuilt.

The [Hugging Face input repository](https://huggingface.co/datasets/dsainvg/uso-teacher-cache) holds all 997,460 source rows, the split IDs and both bundles of the D1-2B cache. Inputs are under `release/`, `d1/` and `splits/`. The Extract pass writes `extract/*.parquet` and `extract/manifest.json` on your machine.

The new Extract pass covers the four literal types (652,492 source rows), constraining the teacher to legal non-null candidates. A result has its source row ID, candidate order hash, winner and the branch probability vectors, or a skip reason if the candidate or prompt cannot be represented. D1 supplies presence and the full Boolean and enum distributions. Student training is a later step. Exclude the held-out IDs in `splits/manifest.json` when training.

On the RTX 3060, a short batch-64 benchmark measured 7.06 candidate-bearing rows per second. The resulting full-run estimate was about 26 hours. Actual throughput depends on context lengths, GPU and the runtime.
