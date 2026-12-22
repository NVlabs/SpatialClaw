# Troubleshooting

Common errors and their fixes.

> ⬅ [Main README](../README.md) &nbsp;·&nbsp; Prev: [« Architecture](architecture.md)

---

**`No module named 'spatial_agent'`** — you're not at the project root. All commands must run from `SpatialClaw/`.

**vLLM: `429 Too Many Requests` from HuggingFace** — the model wasn't pre-downloaded. See [Pre-download Model Weights](running.md#pre-download-model-weights).

**vLLM: `LocalEntryNotFoundError`** — same root cause: the SLURM job inherits `HF_HUB_OFFLINE=1` and can't reach the network. Pre-fetch the missing repo on the login node (see [Pre-download Model Weights](running.md#pre-download-model-weights)).

**vLLM crash: `type fp8e4nv not supported in this architecture`** — you're trying to serve an FP8 model on pre-Hopper GPUs (A100 / L40S). Switch to an AWQ / GPTQ variant from `vllm_manager/models.json` (same `served_name`, so model configs don't need changes).

**vLLM: `DeepGEMM backend is not available`** — FP8 models need `deep_gemm`. The setup script builds it automatically; if it failed, rebuild manually:
```bash
CONDA_BASE=$(conda info --base)
git clone --recursive https://github.com/deepseek-ai/DeepGEMM.git /tmp/DeepGEMM
cd /tmp/DeepGEMM
export CUDA_HOME="$CONDA_BASE/envs/spatialclaw-cuda"
export CPLUS_INCLUDE_PATH="$CUDA_HOME/targets/x86_64-linux/include"
# Some conda CUDA installs have a dangling lib64/libcudart.so symlink — point
# the linker at the canonical lib path so it can resolve -lcudart.
export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib:$CUDA_HOME/lib"
/path/to/SpatialClaw/.venv/bin/python setup.py bdist_wheel
/path/to/SpatialClaw/.venv/bin/pip install dist/*.whl
```

**sbatch: `You requested ... RAM, but only N GPUs ... please only request MAX ...`** — your cluster caps memory per GPU. Lower `--mem-per-gpu` in `spatial_agent/launch_managers/vllm_manager/server_chain.py` and `gpu_server_manager/server_chain.py` (see [SLURM Account, Partition, and Memory](running.md#slurm-account-partition-and-memory)).

**sbatch: `invalid partition specified`** — the shipped configs carry the placeholder partition `YOUR_SLURM_PARTITION`. Replace it as described in [SLURM Account, Partition, and Memory](running.md#slurm-account-partition-and-memory).

**sbatch: `Invalid account or account/partition combination specified`** — the shipped configs carry the placeholder account `YOUR_SLURM_ACCOUNT`. Replace it as described in [SLURM Account, Partition, and Memory](running.md#slurm-account-partition-and-memory). The launch managers write this error, and the partition error above, to their chain log under `spatial_agent/logs/` (`slurm_vllm/`, `slurm_gpu_server/`, `slurm_agent/`, `slurm_cot/`), not to the terminal, and stop after three failed submissions.

**`No such file or directory: 'ffmpeg'`** — install ffmpeg in the conda env: `conda install -y ffmpeg`.

**`No module named 'iopath'` (or other SAM3 deps)** — SAM3 wasn't pip-installed: `pip install -e "tools/third_party/sam3[dev]"`.

**Read-only filesystem errors during `pip install`** — on shared HPC, pass `--no-user`:
```bash
pip install --no-user -r spatial_agent/requirements/requirements-agent.txt
```
