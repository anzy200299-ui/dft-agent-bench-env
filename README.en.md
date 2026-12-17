# DFT-Agent Bench Evaluation Environment (Reproducible Setup)

A **from-scratch reproducible** environment for [DFT-Agent Bench](https://arxiv.org/abs/2611.10629): an LLM agent runs real Quantum ESPRESSO calculations in a sandbox (vc-relax / bands+DOS / EOS / elastic constants), and a harness extracts numbers, scores them against ground truth with a rubric, and applies a provenance audit.

This repo contains the **exact environment configuration we used**, the frozen harness/solver code, and all 100 task definitions. Follow the README and you can evaluate any OpenAI-compatible API or local vLLM model in the same environment.

**Full documentation is in Chinese: see [README.md](README.md).** Quick start below.

## Quick start

Tested on Linux x86_64, Python 3.11, QE 7.5 (conda-forge CPU build). QE runs on CPU only; a GPU is needed only for local model serving (API evaluation needs no GPU).

```bash
git clone https://github.com/anzy200299-ui/dft-agent-bench-env.git
cd dft-agent-bench-env

# 1. Install everything: QE 7.5 (conda) + python venv + mpirun wrappers + GBRV pseudopotentials
bash setup_all.sh python3.11

# 2. Load environment (auto-derives all paths from repo root)
source env.sh

# 3. Smoke-test the QE chain (Si SCF, ~1-2 min, no LLM needed)
bash smoke_test_qe.sh

# 4a. Evaluate via cloud API (no GPU)
export DFT_SOLVER_CONFIG=$PWD/providers-api.yaml
export DEEPSEEK_API_KEY=sk-...
bash run_task.sh M1_T1_Si_vc_relax v1 deepseek-chat

# 4b. Or via local vLLM (1 GPU >= 40GB)
# .runtime/vllm/bin/pip install vllm
# VLLM_BIN=$PWD/.runtime/vllm/bin/vllm nohup bash serve_vllm.sh /path/to/Qwen3.5-9B 0 8000 &
bash run_task.sh M1_T1_Si_vc_relax v1 qwen3.5-9b 7200
```

Worked example with expected output, scoring rules, batch evaluation of all 100 tasks, and a battle-tested FAQ (root mpirun, MPI transport cross-talk, flashinfer JIT, disk blowups): see the [Chinese README](README.md), sections 5–8.

Reference result for `M1_T1_Si_vc_relax` (Qwen3.5-9B + v1 baseline, audit passed, 1982 s wall): [`examples/M1_T1_Si_vc_relax/report.reference.json`](examples/M1_T1_Si_vc_relax/report.reference.json).

## License

Environment scripts: MIT. Benchmark code/tasks accompany the paper artifact (`bench/ARTIFACT-README.md`). Pseudopotentials (GBRV) and QE are fetched from upstream and retain their GPL licenses.