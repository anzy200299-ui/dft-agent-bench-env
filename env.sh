#!/usr/bin/env bash
# DFT-Agent Bench 评测环境 (用 source 加载, 不要直接执行)
#   source env.sh
# 所有路径基于仓库根目录自动推导, clone 到任何位置都能用。
# 可用环境变量覆盖的项都用 ${VAR:-default} 标出。

# 仓库根目录
_ENV_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# bench_root: 内含 harness/ solvers/ questions/ pseudos/
export DFT_BENCH_ROOT="${DFT_BENCH_ROOT:-$_ENV_SH_DIR/bench}"

# 运行时目录: QE conda 环境 / Python venv / qe-bin wrapper / runs 输出
# 默认放仓库内 .runtime/ (已被 .gitignore 排除)。
# 注意: 必须放本地盘 — OSS/NFS 挂载不支持 symlink, 而 workdir 需要软链赝势。
export DFT_RUNTIME_DIR="${DFT_RUNTIME_DIR:-$_ENV_SH_DIR/.runtime}"

# solver/harness 共用 Python 环境 (pymatgen + seekpath + openai SDK)
export DFT_BENCH_CONDA_PREFIX="${DFT_BENCH_CONDA_PREFIX:-$DFT_RUNTIME_DIR/py}"

# QE wrapper 目录 (pw.x/bands.x/dos.x 软链 + mpirun root/传输层 wrapper)
export QE_GPU_WRAPPER_DIR="${QE_GPU_WRAPPER_DIR:-$DFT_RUNTIME_DIR/qe-bin}"
export QE_GPU_NP="${QE_GPU_NP:-1}"

# wrapper 优先于 python/bin (harness _build_env 也是这个顺序)
export PATH="$QE_GPU_WRAPPER_DIR:$DFT_BENCH_CONDA_PREFIX/bin:$PATH"

# CPU 资源约束: 多个 QE run 并发时, 不限 rank 数会把机器打爆 (load 130+)。
# 默认 4 rank; 需要更多时外部覆盖 QE_MPI_NP。v5.1 建议 2。
export QE_MPI_NP="${QE_MPI_NP:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS=1
# 单机共享内存传输; 不要加 tcp — 并发 mpirun 会 tcp_peer_recv_connect_ack 串扰
export OMPI_MCA_btl="${OMPI_MCA_btl:-self,vader}"

# 赝势库 (harness 也会自动设 PSEUDO_DIR 并软链到 workdir)
export PSEUDO_DIR="$DFT_BENCH_ROOT/pseudos/GBRV_USPP_PBE_v1.5"

# solver 的 LLM provider 路由: 默认本地 vLLM (serve_vllm.sh 起的 8000 端口)
# 走 DeepSeek/OpenAI 等 API 时: export DFT_SOLVER_CONFIG=$PWD/providers-api.yaml
export DFT_SOLVER_CONFIG="${DFT_SOLVER_CONFIG:-$_ENV_SH_DIR/providers-local.yaml}"

# runs 输出目录
export DFT_RUNS_DIR="${DFT_RUNS_DIR:-$DFT_RUNTIME_DIR/runs}"

unset _ENV_SH_DIR
echo "[env] DFT_BENCH_ROOT=$DFT_BENCH_ROOT"
echo "[env] python=$DFT_BENCH_CONDA_PREFIX  qe-bin=$QE_GPU_WRAPPER_DIR  np=$QE_MPI_NP"
echo "[env] provider=$DFT_SOLVER_CONFIG"