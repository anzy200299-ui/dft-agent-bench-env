#!/usr/bin/env bash
# 跑一个 DFT-Agent Bench 任务 (完整实例见 README §5)
# 用法: bash run_task.sh TASK_ID [solver=v1|v5_1] [model] [timeout_s]
# 例:   bash run_task.sh M1_T1_Si_vc_relax v1 qwen3.5-9b 7200
set -euo pipefail
TASK_ID="${1:?usage: run_task.sh TASK_ID [v1|v5_1] [model] [timeout_s]}"
SOLVER="${2:-v1}"
MODEL="${3:-qwen3.5-9b}"
TIMEOUT="${4:-7200}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"

if [[ "$SOLVER" == "v1" ]]; then
  SOLVER_PATH="$DFT_BENCH_ROOT/solvers/v1/agent/solve.py"
  EXTRA=""
else
  SOLVER_PATH="$DFT_BENCH_ROOT/solvers/v5_1/solve.py"
  # v5.1: 关经验检索(与论文 frozen 口径一致) + CPU QE + 确定性知识层
  EXTRA="--no-experience"
  export QE_BACKEND=cpu
  export QE_MPI_NP=2
  export DFT_DISABLE_CONFIG_ADVISOR_LLM=1
fi

RUNS="$DFT_RUNS_DIR/$MODEL-$SOLVER"
mkdir -p "$RUNS"
cd "$DFT_BENCH_ROOT"
python harness/run.py \
  --task-id "$TASK_ID" \
  --solver "$SOLVER_PATH" \
  --solver-args "--model $MODEL $EXTRA" \
  --runs-dir "$RUNS" \
  --timeout "$TIMEOUT"

# 打印最新 run 的 report 摘要
REPORT=$(ls -td "$RUNS"/*_"$TASK_ID"/report.json 2>/dev/null | head -1)
if [[ -n "$REPORT" ]]; then
  python - "$REPORT" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print("\n=== report:", sys.argv[1])
for k in ("task_id","model","total_score","total_score_raw","audit_passed",
          "solver_status","solver_wall_clock_sec","failure_reason"):
    if k in r: print(f"  {k}: {r[k]}")
EOF
fi