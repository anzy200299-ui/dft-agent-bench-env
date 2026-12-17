#!/usr/bin/env bash
# [2/4] 创建 solver/harness 共用 Python 环境 (venv)
# 用法: bash setup/02_python_env.sh [python3.11]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${DFT_RUNTIME_DIR:-$REPO_ROOT/.runtime}"
PY_PREFIX="$RUNTIME/py"
PY_BIN="${1:-python3}"

if [[ -x "$PY_PREFIX/bin/python" ]]; then
  echo "[py] 已存在: $PY_PREFIX — 跳过创建"
else
  echo "[py] 用 $($PY_BIN --version) 创建 venv → $PY_PREFIX"
  "$PY_BIN" -m venv "$PY_PREFIX"
fi

"$PY_PREFIX/bin/pip" install --upgrade pip -q
# harness + v1 solver 依赖 (与实测版本对齐的下限)
"$PY_PREFIX/bin/pip" install -q \
  "pymatgen>=2024.0" "seekpath>=2.1" "spglib>=2.0" \
  "openai>=2.0" "anthropic>=0.40" "pyyaml>=6.0" \
  "numpy" "ase>=3.22" "pytest>=8.0"

echo "[py] 验证 import ..."
"$PY_PREFIX/bin/python" - <<'EOF'
import pymatgen, seekpath, openai, yaml, numpy
print("pymatgen", pymatgen.__version__ if hasattr(pymatgen,'__version__') else "ok",
      "| seekpath ok | openai", openai.__version__, "| numpy", numpy.__version__)
EOF
echo "[py] 完成 → $PY_PREFIX"