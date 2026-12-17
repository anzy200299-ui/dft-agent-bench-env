#!/usr/bin/env bash
# [1/4] 安装 Quantum ESPRESSO 7.5 (CPU 版, conda-forge 预编译, 含 OpenMPI 5)
# 装到 $DFT_RUNTIME_DIR/qe, 不需要编译、不需要 GPU。
# 用法: bash setup/01_install_qe.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${DFT_RUNTIME_DIR:-$REPO_ROOT/.runtime}"
QE_PREFIX="$RUNTIME/qe"
mkdir -p "$RUNTIME"

# micromamba: 优先用系统里已有的, 否则下载到 $RUNTIME/bin
MMB=""
for cand in micromamba mamba conda; do
  if command -v "$cand" &>/dev/null; then MMB="$(command -v "$cand")"; break; fi
done
if [[ -z "$MMB" ]]; then
  MMB="$RUNTIME/bin/micromamba"
  if [[ ! -x "$MMB" ]]; then
    echo "[qe] 下载 micromamba ..."
    mkdir -p "$RUNTIME/bin"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xvj -C "$RUNTIME" bin/micromamba >/dev/null
  fi
fi
echo "[qe] 使用包管理器: $MMB"

if [[ -x "$QE_PREFIX/bin/pw.x" ]]; then
  echo "[qe] 已存在: $QE_PREFIX/bin/pw.x — 跳过安装"
else
  # 与实测环境一致: conda-forge qe=7.5 (openmpi 5.0.x, elpa, scalapack)
  # micromamba/mamba/conda 的 create -y -p PREFIX -c CHANNEL 语法一致
  "$MMB" create -y -p "$QE_PREFIX" -c conda-forge qe=7.5 openmpi
fi

echo "[qe] 验证 pw.x ..."
"$QE_PREFIX/bin/pw.x" --version 2>&1 | head -5 || true
echo "[qe] 完成 → $QE_PREFIX"