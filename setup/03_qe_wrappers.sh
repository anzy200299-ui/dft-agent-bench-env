#!/usr/bin/env bash
# [3/4] 生成 qe-bin wrapper 目录:
#   - pw.x / bands.x / dos.x / projwfc.x / pp.x / ph.x 软链到 conda QE
#   - mpirun wrapper: 允许 root 运行 + 固定单机共享内存传输层
# 为什么需要 wrapper:
#   1. conda 版 OpenMPI 以 root 运行必须 --allow-run-as-root (容器/DSW 里都是 root)
#   2. OMPI_MCA_btl 若含 tcp, 多个并发 mpirun 会互相串扰
#      (tcp_peer_recv_connect_ack: invalid header type), 固定 self,vader 只走共享内存
# 用法: bash setup/03_qe_wrappers.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${DFT_RUNTIME_DIR:-$REPO_ROOT/.runtime}"
QE_PREFIX="${QE_PREFIX:-$RUNTIME/qe}"
WRAP="$RUNTIME/qe-bin"

[[ -x "$QE_PREFIX/bin/pw.x" ]] || { echo "ERROR: 先跑 setup/01_install_qe.sh"; exit 1; }
mkdir -p "$WRAP"

for bin in pw.x bands.x dos.x projwfc.x pp.x ph.x; do
  if [[ -x "$QE_PREFIX/bin/$bin" ]]; then
    ln -sf "$QE_PREFIX/bin/$bin" "$WRAP/$bin"
  fi
done

cat > "$WRAP/mpirun" <<EOF
#!/bin/bash
# QE mpirun wrapper — 由 setup/03_qe_wrappers.sh 生成
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
# 单机共享内存传输。不要加 tcp: 并发 mpirun 会串扰
# (tcp_peer_recv_connect_ack: invalid header type)
export OMPI_MCA_btl=self,vader
exec "$QE_PREFIX/bin/mpirun" --allow-run-as-root "\$@"
EOF
chmod +x "$WRAP/mpirun"

echo "[wrap] $WRAP:"
ls -l "$WRAP"
echo "[wrap] 冒烟测试: mpirun -np 2 hostname"
"$WRAP/mpirun" -np 2 hostname
echo "[wrap] 完成"