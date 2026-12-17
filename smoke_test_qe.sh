#!/usr/bin/env bash
# QE 环境冒烟测试: 用 Si 金刚石原胞跑一个小 SCF, 验证
# conda QE + mpirun wrapper + 赝势软链全链路可用 (不需要 LLM/GPU)。
# 约 1-2 分钟 (40 Ry / 4x4x4 k 网格, 2 rank)。
# 用法: bash smoke_test_qe.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"

SMOKE="$DFT_RUNTIME_DIR/smoke"
mkdir -p "$SMOKE"
cd "$SMOKE"
ln -sfn "$PSEUDO_DIR" pseudos

cat > scf.in <<'EOF'
&CONTROL
  calculation = 'scf'
  prefix = 'si'
  pseudo_dir = './pseudos'
  outdir = './tmp'
/
&SYSTEM
  ibrav = 0
  nat = 2, ntyp = 1
  ecutwfc = 40.0
  ecutrho = 320.0
/
&ELECTRONS
  conv_thr = 1.0d-8
/
ATOMIC_SPECIES
  Si 28.0855 Si.upf
CELL_PARAMETERS angstrom
  0.000 2.715 2.715
  2.715 0.000 2.715
  2.715 2.715 0.000
ATOMIC_POSITIONS crystal
  Si 0.25 0.25 0.25
  Si 0.00 0.00 0.00
K_POINTS automatic
  4 4 4 0 0 0
EOF

echo "[smoke] mpirun -np ${QE_MPI_NP} pw.x -in scf.in"
"$QE_GPU_WRAPPER_DIR/mpirun" -np "$QE_MPI_NP" "$QE_GPU_WRAPPER_DIR/pw.x" -in scf.in > scf.out 2>&1
if grep -q "JOB DONE." scf.out; then
  grep "!    total energy" scf.out
  echo "[smoke] ✓ QE 全链路 OK ($SMOKE/scf.out)"
else
  echo "[smoke] ✗ 失败, 看 $SMOKE/scf.out"; tail -20 scf.out; exit 1
fi