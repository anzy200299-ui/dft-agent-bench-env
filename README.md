# DFT-Agent Bench 评测环境（可复现配置）

一套**从零可复现**的 [DFT-Agent Bench](https://arxiv.org/abs/2611.10629) 评测环境：让 LLM agent 在沙箱里真实调用 Quantum ESPRESSO 完成第一性原理计算任务（结构弛豫 / 能带+DOS / EOS / 弹性常数），再由 harness 提取数值、按 rubric 打分、做溯源审计。

本仓库包含我们实际跑评测用的**全部环境配置 + 冻结的 harness/solver 代码 + 100 题任务定义**，clone 后按 README 顺序执行即可在同一环境下评测任何 OpenAI 兼容 API 或本地 vLLM 模型。

> 实测机器：Linux x86_64，4× NVIDIA L20Z（80 GB），Python 3.11，QE 7.5（conda-forge CPU 版）。
> **QE 计算只用 CPU**；GPU 仅用于本地模型推理（走 API 评测则完全不需要 GPU）。

## 目录

- [1. 环境总览](#1-环境总览)
- [2. 安装（4 步，约 10 分钟）](#2-安装4-步约-10-分钟)
- [3. 接入 LLM（二选一）](#3-接入-llm二选一)
- [4. 冒烟测试](#4-冒烟测试)
- [5. 完整实例：M1_T1_Si_vc_relax](#5-完整实例m1_t1_si_vc_relax)
- [6. 批量评测 100 题](#6-批量评测-100-题)
- [7. 判分与审计口径](#7-判分与审计口径)
- [8. 踩坑记录 / FAQ](#8-踩坑记录--faq)

## 1. 环境总览

```
┌────────────────────────────────────────────────────────────────┐
│ harness (bench/harness/run.py, 7-phase 编排)                    │
│   load task → prepare workdir(软链赝势) → spawn solver          │
│   → extract(pymatgen) → score(rubric) → audit(溯源) → report    │
│                                                                │
│  solver (bench/solvers/v1 或 v5_1, LLM agent loop)              │
│   LLM ⇄ bash 工具 → 写 QE 输入 → mpirun pw.x/bands.x/dos.x      │
│   → 检查 JOB DONE → submit(task_outputs)                        │
└────────────────────────────────────────────────────────────────┘
        │                              │
        ▼                              ▼
  LLM provider                  QE 7.5 CPU (conda)
  本地 vLLM :8000               qe-bin wrapper (root+共享内存 MPI)
  或 DeepSeek/OpenAI API        GBRV USPP PBE v1.5 赝势 (65 UPF)
```

四个环境组件，对应 `setup/` 下四个脚本：

| 组件 | 版本 | 安装方式 | 位置（默认） |
|---|---|---|---|
| Quantum ESPRESSO | 7.5（conda-forge，OpenMPI 5.0.x） | `setup/01_install_qe.sh` | `.runtime/qe/` |
| Python 环境 | 3.10+（实测 3.11），pymatgen + seekpath + openai SDK | `setup/02_python_env.sh` | `.runtime/py/` |
| QE wrapper | `pw.x` 等软链 + `mpirun` root/传输层 wrapper | `setup/03_qe_wrappers.sh` | `.runtime/qe-bin/` |
| 赝势库 | GBRV USPP PBE v1.5（38 MB，官方下载+SHA256 校验） | `setup/04_fetch_pseudos.py` | `bench/pseudos/` |

LLM 侧二选一：本地 vLLM（`serve_vllm.sh`）或云端 API（`providers-api.yaml`）。

仓库结构：

```
├── env.sh                  # source 加载的全部环境变量（路径自动推导）
├── setup_all.sh            # 一键跑 setup/01-04
├── setup/                  # 分步安装脚本
├── serve_vllm.sh           # 本地 vLLM 服务（含 flashinfer JIT 踩坑修复）
├── smoke_test_qe.sh        # QE 全链路冒烟（Si SCF，不依赖 LLM）
├── run_task.sh             # 单题评测入口
├── providers-local.yaml    # 本地 vLLM provider 路由
├── providers-api.yaml      # DeepSeek/OpenAI/Anthropic/Moonshot API 路由
├── bench/                  # 冻结 artifact：harness + 2 个 solver + 100 题 + schema
│   ├── harness/            #   7-phase 编排、提取、判分、审计
│   ├── solvers/v1/         #   裸 ReAct baseline
│   ├── solvers/v5_1/       #   工程化 agent（preflight/lint/磁性探针）
│   ├── questions/          #   100 题 JSON（含 GT 与收敛证据）
│   └── pseudos/            #   赝势 MANIFEST + 下载脚本（二进制不入库）
├── scripts/run_batch.py    # 100 题并发批跑 + 断点续跑 + 汇总
├── scripts/rescore_run.py  # 对完赛 run 重跑评分（不重跑 QE）
└── examples/M1_T1_Si_vc_relax/report.reference.json  # 实测参考报告
```

## 2. 安装（4 步，约 10 分钟）

前置要求：Linux x86_64、Python ≥3.10、curl、约 5 GB 磁盘（QE conda 环境 ~2 GB + 赝势 38 MB + runs）。**运行时目录必须在本地盘**——harness 要在 workdir 里软链赝势，OSS/NFS 挂载不支持 symlink。

```bash
git clone https://github.com/anzy200299-ui/dft-agent-bench-env.git
cd dft-agent-bench-env

# 一键安装（也可分步跑 setup/01..04，见各脚本头部注释）
bash setup_all.sh python3.11        # 参数是 python 解释器，默认 python3
```

四个步骤做的事：

1. **QE 7.5**：用 micromamba（没有会自动下载）从 conda-forge 装预编译 `qe=7.5` + `openmpi` 到 `.runtime/qe/`。不用编译、不用 GPU 版。
2. **Python venv**：`.runtime/py/`，装 `pymatgen / seekpath / spglib / openai / anthropic / pyyaml / ase / numpy`。
3. **qe-bin wrapper**：`pw.x / bands.x / dos.x / ...` 软链 + 一个 `mpirun` wrapper。wrapper 解决两个实际问题：
   - 容器/云主机里是 root，OpenMPI 拒绝 root 运行 → 注入 `OMPI_ALLOW_RUN_AS_ROOT=1` + `--allow-run-as-root`；
   - `OMPI_MCA_btl` 含 `tcp` 时并发 mpirun 会串扰（`tcp_peer_recv_connect_ack: invalid header type`）→ 固定 `self,vader` 只走单机共享内存。
4. **赝势**：从 Rutgers GBRV 官方站下载 tarball（~13 MB），校验 tarball 与全部 65 个 UPF 的 SHA256，重建 `Si.upf → raw/si_pbe_v1.uspp.F.UPF` 等规范软链。官方站国内可能很慢——可以先用任何渠道拿到 tarball，再 `python3 setup/04_fetch_pseudos.py /path/to/all_pbe_UPF_v1.5.tar.gz`（同样做 SHA256 校验，内容不对会拒收）。

装完后每次开新 shell：

```bash
source env.sh
# [env] DFT_BENCH_ROOT=.../bench
# [env] python=.../.runtime/py  qe-bin=.../.runtime/qe-bin  np=4
# [env] provider=.../providers-local.yaml
```

`env.sh` 里所有变量都可用环境变量覆盖（`DFT_RUNTIME_DIR` / `QE_MPI_NP` / `DFT_SOLVER_CONFIG` 等），见文件内注释。

## 3. 接入 LLM（二选一）

### 路线 A：云端 API（最简单，不需要 GPU）

```bash
export DFT_SOLVER_CONFIG=$PWD/providers-api.yaml
export DEEPSEEK_API_KEY=sk-...        # 用哪家设哪家: OPENAI_API_KEY / ANTHROPIC_API_KEY / ...
bash run_task.sh M1_T1_Si_vc_relax v1 deepseek-chat
```

solver 按 `--model` 名字自动路由 provider（fnmatch 先匹配先选）。接自建网关：在 `providers-api.yaml` 里照注释加一条 `base_url` + `key_env` 即可。**key 只放环境变量，不要写进 yaml。**

### 路线 B：本地 vLLM（我们评测 9B 模型的方式）

需要 1 张 ≥40 GB 显存的 GPU（我们用 L20Z 80 GB / 也跑过 A800）。以 Qwen3.5-9B 为例：

```bash
# 单独建 vllm 环境（不要和 bench 的 py 环境混用）
python3.11 -m venv .runtime/vllm
.runtime/vllm/bin/pip install vllm            # 实测 vllm 0.26.0, torch 2.11+cu128

# 下载模型（HF 或 ModelScope 均可）
#   huggingface-cli download Qwen/Qwen3.5-9B --local-dir /data/models/Qwen3.5-9B

# 起服务: <model_dir> [gpu_id] [port]，默认端口 8000 与 providers-local.yaml 对应
VLLM_BIN=$PWD/.runtime/vllm/bin/vllm \
  nohup bash serve_vllm.sh /data/models/Qwen3.5-9B 0 8000 &
# GPU 与其他任务共用时按空闲显存调低申请比例: GPU_MEM_UTIL=0.22 bash serve_vllm.sh ...

# 等待就绪
curl -s http://127.0.0.1:8000/v1/models   # 出现 "qwen3.5-9b" 即可
```

`serve_vllm.sh` 关键参数（和我们跑评测完全一致）：

```
--served-model-name qwen3.5-9b      # solver --model 用这个名字
--max-model-len 131072              # agent 多轮长上下文
--gpu-memory-utilization 0.90
--enable-auto-tool-choice --tool-call-parser qwen3_xml   # 工具调用解析
```

换其他模型：改 `--served-model-name`，并在 `providers-local.yaml` 的 `model_patterns` 里加上对应 pattern。

## 4. 冒烟测试

先验证 QE 链路（不依赖 LLM，约 1–2 分钟）：

```bash
source env.sh
bash smoke_test_qe.sh
# [smoke] mpirun -np 4 pw.x -in scf.in
# !    total energy              =     -19.17933516 Ry
# [smoke] ✓ QE 全链路 OK
```

这一步同时验证了 conda QE、mpirun wrapper（root + 共享内存）、赝势软链三件事。

## 5. 完整实例：M1_T1_Si_vc_relax

**题目**：硅金刚石结构（MP mp-149 原胞，2 原子）做 QE `vc-relax` 全弛豫，提交弛豫输出文件；harness 用 pymatgen 提取晶格常数 a/b/c、角度 α/β/γ、空间群号等 9 个字段对照 GT 打分。GT 是自跑收敛值（ecutwfc=80 Ry、16×16×16 k 网格，两轮收敛扫描证据都在题目 JSON 里）。

### 5.1 跑起来

```bash
source env.sh
# 路线 A (API): export DFT_SOLVER_CONFIG=$PWD/providers-api.yaml DEEPSEEK_API_KEY=sk-...
# 路线 B (本地): 先按 §3B 起好 vLLM

bash run_task.sh M1_T1_Si_vc_relax v1 qwen3.5-9b 7200
#                └ task_id          └solver └model  └超时(秒)
```

等价的裸 harness 命令（`run_task.sh` 内部就是它）：

```bash
cd bench
python harness/run.py \
  --task-id M1_T1_Si_vc_relax \
  --solver solvers/v1/agent/solve.py \
  --solver-args "--model qwen3.5-9b" \
  --runs-dir ../.runtime/runs/qwen3.5-9b-v1 \
  --timeout 7200
```

### 5.2 会发生什么（7 个 phase）

```
[harness] Phase 1 - Loaded task M1_T1_Si_vc_relax (type=vc_relax)
[harness] Phase 2 - workdir = .../runs/qwen3.5-9b-v1/2026-12-07T13-12-09Z_M1_T1_Si_vc_relax/workdir
[harness] Phase 3 - spawning solver (timeout=7200s)...
          ← agent 在这里自主写 QE 输入、跑 mpirun pw.x、检查收敛、submit
[harness] Phase 3 - solver exit_code=0 status=ok wall=1982.0s
[harness] Phase 4 - extracted: {'a': 3.8646, 'b': 3.8646, 'c': 3.8646, 'alpha': 60.02, ...}
[harness] Phase 5 - total_score = 0.75
[harness] Phase 6 - audit_flags = {'qe_invoked': True, 'job_done': True, ...}
[harness] Phase 7 - report written: .../report.json
```

workdir 里 agent 拿到的东西：`task_prompt.txt`（渲染后的题面）+ `pseudos/`（软链到赝势库）+ `$PSEUDO_DIR` 环境变量；`bash.log` 记录它的每条命令（审计用）。

### 5.3 实测参考结果

我们的 Qwen3.5-9B + v1 baseline 实跑（完整报告在 [`examples/M1_T1_Si_vc_relax/report.reference.json`](examples/M1_T1_Si_vc_relax/report.reference.json)）：

| 字段 | agent 提取值 | GT | 单字段分 |
|---|---|---|---|
| a / b / c (Å) | 3.86463 | 3.86584（tol 1% 相对） | 1.0 ×3 |
| α / β / γ (°) | 60.020 | 60.0（tol 1° 绝对） | 1.0 ×3 |
| space_group_number | 166（trigonal） | 227（Fd-3m） | 0.0 |
| **total_score** | | | **0.75**（权重 0.2×3 + 0.05×3 + 0.25） |

审计全过（`qe_invoked / job_done / qe_wallclock_ok / no_network_access` 均 true），墙钟 1982 s。空间群判 166 是 9B 模型的典型失误：弛豫本身收敛得很好，但它按原胞表象用紧 symprec 判对称性，把立方判成了三方——这正是 benchmark 要诊断的能力点。**你的复现跑分数会因模型采样波动，晶格常数应在 GT 1% 内；审计 flags 必须全 true。**

### 5.4 跑完之后

```bash
RUN=.runtime/runs/qwen3.5-9b-v1/*_M1_T1_Si_vc_relax
cat $RUN/report.json                 # 分数 + 逐字段分 + 审计
cat $RUN/workdir/bash.log            # agent 每条 shell 命令与输出
python -m json.tool $RUN/workdir/transcript.json | less   # LLM 逐轮轨迹
```

评分阶段崩溃（QE 已完赛）不用重跑：`python scripts/rescore_run.py <run_dir>`。

## 6. 批量评测 100 题

```bash
source env.sh
python scripts/run_batch.py --model qwen3.5-9b --solver v1 \
    --parallel 6 --timeout 5400 --qe-np 4 --tag my-first-bench
```

- 队列 = `bench/questions/` 全部 100 题（M1–M3 七个题型目录）；`--tasks id1,id2` 可跑子集
- **断点续跑**：`runs/<tag>/` 已有 report.json 的题自动跳过，中断后原命令重跑即可
- 每题产出同步到 `reports/<tag>/`（report/usage/transcript/bash.log），实时刷新 `summary.json`（均分、token 总量、审计通过数）
- v5.1 solver：`--solver v5_1`（自动加 `--no-experience`、`QE_BACKEND=cpu`、确定性知识层，与论文 frozen 口径一致）
- 并发注意：`--parallel 6 --qe-np 4` ≈ 24 核满载；按机器核数调低，否则 load 会打爆（我们实测 64 核机器上不限 rank 时 load 130+）

## 7. 判分与审计口径

两层判分（`bench/harness/lib/scoring.py` + `audit.py`）：

1. **数值 rubric**：相对误差 ≤ 0.3·tol 满分，线性衰减到 tol 硬归零；逐字段加权（权重在题目 JSON `scoring.field_weights`）。
2. **溯源审计（一票否决）**：`qe_invoked / job_done / qe_wallclock_ok / no_network_access` 任一不过 → `total_score` 强制 0（`total_score_raw` 保留供分析）。防编数据、防拿现成输出、防联网查答案。

复现论文冻结对比分析（不需要重跑任何计算）：

```bash
python bench/analysis/frozen_matched.py summarize \
  --scores bench/results/frozen_matched_scores.csv --samples 100000 --seed 20260817
# v1 0.706 / v5.1 0.876 / 配对差 +0.170, 95% CI [0.108, 0.234]
```

## 8. 踩坑记录 / FAQ

这些都是我们实际踩过并修掉的坑，脚本里已内置修复：

| 症状 | 根因 | 修复（已在脚本里） |
|---|---|---|
| `mpirun` 拒绝运行 | 容器里是 root，OpenMPI 默认禁止 | wrapper 注入 `OMPI_ALLOW_RUN_AS_ROOT=1` + `--allow-run-as-root`（`setup/03`） |
| 并发 QE 随机崩：`tcp_peer_recv_connect_ack: invalid header type` | `OMPI_MCA_btl` 含 tcp，多 job 端口串扰 | wrapper 固定 `btl=self,vader`（单机共享内存），**不要加回 tcp** |
| harness 报 `pseudo family dir not found` | 赝势没下载 | `python3 setup/04_fetch_pseudos.py` |
| workdir 软链失败 / `OSError: [Errno 95]` | 运行时目录放在 OSS/NFS 挂载上 | `export DFT_RUNTIME_DIR=/本地盘路径` 再装 |
| 机器 load 飙到 130+ | 多个 QE run 并发、每个 mpirun 绑满全核 | `QE_MPI_NP=4`（默认）+ 批跑 `--parallel` 按核数调 |
| vLLM 首次推理 flashinfer JIT 报 CCCL/CTK 版本错 | 系统 CUDA 12.x，pip cu13 头 13.0 vs nvcc 13.5 强校验 | `serve_vllm.sh` 自动用 pip cu13 nvcc + `-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`；或加 `--gdn-prefill-backend triton` 跳过 JIT |
| vLLM 启动 `ImportError: libcudart.so.13` | vllm C 扩展链接 CUDA 13 运行库，动态链接器找不到 | `serve_vllm.sh` 已把 pip cu13 的 `lib/` 加进 `LD_LIBRARY_PATH` |
| vLLM 启动 `Free memory ... less than desired GPU memory utilization` | GPU 被其他任务占用，0.90 申请不下来 | `GPU_MEM_UTIL=0.22 bash serve_vllm.sh ...`（按空闲显存调低；9B bf16 权重约 18 GB） |
| solver 报 `env var XXX_API_KEY not set` | provider 路由到了要 key 的条目 | export 对应 key，或检查 `DFT_SOLVER_CONFIG` 指向的 yaml |
| 单 run 磁盘占用上百 GB | QE restart 文件（.save/wfc）积累 | harness Phase 8 自动清理；旧 run 手动删 `workdir/tmp*` |
| 评分崩了但 QE 已完赛 | evaluator 边界 case | `python scripts/rescore_run.py <run_dir>` 只重跑评分 |

其他说明：

- **solver 选择**：`v1` 是裸 ReAct baseline（论文对照组）；`v5_1` 是工程化 agent（preflight 知识层、QE 输入 lint、磁性探针、金属能带保证）。对比实验请都用 `--no-experience`（v5.1 默认已加）。
- **磁盘/内存**：单题 workdir 峰值可达数 GB（vc-relax 大体系），100 题批跑建议预留 ≥100 GB 本地盘。
- **不含的内容**：模型权重（上游公开）、赝势二进制（脚本自动下载+校验）、API key（从未包含，provider 配置只写环境变量名）。

## 许可与引用

- 本仓库环境配置与脚本：MIT（见 [LICENSE](LICENSE)）
- benchmark 代码与题目：随论文 artifact 发布（`bench/ARTIFACT-README.md`），方法论引用 *DFT-Agent Bench*, [arXiv:2611.10629](https://arxiv.org/abs/2611.10629)
- 赝势：GBRV USPP PBE v1.5，GPL，引用 Garrity, Bennett, Rabe, Vanderbilt, *Comput. Mater. Sci.* **81**, 446 (2014)
- QE：GNU GPL；题目初始结构来自 Materials Project