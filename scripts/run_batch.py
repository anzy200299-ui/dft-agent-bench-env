#!/usr/bin/env python3
"""DFT-Agent Bench 批量评测驱动 (100 题主榜, 并发 + 断点续跑)。

用法 (先 source env.sh):
  python scripts/run_batch.py --model qwen3.5-9b --solver v1 \
      [--parallel 6] [--timeout 5400] [--tasks M1_T1_Si_vc_relax,...] [--tag pilot]

- 任务队列: bench/questions/**/*.json (排除 gt_data / SYN 合成题), 共 100 题
- 断点续跑: runs/<tag>/ 下已有 report.json 的 task 自动跳过
- 每题跑完: report/usage/transcript/bash.log 同步到 reports/<tag>/ 留档
- 进度/汇总: runs/<tag>/progress.jsonl + summary.json (实时刷新)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
# bench_root: harness/ solvers/ questions/ pseudos/ 所在目录
ARTIFACT = Path(os.environ.get("DFT_BENCH_ROOT", _REPO / "bench"))
# 留档目录 (report/transcript 副本), 默认仓库内 reports/
OSS_BASE = Path(os.environ.get("DFT_REPORTS_DIR", _REPO / "reports"))
# runs 工作目录 (QE workdir, 放本地盘)
BENCH_BASE = Path(os.environ.get("DFT_RUNTIME_DIR", _REPO / ".runtime"))

_print_lock = threading.Lock()


def log(msg: str):
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def discover_tasks() -> list[str]:
    ids = []
    for p in sorted(ARTIFACT.glob("questions/*/*.json")):
        if "gt_data" in p.parts:
            continue
        # 固定 100 题诊断切片 (M1-M3); SYN_* / SYN2_* 合成题不入主榜
        if p.parent.name.startswith("SYN"):
            continue
        if p.stem.startswith("SYN"):
            continue
        ids.append(p.stem)
    return ids


def existing_reports(runs_dir: Path) -> dict[str, Path]:
    """task_id -> 最新 run_dir (含 report.json)。"""
    found: dict[str, Path] = {}
    for rd in sorted(runs_dir.glob("*_*")):
        if not (rd / "report.json").exists():
            continue
        # 目录名 = <ts>_<task_id>, ts 形如 2026-12-07T12-00-00Z
        m = re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z_(.+)$", rd.name)
        if m:
            found[m.group(1)] = rd
    return found


def find_run_dir(runs_dir: Path, task_id: str) -> Path | None:
    cands = sorted(runs_dir.glob(f"*_{task_id}"))
    return cands[-1] if cands else None


def collect_usage(run_dir: Path) -> dict:
    """从 transcript.json 汇总 token / LLM 轮数 / LLM 墙钟。"""
    tp = run_dir / "workdir" / "transcript.json"
    out = {"llm_turns": 0, "input_tokens": 0, "output_tokens": 0,
           "cache_hit_tokens": 0, "llm_wall_s": 0.0}
    if not tp.exists():
        return out
    try:
        transcript = json.loads(tp.read_text())
    except Exception:
        return out
    out["llm_turns"] = len(transcript)
    for turn in transcript:
        u = turn.get("usage") or {}
        for k in ("input_tokens", "output_tokens", "cache_hit_tokens"):
            v = u.get(k)
            if isinstance(v, (int, float)):
                out[k] += v
        w = turn.get("llm_wall_ms")
        if isinstance(w, (int, float)):
            out["llm_wall_s"] += w / 1000.0
    out["llm_wall_s"] = round(out["llm_wall_s"], 1)
    return out


def sync_report(run_dir: Path, tag: str, task_id: str, usage: dict):
    dest = OSS_BASE / "reports" / tag / run_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    rp = run_dir / "report.json"
    if rp.exists():
        (dest / "report.json").write_text(rp.read_text())
    (dest / "usage.json").write_text(json.dumps(usage, indent=2))
    # 轨迹留档: transcript.json (LLM 逐轮) + bash.log (命令与输出)
    for name in ("transcript.json", "bash.log"):
        src = run_dir / "workdir" / name
        if src.exists():
            try:
                (dest / name).write_bytes(src.read_bytes())
            except OSError as e:
                log(f"sync {name} failed for {task_id}: {e}")


def run_one(task_id: str, args, env: dict, runs_dir: Path, progress_fp) -> dict:
    tag = args.tag
    solver_path = (ARTIFACT / "solvers/v1/agent/solve.py" if args.solver == "v1"
                   else ARTIFACT / "solvers/v5_1/solve.py")
    extra = "" if args.solver == "v1" else " --no-experience"
    if args.solver == "v5_1":
        # v5.1 CPU 口径: 系统提示走 mpirun -np N; 知识层用确定性分类器
        env = {**env, "QE_BACKEND": "cpu", "DFT_DISABLE_CONFIG_ADVISOR_LLM": "1"}
    solver_args = (
        f"--model {args.model}{extra} "
        f"--max-turns {args.max_turns} "
        f"--max-output-tokens {args.max_output_tokens}"
    )
    cmd = [
        sys.executable, str(ARTIFACT / "harness/run.py"),
        "--task-id", task_id,
        "--solver", str(solver_path),
        "--solver-args", solver_args,
        "--runs-dir", str(runs_dir),
        "--timeout", str(args.timeout),
    ]
    t0 = time.monotonic()
    log(f"START {task_id}")
    harness_log = runs_dir / f"harness_{task_id}.log"
    with open(harness_log, "w") as lf:
        proc = subprocess.run(cmd, cwd=BENCH_BASE, env=env,
                              stdout=lf, stderr=subprocess.STDOUT,
                              timeout=args.timeout + 600)
    wall = round(time.monotonic() - t0, 1)
    run_dir = find_run_dir(runs_dir, task_id)
    report = {}
    usage = {}
    if run_dir:
        usage = collect_usage(run_dir)
        rp = run_dir / "report.json"
        if rp.exists():
            report = json.loads(rp.read_text())
        sync_report(run_dir, tag, task_id, usage)
    rec = {
        "task_id": task_id,
        "harness_exit": proc.returncode,
        "wall_s": wall,
        "total_score": report.get("total_score"),
        "total_score_raw": report.get("total_score_raw"),
        "audit_passed": report.get("audit_passed"),
        "failure_reason": report.get("failure_reason"),
        "solver_status": report.get("solver_status"),
        **usage,
        "run_dir": str(run_dir) if run_dir else None,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with _print_lock:
        with open(progress_fp, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"DONE  {task_id} score={rec['total_score']} "
        f"raw={rec['total_score_raw']} exit={proc.returncode} "
        f"wall={wall}s in_tok={usage.get('input_tokens')} out_tok={usage.get('output_tokens')}")
    return rec


def write_summary(runs_dir: Path, tag: str, model: str):
    recs = []
    pf = runs_dir / "progress.jsonl"
    if pf.exists():
        for line in pf.read_text().splitlines():
            if line.strip():
                recs.append(json.loads(line))
    # 加上历史(断点续跑前的)报告
    seen = {r["task_id"] for r in recs}
    for tid, rd in existing_reports(runs_dir).items():
        if tid in seen:
            continue
        rp = json.loads((rd / "report.json").read_text())
        u = {}
        up = rd / "usage.json"
        if up.exists():
            u = json.loads(up.read_text())
        else:
            u = collect_usage(rd)
        recs.append({"task_id": tid, "total_score": rp.get("total_score"),
                     "total_score_raw": rp.get("total_score_raw"),
                     "audit_passed": rp.get("audit_passed"),
                     "failure_reason": rp.get("failure_reason"), **u})
    n = len(recs)
    scored = [r for r in recs if isinstance(r.get("total_score"), (int, float))]
    summary = {
        "tag": tag, "model": model, "n_finished": n,
        "n_scored": len(scored),
        "mean_total_score": round(sum(r["total_score"] for r in scored) / len(scored), 4) if scored else None,
        "mean_raw_score": round(sum(r.get("total_score_raw") or 0 for r in recs) / n, 4) if n else None,
        "n_audit_passed": sum(1 for r in recs if r.get("audit_passed")),
        "n_failed": sum(1 for r in recs if r.get("failure_reason")),
        "sum_input_tokens": sum(r.get("input_tokens") or 0 for r in recs),
        "sum_output_tokens": sum(r.get("output_tokens") or 0 for r in recs),
        "sum_llm_turns": sum(r.get("llm_turns") or 0 for r in recs),
        "sum_wall_s": round(sum(r.get("wall_s") or 0 for r in recs), 1),
        "per_task": sorted(recs, key=lambda r: r["task_id"]),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (runs_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    dest = OSS_BASE / "reports" / tag
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--solver", default="v1", choices=["v1", "v5_1"])
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--tasks", default=None, help="逗号分隔 task_id; 默认全量 100")
    ap.add_argument("--tag", default=None, help="默认 <model>-<solver>")
    ap.add_argument("--omp-threads", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--max-output-tokens", type=int, default=4096)
    ap.add_argument("--provider-config", default=None,
                    help="providers.yaml; 默认: qwen* 走 providers-local.yaml, 其余 providers-api.yaml")
    ap.add_argument("--system-prompt", default=None,
                    help="override DFT_SYSTEM_PROMPT (default: solver bundled system.txt)")
    ap.add_argument("--qe-np", type=int, default=1)
    args = ap.parse_args()
    args.tag = args.tag or f"{args.model}-{args.solver}"

    runs_dir = BENCH_BASE / "runs" / args.tag
    runs_dir.mkdir(parents=True, exist_ok=True)

    py_prefix = Path(os.environ.get("DFT_BENCH_CONDA_PREFIX", BENCH_BASE / "py"))
    env = os.environ.copy()
    env["DFT_BENCH_CONDA_PREFIX"] = str(py_prefix)
    env["PATH"] = f"{BENCH_BASE / 'qe-bin'}:{py_prefix / 'bin'}:" + env.get("PATH", "")
    env["QE_GPU_WRAPPER_DIR"] = str(BENCH_BASE / "qe-bin")
    env["QE_GPU_NP"] = str(args.qe_np)
    env["QE_MPI_NP"] = str(args.qe_np)
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["DFT_PREFACE_BROKEN"] = "0"
    if args.system_prompt:
        env["DFT_SYSTEM_PROMPT"] = str(Path(args.system_prompt).resolve())
    else:
        env.pop("DFT_SYSTEM_PROMPT", None)

    if args.provider_config:
        cfg = Path(args.provider_config).resolve()
    elif args.model.startswith("qwen3.5-9b") or args.model.startswith("qwen35"):
        cfg = _REPO / "providers-local.yaml"
    else:
        cfg = _REPO / "providers-api.yaml"
    env["DFT_SOLVER_CONFIG"] = str(cfg)
    log(f"provider={cfg} max_turns={args.max_turns} max_output_tokens={args.max_output_tokens}")

    all_tasks = discover_tasks()
    if args.tasks:
        want = [t.strip() for t in args.tasks.split(",") if t.strip()]
        bad = [t for t in want if t not in all_tasks]
        if bad:
            sys.exit(f"unknown task ids: {bad}")
        queue = want
    else:
        queue = all_tasks
    done = existing_reports(runs_dir)
    skipped = [t for t in queue if t in done]
    queue = [t for t in queue if t not in done]
    log(f"model={args.model} solver={args.solver} tag={args.tag} "
        f"parallel={args.parallel} queue={len(queue)} skip(done)={len(skipped)}")

    progress_fp = runs_dir / "progress.jsonl"
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futs = {pool.submit(run_one, t, args, env, runs_dir, progress_fp): t
                for t in queue}
        n_done = 0
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                fut.result()
            except Exception as e:
                log(f"ERROR {t}: {type(e).__name__}: {e}")
            n_done += 1
            s = write_summary(runs_dir, args.tag, args.model)
            log(f"PROGRESS {n_done}/{len(queue)} "
                f"mean_score={s['mean_total_score']} "
                f"in_tok={s['sum_input_tokens']:,} out_tok={s['sum_output_tokens']:,}")
    s = write_summary(runs_dir, args.tag, args.model)
    log(f"ALL DONE. summary: {runs_dir / 'summary.json'}")
    log(json.dumps({k: v for k, v in s.items() if k != "per_task"}, ensure_ascii=False))


if __name__ == "__main__":
    main()