#!/usr/bin/env python3
"""[4/4] 下载 GBRV USPP PBE v1.5 赝势库并重建 <Element>.upf 软链 + 校验。

流程:
  1. 读 bench/pseudos/GBRV_USPP_PBE_v1.5/MANIFEST.json 拿 tarball URL + SHA256
  2. 下载 tarball, 校验 SHA256 (不匹配则退出)
  3. 解压 65 个 UPF 到 raw/
  4. 按 MANIFEST 逐文件校验 SHA256, 重建 <Element>.upf -> raw/<原名> 软链
  5. Hf 特例: Hf.upf -> 标准版, Hf_plus4.upf -> +4 氧化态版

用法: python3 setup/04_fetch_pseudos.py [本地tarball路径]
     或 GBRV_TARBALL=/path/to/all_pbe_UPF_v1.5.tar.gz python3 setup/04_fetch_pseudos.py
     (官方站国内下载可能很慢; 有本地 tarball 就直接用, 同样做 SHA256 校验)
依赖: 仅 Python 标准库 (urllib)。symlink 需要本地盘 (OSS/NFS 挂载不行)。
"""
import hashlib
import json
import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FAM = REPO / "bench" / "pseudos" / "GBRV_USPP_PBE_v1.5"
MANIFEST = FAM / "MANIFEST.json"
RAW = FAM / "raw"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    m = json.loads(MANIFEST.read_text())
    url = m["source_url"].replace("http://", "https://")
    want_tar = m["tarball_sha256"]
    files = m["files"]
    print(f"[pseudos] {len(files)} 个文件, 来源 {url}")

    RAW.mkdir(parents=True, exist_ok=True)
    missing = [f for f in files if not (RAW / f["original_name"]).exists()]
    if missing:
        local = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GBRV_TARBALL")
        with tempfile.TemporaryDirectory() as td:
            tar_path = Path(td) / "gbrv.tar.gz"
            if local:
                print(f"[pseudos] 使用本地 tarball: {local}")
                tar_path = Path(local)
            else:
                print(f"[pseudos] 下载 tarball (~13 MB, 官方站可能较慢; "
                      f"可下载后传参: python3 {sys.argv[0]} /path/to/tar.gz) ...")
                urllib.request.urlretrieve(url, tar_path)
            got = sha256(tar_path)
            if got != want_tar:
                print(f"ERROR: tarball SHA256 不匹配\n 期望 {want_tar}\n 实际 {got}")
                return 2
            print("[pseudos] tarball SHA256 校验通过 ✓")
            with tarfile.open(tar_path) as tf:
                for member in tf.getmembers():
                    name = Path(member.name).name
                    if name.endswith(".UPF"):
                        member.name = name
                        tf.extract(member, RAW)
    else:
        print("[pseudos] raw/ 已齐全, 跳过下载")

    # 逐文件校验 + 重建软链
    n_bad = 0
    for f in files:
        raw = RAW / f["original_name"]
        if not raw.exists():
            print(f"ERROR: 缺文件 {raw.name}")
            n_bad += 1
            continue
        if sha256(raw) != f["sha256"]:
            print(f"ERROR: {raw.name} SHA256 不匹配")
            n_bad += 1
            continue
        link = FAM / f["canonical_name"]
        if link.is_symlink() or link.exists():
            link.unlink()
        try:
            link.symlink_to(Path("raw") / f["original_name"])
        except OSError:
            # OSS/NFS 等不支持 symlink 的挂载: 退化为复制 (功能等价, 多占 38MB)
            import shutil
            shutil.copy2(raw, link)
    if n_bad:
        return 3

    n_links = len(list(FAM.glob("*.upf")))
    print(f"[pseudos] 全部 {len(files)} 个文件 SHA256 校验通过 ✓, {n_links} 个软链就绪")
    print(f"[pseudos] PSEUDO_DIR = {FAM}")
    return 0


if __name__ == "__main__":
    sys.exit(main())