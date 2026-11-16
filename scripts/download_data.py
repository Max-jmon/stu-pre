#!/usr/bin/env python
"""下载 OULAD 数据（parquet 镜像）。

说明：OULAD 官方 zip 直链（analyse.kmi.open.ac.uk / schools.stem.open.ac.uk）已失效，
这里改用 GitHub 上的 parquet 镜像 data-edu/oulad（内容等价，7 张表齐全，读取更快）。
数据许可：CC-BY 4.0，引用 Kuzilek et al. (2017), Sci. Data 4:170171。
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPO = "https://github.com/data-edu/oulad.git"


def main():
    dst = RAW / "oulad"
    if dst.exists() and any(dst.iterdir()):
        print("数据已存在：", dst)
        return
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = RAW / "_src" / "data-edu__oulad"
    if not tmp.exists():
        print("克隆镜像仓库...")
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(tmp)], check=True)
    shutil.copytree(tmp / "inst" / "extdata", dst, dirs_exist_ok=True)
    print("完成 ->", dst)
    print("文件：", [p.name for p in sorted(dst.iterdir())])


if __name__ == "__main__":
    sys.exit(main())
