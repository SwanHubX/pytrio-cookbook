"""准备 swegym：下数据集、用官方 harness 生成每道题的评分脚本、写任务文件、拉镜像。只做一次。

官方 harness（SWE-bench 的 SWE-Gym 分支）不在 PyPI 上，也不进项目依赖，跑这个脚本时用 uv 临时装上：

    uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
           python prepare.py [--split train|validation] [--limit 8]

    --split     train（默认）从 SWE-Gym 的 293 道题里去掉 MONAI 的 53 道，把剩下的 240 道写入 tasks.jsonl。
                validation 从 SWE-bench 的 23 道验证题里去掉 8 道镜像有问题的题，把剩下的 15 道作为测试集写入 tasks.validation.jsonl。
    --limit N   小规模试跑时只准备筛选后的前 N 道。复现完整的 60 步训练时省略这个参数。
    --verify    不写任务文件、不拉镜像，而是把每道题标准答案的 patch 走一遍评分流程（要 Docker 和 Rondo-RL）：
                全部应得 1。先证明评分本身是对的，再去跑模型。可通过 --rondo-dir 或环境变量 RONDO_RL_DIR 指定 Rondo-RL 仓库路径。
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = "NovaSky-AI/SkyRL-v0-293-data"
DATASET_REVISION = "25f0e2f3b982d8dd0c1e59979341e5297e5aee31"  # 服务器这轮训练用的快照，保留原始题序
# 镜像在 Docker Hub 的哪个账号下、instance_id 里的 __ 在仓库名里写成什么。SWE-Gym 和 SWE-bench 各有各的写法：
# xingyaoww/sweb.eval.x86_64.getmoto_s_moto-7365、swebench/sweb.eval.x86_64.sqlfluff_1776_sqlfluff-1625
ACCOUNTS = {"train": ("xingyaoww", "_s_"), "validation": ("swebench", "_1776_")}
# validation split 里有 8 道题的官方镜像坏了，标准答案也得 0 分（2026-11-30 用 --verify 查出来的）。这些镜像后来被重新构建过：
# pvlib 的 5 道，环境里 numpy 是 2.x，而那个版本的代码还在用 np.Inf，一 import 就报错；pydicom 的 2 道，pytest 是 8.x，
# 测试里 nose 风格的 setup() 不再被调用；pyvista 的 1 道，镜像里没有 libGL，vtk 导不进来。谁都做不出来：评测集里不要，镜像也不拉
BROKEN = {
    "pvlib__pvlib-python-1072",
    "pvlib__pvlib-python-1154",
    "pvlib__pvlib-python-1606",
    "pvlib__pvlib-python-1707",
    "pvlib__pvlib-python-1854",
    "pyvista__pyvista-4315",
    "pydicom__pydicom-1139",
    "pydicom__pydicom-1413",
}
EVAL_TIMEOUT = 1200  # 秒。官方脚本会先重装仓库再跑测试；和 config.yaml 里的 eval_timeout 一致
JOBS = 8  # --verify 同时评几道题


def import_rondo(rondo_dir: Path | None):
    """按需导入外部 Rondo-RL 的 box 与 eval 模块（优先 PYTHONPATH，其次 --rondo-dir / RONDO_RL_DIR）。"""
    if rondo_dir is not None:
        src_dir = rondo_dir.expanduser().resolve() / "src"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
    try:
        from rondo import box, eval as rondo_eval

        return box, rondo_eval
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "未找到 rondo 模块。请先克隆 https://github.com/KMnO4-zx/Rondo-RL ，"
            "然后通过 PYTHONPATH=/path/to/Rondo-RL/src、RONDO_RL_DIR=/path/to/Rondo-RL "
            "或 --rondo-dir 指定路径。"
        ) from exc


def pull_images(images: list[str], rondo_dir: Path | None) -> None:
    """优先调用 rondo.box.pull 拉取镜像；未配置 Rondo-RL 时直接调用 docker pull。"""
    if rondo_dir is not None:
        src_dir = rondo_dir.expanduser().resolve() / "src"
        if src_dir.is_dir() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
    try:
        from rondo import box

        box.pull(images)
        return
    except ModuleNotFoundError:
        pass

    for image in dict.fromkeys(images):
        subprocess.run(["docker", "pull", image], check=True)


def included(instance: dict, split: str) -> bool:
    if split == "train":
        return instance["repo"].lower() != "project-monai/monai"  # 这轮训练跳过了镜像较大的 MONAI
    return instance["instance_id"] not in BROKEN


def instances(split: str) -> Iterator[tuple[dict, object]]:
    """一个 split 里的题：(instance, 官方 harness 给它生成的 TestSpec)。

    直接读 parquet：datasets.load_dataset 读不了这个数据集（train 和 validation 两个 split 的列类型对不上）。
    三个依赖（pyarrow、huggingface_hub、swegym）都只在跑这个脚本时临时装，所以在这里才 import。
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from swegym.harness.test_spec import make_test_spec

    path = hf_hub_download(
        repo_id=DATASET,
        filename=f"{split}.parquet",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    for row in pq.read_table(path, columns=["instance"]).to_pylist():
        instance = row["instance"]
        if included(instance, split):
            yield instance, make_test_spec(instance)


def task_of(instance: dict, spec, split: str) -> dict:
    """一道题。instruction 是 problem_statement 的原文；评分脚本和要过的测试都由官方 harness 给出。
    instance 里还有一份标准答案 patch，只给 --verify 用，不写进任务。"""
    account, sep = ACCOUNTS[split]
    return {
        "id": instance["instance_id"],
        "instruction": instance["problem_statement"].strip(),
        "image": f"{account}/sweb.eval.{spec.arch}.{instance['instance_id'].lower().replace('__', sep)}:latest",
        "repo": "/testbed",
        "setup": "export PATH=/opt/miniconda3/envs/testbed/bin:$PATH",  # 镜像里装好依赖的 conda 环境
        "test": {
            "script": spec.eval_script,
            "fail_to_pass": spec.FAIL_TO_PASS,
            "pass_to_pass": spec.PASS_TO_PASS,
        },
    }


def verify(instance: dict, spec, split: str, out_dir: Path, box, rondo_eval) -> tuple[str, float]:
    """把标准答案打进 session 容器，再走 eval.score：和评分 agent 的改动是同一条路
    （取 patch → 干净容器里打上 → 跑官方脚本 → 判分）。"""
    task = task_of(instance, spec, split)
    sid = f"rondo-verify-{task['id']}"
    box.start(sid, task["image"])
    try:
        box.run(sid, f"cd {task['repo']} && git apply -v -", timeout=None, stdin=instance["patch"])
        return task["id"], rondo_eval.score(sid, task, EVAL_TIMEOUT, out_dir)
    finally:
        box.remove(sid)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--split", choices=ACCOUNTS, default="train", help="数据集的哪个 split（默认 train）")
    parser.add_argument("--limit", type=int, help="只准备前 N 道题")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="把标准答案走一遍评分流程（要 Docker 和 Rondo-RL），不写任务文件、不拉镜像",
    )
    parser.add_argument(
        "--skip-pull",
        action="store_true",
        help="只生成任务清单，不拉取 Docker 镜像",
    )
    parser.add_argument(
        "--rondo-dir",
        type=Path,
        default=Path(os.environ["RONDO_RL_DIR"]) if os.environ.get("RONDO_RL_DIR") else None,
        help="Rondo-RL 仓库根目录（默认读取环境变量 RONDO_RL_DIR）",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须是正整数")
    rows = list(islice(instances(args.split), args.limit))

    if args.verify:
        box, rondo_eval = import_rondo(args.rondo_dir)
        out_dir = HERE / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-verify-{args.split}"
        out_dir.mkdir(parents=True)
        with ThreadPoolExecutor(JOBS) as pool:
            rewards = dict(pool.map(lambda row: verify(*row, args.split, out_dir, box, rondo_eval), rows))
        for task_id, reward in rewards.items():
            print(f"{reward:.0f}  {task_id}")
        failed = [task_id for task_id, reward in rewards.items() if reward != 1.0]
        if failed:
            sys.exit(f"{len(failed)} 道题的标准答案没得 1：{failed}\n测试输出在 {out_dir}")
        return

    tasks = [task_of(*row, args.split) for row in rows]
    out = HERE / ("tasks.jsonl" if args.split == "train" else f"tasks.{args.split}.jsonl")
    out.write_text("".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks))
    if not args.skip_pull:
        pull_images([task["image"] for task in tasks], args.rondo_dir)
    print(f"{len(tasks)} 道题写进了 {out}")


if __name__ == "__main__":
    main()
