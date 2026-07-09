#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import time
import signal
from pathlib import Path


ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = ROOT / "analysis" / "paper_abc_l20"
LOG_DIR = OUT_DIR / "logs"
STATUS_PATH = OUT_DIR / "status.json"


COMMON = [
    "--geotype", "unstructured",
    "--space_dim", "3",
    "--model", "Transolver",
    "--n_hidden", "256",
    "--n_heads", "8",
    "--n_layers", "8",
    "--mlp_ratio", "2",
    "--slice_num", "32",
    "--batch-size", "1",
    "--epochs", "200",
    "--eval", "0",
]


DATASETS = {
    "aircraft": {
        "a": {
            "method": "Transolver",
            "source_script": "scripts/from_scratch_normal_cond/Transolver_craft.sh",
            "args": [
                "--data_path", "./aircraft_npys",
                "--loader", "AirCraft",
                "--task", "steady_cond",
                "--dynamics", "craft",
                "--fun_dim", "10",
                "--out_dim", "6",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "50",
            ],
        },
        "b": {
            "method": "w/ Geometry Pre-training",
            "source_script": "scripts/finetune/GeoPT_craft.sh",
            "note": "Repository pretraining fine-tune entry used for the paper b run per user confirmation.",
            "args": [
                "--data_path", "./aircraft_npys",
                "--loader", "AirCraft",
                "--task", "GeoPT_finetune",
                "--dynamics", "craft",
                "--fun_dim", "11",
                "--out_dim", "6",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "50",
                "--finetune", "1",
                "--finetune_name", "GeoPT_8layers",
            ],
        },
        "c": {
            "method": "w/ Geometry Condition",
            "source_script": "scripts/from_scratch_GeoPT_cond/Transolver_craft.sh",
            "args": [
                "--data_path", "./aircraft_npys",
                "--loader", "AirCraft",
                "--task", "GeoPT_finetune",
                "--dynamics", "craft",
                "--fun_dim", "11",
                "--out_dim", "6",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "50",
            ],
        },
    },
    "nasa": {
        "a": {
            "method": "Transolver",
            "source_script": "scripts/from_scratch_normal_cond/Transolver_nasa.sh",
            "args": [
                "--data_path", "./nasa_npys",
                "--loader", "NASA",
                "--task", "steady_cond",
                "--dynamics", "nasa",
                "--fun_dim", "9",
                "--out_dim", "1",
                "--normalize", "0",
                "--ntrain", "105",
                "--ntest", "44",
            ],
        },
        "b": {
            "method": "w/ Geometry Pre-training",
            "source_script": "scripts/finetune/GeoPT_nasa.sh",
            "note": "Repository pretraining fine-tune entry used for the paper b run per user confirmation.",
            "args": [
                "--data_path", "./nasa_npys",
                "--loader", "NASA",
                "--task", "GeoPT_finetune",
                "--dynamics", "nasa",
                "--fun_dim", "11",
                "--out_dim", "1",
                "--normalize", "0",
                "--ntrain", "105",
                "--ntest", "44",
                "--finetune", "1",
                "--finetune_name", "GeoPT_8layers",
            ],
        },
        "c": {
            "method": "w/ Geometry Condition",
            "source_script": "scripts/from_scratch_GeoPT_cond/Transolver_nasa.sh",
            "args": [
                "--data_path", "./nasa_npys",
                "--loader", "NASA",
                "--task", "GeoPT_finetune",
                "--dynamics", "nasa",
                "--fun_dim", "11",
                "--out_dim", "1",
                "--normalize", "0",
                "--ntrain", "105",
                "--ntest", "44",
            ],
        },
    },
    "dtchull": {
        "a": {
            "method": "Transolver",
            "source_script": "scripts/from_scratch_normal_cond/Transolver_dtchull.sh",
            "args": [
                "--data_path", "./dtchull_npys",
                "--loader", "DTCHull",
                "--task", "steady_cond",
                "--dynamics", "hull",
                "--fun_dim", "8",
                "--out_dim", "4",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "20",
            ],
        },
        "b": {
            "method": "w/ Geometry Pre-training",
            "source_script": "scripts/finetune/GeoPT_dtchull.sh",
            "note": "Repository pretraining fine-tune entry used for the paper b run per user confirmation.",
            "args": [
                "--data_path", "./dtchull_npys",
                "--loader", "DTCHull",
                "--task", "GeoPT_finetune",
                "--dynamics", "hull",
                "--fun_dim", "11",
                "--out_dim", "4",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "20",
                "--finetune", "1",
                "--finetune_name", "GeoPT_8layers",
            ],
        },
        "c": {
            "method": "w/ Geometry Condition",
            "source_script": "scripts/from_scratch_GeoPT_cond/Transolver_dtchull.sh",
            "args": [
                "--data_path", "./dtchull_npys",
                "--loader", "DTCHull",
                "--task", "GeoPT_finetune",
                "--dynamics", "hull",
                "--fun_dim", "11",
                "--out_dim", "4",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "20",
            ],
        },
    },
    "crash": {
        "a": {
            "method": "Transolver",
            "source_script": "scripts/from_scratch_normal_cond/Transolver_crash.sh",
            "args": [
                "--data_path", "./car_crash_npys",
                "--loader", "Car_Crash",
                "--task", "steady_cond",
                "--dynamics", "crash",
                "--fun_dim", "8",
                "--out_dim", "1",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "30",
            ],
        },
        "b": {
            "method": "w/ Geometry Pre-training",
            "source_script": "scripts/finetune/GeoPT_crash.sh",
            "note": "Repository pretraining fine-tune entry used for the paper b run per user confirmation.",
            "args": [
                "--data_path", "./car_crash_npys",
                "--loader", "Car_Crash",
                "--task", "GeoPT_finetune",
                "--dynamics", "crash",
                "--fun_dim", "11",
                "--out_dim", "1",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "30",
                "--finetune", "1",
                "--finetune_name", "GeoPT_8layers",
            ],
        },
        "c": {
            "method": "w/ Geometry Condition",
            "source_script": "scripts/from_scratch_GeoPT_cond/Transolver_crash.sh",
            "args": [
                "--data_path", "./car_crash_npys",
                "--loader", "Car_Crash",
                "--task", "GeoPT_finetune",
                "--dynamics", "crash",
                "--fun_dim", "11",
                "--out_dim", "1",
                "--normalize", "1",
                "--ntrain", "100",
                "--ntest", "30",
            ],
        },
    },
}


def parse_gpu_pool():
    raw = os.environ.get("PAPER_ABC_GPUS", "0,1,2,3,4")
    return [int(x) for x in raw.replace(" ", "").split(",") if x != ""]


def gpu_memory_used(gpu):
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def first_free_gpu(gpus, running):
    busy_by_us = set()
    for job in running:
        proc = job.get("process")
        if proc is None:
            if pid_alive(job.get("pid")):
                busy_by_us.add(job["gpu"])
        elif proc.poll() is None:
            busy_by_us.add(job["gpu"])
    threshold = int(os.environ.get("PAPER_ABC_FREE_MEM_THRESHOLD_MB", "1024"))
    for gpu in gpus:
        if gpu in busy_by_us:
            continue
        try:
            if gpu_memory_used(gpu) <= threshold:
                return gpu
        except Exception:
            continue
    return None


def write_status(status):
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False))
    tmp.replace(STATUS_PATH)


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def infer_finished_state(log_path):
    path = Path(log_path)
    if not path.exists():
        return "failed"
    text = path.read_text(errors="ignore")
    tail = "\n".join(text.splitlines()[-300:])
    if "Traceback (most recent call last)" in tail or "RuntimeError:" in tail:
        return "failed"
    if "test rel_err:" in tail and "test mse:" in tail and "test mae:" in tail:
        return "finished"
    return "finished"


def build_jobs():
    jobs = []
    for dataset in ["aircraft", "nasa", "dtchull", "crash"]:
        for label in ["a", "b", "c"]:
            spec = DATASETS[dataset][label]
            save_name = f"paper_abc_l20_{dataset}_{label}"
            cmd = [
                sys.executable,
                "run.py",
                *COMMON,
                *spec["args"],
                "--save_name",
                save_name,
            ]
            jobs.append(
                {
                    "dataset": dataset,
                    "label": label,
                    "method": spec["method"],
                    "source_script": spec["source_script"],
                    "note": spec.get("note", ""),
                    "save_name": save_name,
                    "cmd": cmd,
                    "log": str(LOG_DIR / f"{dataset}_{label}.log"),
                    "state": "pending",
                }
            )
    return jobs


def main():
    if Path.cwd() != ROOT:
        raise SystemExit(f"Must run from {ROOT}, got {Path.cwd()}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    gpus = parse_gpu_pool()
    resume = os.environ.get("PAPER_ABC_RESUME", "1") != "0" and STATUS_PATH.exists()
    if resume:
        status = json.loads(STATUS_PATH.read_text())
        jobs = status["jobs"]
        status["gpu_pool"] = gpus
        status["resumed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        status["finished_at"] = None
    else:
        jobs = build_jobs()
        status = {
            "root": str(ROOT),
            "output_dir": str(OUT_DIR),
            "gpu_pool": gpus,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None,
            "jobs": jobs,
        }
    write_status(status)

    pending = []
    running = []
    for idx, job in enumerate(jobs):
        if job["state"] == "running":
            if pid_alive(job.get("pid")):
                running.append({"idx": idx, "process": None, "pid": job.get("pid"), "gpu": job.get("gpu")})
            else:
                job["state"] = infer_finished_state(job["log"])
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if job["state"] == "pending":
            pending.append(idx)
    write_status(status)

    while pending or running:
        still_running = []
        for item in running:
            job = jobs[item["idx"]]
            proc = item.get("process")
            if proc is None:
                ret = None if pid_alive(item.get("pid")) else 0
            else:
                ret = proc.poll()
            if ret is None:
                still_running.append(item)
                continue
            if proc is None:
                job["state"] = infer_finished_state(job["log"])
            else:
                job["state"] = "finished" if ret == 0 else "failed"
            job["returncode"] = ret
            job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            write_status(status)
        running = still_running

        while pending:
            gpu = first_free_gpu(gpus, running)
            if gpu is None:
                break
            idx = pending.pop(0)
            job = jobs[idx]
            cmd = [*job["cmd"], "--gpu", str(gpu)]
            log_path = Path(job["log"])
            log_f = log_path.open("w")
            log_f.write("# " + " ".join(cmd) + "\n")
            log_f.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log_f, stderr=subprocess.STDOUT)
            job["state"] = "running"
            job["gpu"] = gpu
            job["pid"] = proc.pid
            job["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            job["cmd"] = cmd
            write_status(status)
            running.append({"idx": idx, "process": proc, "log_f": log_f, "gpu": gpu})

        time.sleep(60)

    for item in running:
        if item.get("log_f") is not None:
            item["log_f"].close()
    status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_status(status)


if __name__ == "__main__":
    main()
