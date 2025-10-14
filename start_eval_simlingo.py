# %%
import os
import subprocess
import time
import ujson
import shutil
from tqdm.autonotebook import tqdm
from typing import Iterable, Set

def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def _user() -> str:
    # avoid relying on shell expansion inside strings
    return os.environ.get("USER") or os.environ.get("USERNAME") or "unknown"

SLURM_AVAILABLE = _have("sbatch") and _have("squeue") and _have("scancel")

# %%
def get_num_jobs(job_name, username):
    """
    Returns (num_running_jobs, max_num_parallel_jobs).
    Falls back to (0, max) if SLURM is unavailable or command fails.
    """
    try:
        with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
            max_num_parallel_jobs = int(f.read())
    except Exception:
        max_num_parallel_jobs = 1

    if not SLURM_AVAILABLE:
        return 0, max_num_parallel_jobs

    # SLURM branch
    try:
        # Use arg list; emulate your filter using squeue formatting and grep-like filtering in Python
        # Ask for username and name columns; skip header
        len_usrn = len(username)
        env = os.environ.copy()
        env["SQUEUE_FORMAT2"] = f"username:{len_usrn},name:130"
        res = subprocess.run(
            ["squeue", "--sort", "V", "-o", "%u %j"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        if res.returncode != 0:
            return 0, max_num_parallel_jobs
        count = 0
        for ln in res.stdout.splitlines()[1:]:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split(maxsplit=1)
            if not parts:
                continue
            u = parts[0]
            name = parts[1] if len(parts) > 1 else ""
            if u == username and job_name in name:
                count += 1
        return count, max_num_parallel_jobs
    except Exception:
        return 0, max_num_parallel_jobs

# %%
def bash_file_bench2drive(job, port, tm_port, partition_name):
    cfg = job["cfg"]
    route = job["route"]
    route_id = job["route_id"]
    seed = job["seed"]
    viz_path = job["viz_path"]
    result_file = job["result_file"]
    log_file = job["log_file"]
    err_file = job["err_file"]
    job_file = job["job_file"]

    with open(job_file, 'w', encoding='utf-8') as rsh:
        rsh.write(f'''#!/bin/bash
#SBATCH --job-name={cfg["agent"]}_{seed}_{cfg["benchmark"]}_{route_id}
#SBATCH --partition={partition_name}
#SBATCH -o {log_file}
#SBATCH -e {err_file}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40gb
#SBATCH --time=3-00:00
#SBATCH --gres=gpu:1

echo JOB ID $SLURM_JOB_ID

cd {cfg["repo_root"]}

export CARLA_ROOT={cfg["carla_root"]}
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/leaderboard
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/scenario_runner
export LEADERBOARD_ROOT={cfg["repo_root"]}/Bench2Drive/leaderboard
export SCENARIO_RUNNER_ROOT={cfg["repo_root"]}/Bench2Drive/scenario_runner

export SAVE_PATH={viz_path}

python -u {cfg["repo_root"]}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py --routes={route} \
--repetitions=1 \
--track=SENSORS \
--checkpoint={result_file} \
--timeout=600 \
--agent={cfg["agent_file"]} \
--agent-config={cfg["checkpoint"]} \
--traffic-manager-seed={seed} \
--port={port} \
--traffic-manager-port={tm_port}
''')

# %%
def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        # signal 0 checks existence without killing
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # process exists but not ours
        return True
    else:
        return True

def get_running_jobs(jobs: Iterable[dict] | None = None) -> Set[str]:
    """
    SLURM: returns set of SLURM job IDs (strings).
    Local: if `jobs` is provided, returns set of 'PID:<pid>' for live PIDs found in those jobs.
           If `jobs` is None, returns empty set (no global registry).
    """
    if SLURM_AVAILABLE:
        res = subprocess.run(
            ["squeue", "-u", _user(), "-o", "%.18i"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode != 0:
            return set()
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if lines and lines[0].upper().startswith("JOBID"):
            lines = lines[1:]
        return set(lines)
    # Local mode
    running: Set[str] = set()
    if not jobs:
        return running
    for j in jobs:
        pid = j.get("pid")
        if isinstance(pid, int) and _pid_alive(pid):
            running.add(f"PID:{pid}")
    return running

# %%
def filter_completed(jobs):
    filtered_jobs = []

    running_jobs = get_running_jobs(jobs)
    for job in jobs:

        # If job is running we keep it in list (other function does killing)
        if "job_id" in job:
            if job["job_id"] in running_jobs:
                filtered_jobs.append(job)
                continue

        # Keep failed jobs to resubmit
        result_file = job["result_file"]
        if os.path.exists(result_file):
            try:
                with open(result_file, "r") as f:
                    evaluation_data = ujson.load(f)
            except Exception:
                if job["tries"] > 0:
                    filtered_jobs.append(job)
                    continue

            progress = evaluation_data.get('_checkpoint', {}).get('progress', [])
            need_to_resubmit = False
            if len(progress) < 2 or (len(progress) >= 2 and progress[0] < progress[1]):
                need_to_resubmit = True
            else:
                for record in evaluation_data.get('_checkpoint', {}).get('records', []):
                    if record.get('status') in {
                        "Failed - Agent couldn't be set up",
                        "Failed",
                        "Failed - Simulation crashed",
                        "Failed - Agent crashed",
                    }:
                        need_to_resubmit = True
                        break

            if need_to_resubmit and job["tries"] > 0:
                filtered_jobs.append(job)
        # Results file doesn't exist
        elif job["tries"] > 0:
            filtered_jobs.append(job)
    return filtered_jobs

# %%
def kill_dead_jobs(jobs):
    # If SLURM is available, keep your original behaviour (with safer calls)
    if SLURM_AVAILABLE:
        running_jobs = get_running_jobs()
        for job in jobs:
            if "job_id" in job:
                job_id = job["job_id"]
            elif os.path.exists(job["log_file"]):
                with open(job["log_file"], "r") as f:
                    job_id = f.readline().strip().replace("JOB ID ", "")
            else:
                continue

            if job_id not in running_jobs:
                continue

            log = job["log_file"]
            if not os.path.exists(log):
                continue

            with open(log) as f:
                lines = f.readlines()
            if len(lines) == 0:
                continue

            # TODO: improve, maybe also consider the err file?
            if any(("Watchdog exception" in line) for line in lines) or \
               "Engine crash handling finished; re-raising signal 11 for the default handler. Good bye.\n" in lines or \
               "[91mStopping the route, the agent has crashed:\n" in lines:
                subprocess.run(["scancel", str(job_id)], check=False)
        return

    # Local mode: kill local processes if logs indicate crash
    for job in jobs:
        pid = job.get("pid")
        if not isinstance(pid, int) or not _pid_alive(pid):
            continue

        log = job["log_file"]
        if not os.path.exists(log):
            continue

        with open(log) as f:
            lines = f.readlines()
        if len(lines) == 0:
            continue

        if any(("Watchdog exception" in line) for line in lines) or \
           "Engine crash handling finished; re-raising signal 11 for the default handler. Good bye.\n" in lines or \
           "[91mStopping the route, the agent has crashed:\n" in lines:
            try:
                os.kill(pid, 9)
            except Exception:
                pass

# --- your configs unchanged ---
configs = [
    {
    "agent": "simlingo",
    "checkpoint": "/home/ste/Documents/simlingo/outputs/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt",
    "benchmark": "bench2drive",
    "route_path": "/home/ste/Documents/simlingo/leaderboard/data/bench2drive_split",
    "seeds": [1,2,3], # TODO: change depending on how many eval seeds you wanna run (paper uses one eval seed on three train seeds)
    "tries": 2,
    "out_root": "/home/ste/Documents/simlingo/eval_results/Bench2Drive",
    "carla_root": "/home/ste/Documents/carla",
    "repo_root": "/home/ste/Documents/simlingo",
    "agent_file": "/home/ste/Documents/simlingo/team_code/agent_simlingo.py",
    "team_code": "team_code",
    "agent_config": "not_used",
    "username": "YOUR_USERNAME"
    }
    ] # TODO: change to your paths and model, you can add multiple configs here, whch get evaluated after each other

# %%
job_queue = []
for cfg_idx, cfg in enumerate(configs):
    route_path = cfg["route_path"]
    routes = [x for x in os.listdir(route_path) if x[-4:]==".xml"]

    if cfg["benchmark"] == "bench2drive":
        fill_zeros = 3
    else:
        fill_zeros = 2

    for seed in cfg["seeds"]:
        seed = str(seed)

        base_dir = os.path.join(cfg["out_root"], cfg["agent"], cfg["benchmark"], seed)
        os.makedirs(os.path.join(base_dir, "run"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "res"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "out"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "err"), exist_ok=True)

        for route in routes:
            route_id = route.split("_")[-1][:-4].zfill(fill_zeros)
            route = os.path.join(route_path, route)

            viz_path = os.path.join(base_dir, "viz", route_id)
            os.makedirs(viz_path, exist_ok=True)

            result_file = os.path.join(base_dir, "res", f"{route_id}_res.json")
            log_file = os.path.join(base_dir, "out", f"{route_id}_out.log")
            err_file = os.path.join(base_dir, "err", f"{route_id}_err.log")

            job_file = os.path.join(base_dir, "run", f'eval_{route_id}.sh')

            job = {
                "cfg": cfg,
                "route": route,
                "route_id": route_id,
                "seed": seed,
                "viz_path": viz_path,
                "result_file": result_file,
                "log_file": log_file,
                "err_file": err_file,
                "job_file": job_file,
                "tries": cfg["tries"]
            }

            job_queue.append(job)

# %%
carla_world_ports = set(range(10000, 20000, 50))
carla_streaming_ports = set(range(20000, 30000, 50))
carla_tm_ports = set(range(30000, 40000, 50))

# %%
jobs = len(job_queue)
progress = tqdm(total = jobs)
partition_name = "2080-galvani"

while job_queue:
    kill_dead_jobs(job_queue)
    job_queue = filter_completed(job_queue)

    progress.update(jobs - len(job_queue) - progress.n)

    running_jobs = get_running_jobs(job_queue if not SLURM_AVAILABLE else None)

    used_ports = set()
    for job in job_queue:
        if "job_id" in job and job["job_id"] in running_jobs:
            used_ports.update(job.get("ports", set()))

    try:
        with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
            max_num_parallel_jobs = int(f.read())
    except Exception:
        max_num_parallel_jobs = 1

    if len(running_jobs) >= max_num_parallel_jobs:
        time.sleep(5)
        continue

    for job in job_queue:
        if job["tries"] <= 0:
            continue

        # Already running?
        if "job_id" in job and job["job_id"] in running_jobs:
            continue

        # If we restarted the launcher: try to detect SLURM job from log file (SLURM only)
        if SLURM_AVAILABLE and os.path.exists(job["log_file"]):
            try:
                with open(job["log_file"], "r") as f:
                    log_first = f.readline().strip().replace("JOB ID ", "")
                if log_first and log_first in running_jobs:
                    print(f"{job['log_file']} already started.")
                    # Reattach ID
                    job["job_id"] = log_first
                    continue
            except Exception:
                pass

        # Need to submit this job
        # Make bash file:
        carla_world_port_start = next(iter(carla_world_ports.difference(used_ports)))
        carla_streaming_port_start = next(iter(carla_streaming_ports.difference(used_ports)))
        carla_tm_port_start = next(iter(carla_tm_ports.difference(used_ports)))

        if job["cfg"]["benchmark"].lower() == "bench2drive":
            bash_file_bench2drive(job, carla_tm_port_start, carla_world_port_start, partition_name)
            job["ports"] = {carla_world_port_start, carla_tm_port_start}
        else:
            raise NotImplementedError(f"Benchmark {job['cfg']['benchmark']} not implemented.")

        # submit
        # Reset viz folder
        if os.path.isdir(job["viz_path"]):
            shutil.rmtree(job["viz_path"])
        os.mkdir(job["viz_path"])

        if SLURM_AVAILABLE:
            # safer without shell=True
            res = subprocess.run(["sbatch", job["job_file"]],
                                 check=True,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE,
                                 text=True)
            # sbatch typically prints: "Submitted batch job <id>"
            out = res.stdout.strip()
            job_id = out.split()[-1]
            job["job_id"] = job_id
        else:
            # Local execution via bash. #SBATCH lines are comments to bash.
            # We capture stdout/stderr into the intended files.
            # Start process, then record a synthetic job_id and write it at the top of the log.
            # Use append so the script can keep writing.
            log_fh = open(job["log_file"], "a", buffering=1)
            err_fh = open(job["err_file"], "a", buffering=1)
            proc = subprocess.Popen(["bash", job["job_file"]],
                                    stdout=log_fh,
                                    stderr=err_fh,
                                    env={**os.environ, "SLURM_JOB_ID": ""})
            pid = proc.pid
            job_id = f"PID:{pid}"
            job["pid"] = pid
            job["job_id"] = job_id
            # Put the header line the rest of the code expects
            try:
                with open(job["log_file"], "r", encoding="utf-8") as rf:
                    existing = rf.read()
                with open(job["log_file"], "w", encoding="utf-8") as wf:
                    wf.write(f"JOB ID {job_id}\n")
                    wf.write(existing)
            except Exception:
                # Best effort; if this fails the rest still tracks via job dict.
                pass

        job["tries"] -= 1

        print(f'submit {job["job_file"]}')
        print(len(job_queue))
        break

    time.sleep(10)
