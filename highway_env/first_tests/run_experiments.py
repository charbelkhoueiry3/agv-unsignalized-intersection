"""
run_experiments.py - parallel DQN reward-shaping experiments (highway-env intersection-v2)

Each (config, seed) pair is ONE independent single-threaded training run, and many runs
execute at the same time, one per CPU core. Every run is evaluated on the same 100 fixed,
held-out traffic seeds with a greedy policy.

Usage (run from the folder containing this file):
  1) Smoke test (about 1-2 min):
       python run_experiments.py --steps 1000 --workers 1 --seeds 0 --configs baseline
  2) Full wave:
       python run_experiments.py --steps 30000 --workers 12 --seeds 0 1 2
  3) Results table (works while runs are still finishing):
       python run_experiments.py --summary
"""
import os

# One thread per process, otherwise 12 processes x many torch threads fight each other.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import glob
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

OUT = Path("results")
ENV_ID = "intersection-v2"
EVAL_SEEDS = list(range(1000, 1100))  # 100 fixed traffic seeds, never used for training

# ---------------------------------------------------------------------------
# DQN settings: copied from sim2.py so the baseline here matches your earlier baseline.
# ---------------------------------------------------------------------------
DQN_KW = dict(
    learning_rate=5e-4,
    gamma=0.95,
    batch_size=64,
    buffer_size=100_000,
    target_update_interval=250,
    learning_starts=1000,
    train_freq=1,
    gradient_steps=1,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
)
NET_ARCH = [256, 256]

# ---------------------------------------------------------------------------
# Reward experiments: ONLY these env-config entries are overridden.
# ---------------------------------------------------------------------------
CONFIGS = {
    "baseline": {},
    "A_arrive5": {"arrived_reward": 5},
    "B_speed0.3": {"high_speed_reward": 0.3},
    "C_both": {"arrived_reward": 5, "high_speed_reward": 0.3},
}


def run_job(name, seed, steps):
    """Train one run, evaluate it, save a JSON result. Runs inside a worker process."""
    import torch

    torch.set_num_threads(1)
    import gymnasium as gym
    import highway_env  # noqa: F401  (registers the environments)
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback

    OUT.mkdir(exist_ok=True)
    tag = f"{name}_{steps // 1000}k_s{seed}"
    cfg = CONFIGS[name]
    log = open(OUT / f"{tag}.log", "w")

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0 = time.time()

        def _on_step(self):
            if self.num_timesteps % 2000 == 0:
                el = time.time() - self.t0
                log.write(
                    f"{self.num_timesteps} steps | {self.num_timesteps / el:.1f} fps | {el / 60:.1f} min\n"
                )
                log.flush()
            return True

    env = gym.make(ENV_ID, config=cfg)
    model = DQN(
        "MlpPolicy",
        env,
        policy_kwargs=dict(net_arch=NET_ARCH),
        seed=seed,
        device="cpu",
        verbose=0,
        **DQN_KW,
    )
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=Progress())
    train_min = (time.time() - t0) / 60
    model.save(str(OUT / f"{tag}_model"))

    # ---- evaluation: fixed episodes, greedy policy ----
    ev = gym.make(ENV_ID, config=cfg)
    crash = arrived = timeout = 0
    ep_rewards = []
    for s in EVAL_SEEDS:
        obs, _ = ev.reset(seed=s)
        done, ep_r = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _info = ev.step(int(action))
            ep_r += r
            done = term or trunc
        u = ev.unwrapped
        if u.vehicle.crashed:
            crash += 1
        elif u.has_arrived(u.vehicle):
            arrived += 1
        else:
            timeout += 1
        ep_rewards.append(ep_r)

    n = len(EVAL_SEEDS)
    result = dict(
        name=name,
        seed=seed,
        steps=steps,
        crash=100 * crash / n,
        arrived=100 * arrived / n,
        timeout=100 * timeout / n,
        mean_reward=sum(ep_rewards) / n,  # NOT comparable across different reward configs
        train_minutes=train_min,
    )
    with open(OUT / f"{tag}.json", "w") as f:
        json.dump(result, f)
    log.write(f"DONE {result}\n")
    log.close()
    return tag, result


def summarize():
    import numpy as np

    groups = {}
    for fpath in glob.glob(str(OUT / "*.json")):
        d = json.load(open(fpath))
        groups.setdefault((d["name"], d["steps"]), []).append(d)
    if not groups:
        print("No results yet.")
        return
    print(f"{'config':<12}{'steps':>7}{'n':>3}{'crash %':>16}{'arrived %':>16}{'timeout %':>16}")
    for (name, steps), ds in sorted(groups.items()):

        def ms(key):
            v = np.array([d[key] for d in ds])
            return f"{v.mean():6.1f} +- {v.std():4.1f}"

        print(f"{name:<12}{steps:>7}{len(ds):>3}{ms('crash'):>16}{ms('arrived'):>16}{ms('timeout'):>16}")
    print("\n(+- is the std across seeds. Compare crash/arrived/timeout, NOT mean reward.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.summary:
        summarize()
        return

    # seed-major order: if time runs out, every config still has its early seeds
    jobs = [(c, s) for s in args.seeds for c in args.configs]
    jobs = [
        (c, s)
        for c, s in jobs
        if not (OUT / f"{c}_{args.steps // 1000}k_s{s}.json").exists()  # resumable
    ]
    print(f"{len(jobs)} jobs, {args.workers} workers, {args.steps} steps each")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, c, s, args.steps): (c, s) for c, s in jobs}
        for fut in as_completed(futs):
            c, s = futs[fut]
            try:
                tag, r = fut.result()
                print(
                    f"[{(time.time() - t0) / 60:5.1f} min] {tag}: crash {r['crash']:.0f}% "
                    f"arrived {r['arrived']:.0f}% timeout {r['timeout']:.0f}%"
                )
            except Exception as e:  # keep the other runs going
                print(f"FAILED {c} seed {s}: {e!r}")
    print("All done. Run:  python run_experiments.py --summary")


if __name__ == "__main__":
    main()