"""
long_run.py - long vectorized DQN run on highway-env intersection-v2 (5 Hz, 4 reward variants, 1 seed).

Variants (one agent each): none (default reward) | ttc | prog | both

Commands (run from the project folder, venv active):
  python long_run.py selftest                       # ~5-8 min: reward unit tests, env check, vec-env + GPU smoke test, checkpoint + log tests
  python long_run.py bench                          # ~7 min: total steps/s for n_envs 8/12, background reset off/on, all 4 agents running
  python long_run.py run --until "2026-11-16 08:00" --n-envs 6 --device cpu      # the real run (device/n-envs from bench)
  python long_run.py status                         # latest results table (safe while running)
  python long_run.py plot                           # learning curves -> runs_long/curves.png (needs matplotlib)

Re-running `run` resumes from the last checkpoint (finished agents are skipped).
Every agent writes: runs_long/<name>/{eval.csv, progress.txt, agent.log, ckpt/}
and mirrors eval.csv + progress.txt to the drive folder (default X:\\vip_runs) every minute (a network problem never stops training).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one CPU thread per process: parallel processes, not threads fighting
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, csv, json, math, shutil, subprocess, sys, threading, time
from dataclasses import dataclass
from multiprocessing import freeze_support
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------
ENV_ID = "intersection-v2"
SIM_FREQ = 15                   # simulation ticks per second
FREQ = 5                        # decisions per second (policy frequency)
AGENTS = ["none", "ttc", "prog", "both"]

# Reward terms, all PER SECOND (scaled by dt = 1/FREQ inside the env), except arrival/crash (one-off)
HS_PER_SEC = 1.0                # high-speed bonus: 0 at <=7 m/s, 1 at >=9 m/s (env default range)
ARRIVED = 1.0                   # arrival bonus (the env returns exactly this on the arrival step)
SPAWN_PER_SEC = 0.6             # env default spawn probability per decision at 1 Hz

W_TTC = 4.0                     # TTC penalty per second when TTC -> 0 (equals the speed bonus at TTC = 1.5 s)
T_H = 3.0                       # TTC horizon [s]; no penalty above this
MARGIN = 3.5                    # centre distance [m] counted as a collision (lane centres are 4 m apart)
BEHIND_TOL = 0.0                # TTC looks only at cars in FRONT of the ego (centre ahead of the ego centre); cars beside/behind are ignored
KAPPA = 5.0                     # progress potential scale: Phi = KAPPA * completion (0..1)
ARRIVE_DIST = 25.0              # env declares arrival 25 m into the exit lane; the progress goal is that point

GAMMA_1HZ = 0.9                 # discount per decision at 1 Hz (same as the previous runs); per decision at 5 Hz = 0.9 ** (1/5)
HP = dict(learning_rate=5e-4, batch_size=32, buffer_size=1_000_000, learning_starts=1000,
          target_update_interval=250, exploration_final_eps=0.05, policy_kwargs=dict(net_arch=[256, 256]))
EXPLORE_STEPS = 150_000         # epsilon decays 1 -> 0.05 over this many decisions (30,000 simulated seconds, as before)
TOTAL_PLANNED = 1_000_000_000   # nominal length; the run really stops at --until
DEFAULT_RUNS = "runs_long"
DEFAULT_DRIVE = r"X:\vip_runs"


@dataclass(frozen=True)
class Cfg:
    shaping: str                # none | ttc | prog | both
    crash: float = 15.0         # collision penalty magnitude (about 1.5x the value of one completed trip)
    seed: int = 0

    @property
    def name(self):
        return f"{self.shaping}_f{FREQ}_C{self.crash:g}_s{self.seed}"


# ----------------------------------------------------------------------------------------------
# Pure helpers (no heavy imports, unit-tested in `selftest`)
# ----------------------------------------------------------------------------------------------
def gamma_step(gamma_1hz=GAMMA_1HZ, freq=FREQ):
    """Discount per decision such that the discount per SECOND is the same at every frequency."""
    return gamma_1hz ** (1.0 / freq)


def min_ttc(p_e, v_e, P, V, margin=MARGIN, heading=None):
    """Constant-velocity time-to-collision against the other vehicles (each treated as a disc of radius `margin`).
    p_e, v_e: ego position/velocity (2,). P, V: others' positions/velocities (n,2).
    heading: ego unit direction (2,). If given, only vehicles in FRONT of the ego (BEHIND_TOL = 0) are considered.
    Returns seconds until the centre distance first drops to `margin`, or inf if on no collision course."""
    P = np.asarray(P, dtype=float).reshape(-1, 2)
    V = np.asarray(V, dtype=float).reshape(-1, 2)
    if len(P) == 0:
        return np.inf
    r = P - np.asarray(p_e, dtype=float)
    if heading is not None:
        keep = (r @ np.asarray(heading, dtype=float)) > -BEHIND_TOL
        if not keep.any():
            return np.inf
        r, V = r[keep], V[keep]
    v = V - np.asarray(v_e, dtype=float)
    a = (v * v).sum(1)
    b = (r * v).sum(1)                # b < 0  <=>  getting closer
    c = (r * r).sum(1) - margin ** 2  # c <= 0 <=>  already within margin
    inside = c <= 0
    if np.any(inside & (b < 0)):
        return 0.0
    disc = b * b - a * c
    ok = (~inside) & (a > 1e-9) & (b < 0) & (disc >= 0)
    if not ok.any():
        return np.inf
    t = (-b[ok] - np.sqrt(disc[ok])) / a[ok]
    return float(t.min())


def ttc_penalty(ttc):
    """0 when ttc >= T_H, rising quadratically to 1 at ttc = 0."""
    if ttc >= T_H:
        return 0.0
    return ((T_H - ttc) / T_H) ** 2


def next_eval_after(n, every, early=(100_000, 250_000, 500_000)):
    """Next evaluation step: a few early points, then every `every` steps."""
    for t in early:
        if n < t < every:
            return t
    return (n // every + 1) * every


def parse_until(s):
    return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M")) if s else float("inf")


def apply_noreverse_fix():
    """Other cars must not drive backwards (same approximation of noreverse.py as in the previous runs)."""
    from highway_env.vehicle.kinematics import Vehicle
    Vehicle.MIN_SPEED = 0.0
    if getattr(Vehicle, "_noreverse_patched", False):
        return
    original_step = Vehicle.step

    def step(self, dt):                 # after every vehicle update, a negative speed is set back to 0
        original_step(self, dt)
        if self.speed < 0:
            self.speed = 0.0

    Vehicle.step = step
    Vehicle._noreverse_patched = True


# ----------------------------------------------------------------------------------------------
# Logging (local file + background mirror to the network drive) and atomic saving
# ----------------------------------------------------------------------------------------------
class RunLog:
    """Prints and appends to progress.txt (local, instant). A daemon thread mirrors progress.txt and eval.csv
    to the drive folder every minute; if the drive is slow or down, only that thread waits: training never does."""

    def __init__(self, out_dir, name, drive_dir=None):
        self.out, self.name = Path(out_dir), name
        self.drive = Path(drive_dir) if drive_dir else None
        self.last_error = ""
        self._seen = {}
        self._stop = threading.Event()
        if self.drive:
            threading.Thread(target=self._loop, daemon=True).start()

    def log(self, msg):
        line = f"[{time.strftime('%a %d %b %H:%M')}] {self.name}: {msg}"
        print(line, flush=True)
        with open(self.out / "progress.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def sync_once(self):
        if not self.drive:
            return True
        try:
            self.drive.mkdir(parents=True, exist_ok=True)
            for fn in ("progress.txt", "eval.csv"):
                src = self.out / fn
                if not src.exists():
                    continue
                m = (src.stat().st_mtime, src.stat().st_size)
                if self._seen.get(fn) == m:
                    continue
                stem, ext = fn.split(".")
                shutil.copyfile(src, self.drive / f"{stem}_{self.name}.{ext}")
                self._seen[fn] = m
            self.last_error = ""
            return True
        except Exception as e:                    # never let a drive problem touch training
            self.last_error = f"{type(e).__name__}: {e}"
            return False

    def drive_status(self):
        if not self.drive:
            return "drive sync off"
        return "drive ok" if not self.last_error else f"DRIVE ERROR ({self.last_error})"

    def _loop(self):
        while not self._stop.wait(60):
            self.sync_once()

    def close(self):
        self._stop.set()
        self.sync_once()


def save_model(model, path, rotate=False):
    """Write to a temp file, then rename: a kill or power cut mid-write can never corrupt the checkpoint."""
    path = Path(path)
    tmp = path.with_name(path.stem + "_tmp.zip")
    model.save(str(tmp))
    if rotate and path.exists():
        os.replace(path, path.with_name(path.stem + "_prev.zip"))
    os.replace(tmp, path)


def save_buffer(model, path):
    path = Path(path)
    tmp = path.with_name(path.stem + "_tmp.pkl")
    model.save_replay_buffer(str(tmp))
    os.replace(tmp, path)


def buf_samples(model):
    """Number of transitions in the replay buffer (SB3's size() counts rows, each row holds n_envs transitions)."""
    rb = getattr(model, "replay_buffer", None)
    return int(rb.size() * rb.n_envs) if rb is not None else 0


def append_csv(path, row):
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


# ----------------------------------------------------------------------------------------------
# Environment + reward shaping
# ----------------------------------------------------------------------------------------------
def make_env(cfg, shaped=True, gamma=None, render_mode=None):
    import gymnasium as gym
    import highway_env
    try:                                   # newer highway-env/gymnasium need explicit registration
        gym.register_envs(highway_env)
    except Exception:
        pass
    dt = 1.0 / FREQ
    conf = {
        "policy_frequency": FREQ,
        "simulation_frequency": SIM_FREQ,
        "collision_reward": -float(cfg.crash),
        "arrived_reward": ARRIVED,
        "high_speed_reward": HS_PER_SEC * dt,        # per-step weight = per-second weight * dt
        "spawn_probability": SPAWN_PER_SEC * dt,     # spawn attempts happen once per decision: keep traffic density equal across Hz
    }
    try:
        env = gym.make(ENV_ID, config=conf, render_mode=render_mode)
    except TypeError:
        env = gym.make(ENV_ID, render_mode=render_mode)
        env.unwrapped.configure(conf)
    if shaped and cfg.shaping != "none":
        env = make_wrapper(gym)(env, cfg, gamma if gamma is not None else gamma_step())
    return env


def make_wrapper(gym):
    class Shaped(gym.Wrapper):
        """Adds (a) a TTC penalty (safety becomes part of the objective) and/or
        (b) a potential-based progress reward F = gamma*Phi(s') - Phi(s) (does NOT change the optimal policy)."""

        def __init__(self, env, cfg, gamma):
            super().__init__(env)
            self.cfg, self.gamma, self.dt = cfg, gamma, 1.0 / FREQ
            self.use_ttc = cfg.shaping in ("ttc", "both")
            self.use_prog = cfg.shaping in ("prog", "both")

        def _ego(self):
            return self.env.unwrapped.controlled_vehicles[0]

        def _ttc(self):
            u = self.env.unwrapped
            ego = self._ego()
            others = [v for v in u.road.vehicles if v is not ego]
            if not others:
                return np.inf
            P = np.array([v.position for v in others])
            V = np.array([v.velocity for v in others])
            h = np.array([math.cos(ego.heading), math.sin(ego.heading)])
            return min_ttc(np.asarray(ego.position), np.asarray(ego.velocity), P, V, heading=h)

        def _potential(self):
            d = float(np.linalg.norm(np.asarray(self._ego().position) - self._goal))
            return KAPPA * min(max(1.0 - d / self._d0, 0.0), 1.0)

        def reset(self, **kw):
            obs, info = self.env.reset(**kw)
            if self.use_prog:
                u = self.env.unwrapped
                ego = self._ego()
                a, b, i = ego.route[-1]
                lane = u.road.network.get_lane((a, b, 0 if i is None else i))
                self._goal = np.asarray(lane.position(ARRIVE_DIST, 0))   # the point where the env declares arrival
                self._d0 = float(np.linalg.norm(np.asarray(ego.position) - self._goal))
                if self._d0 < 1.0:
                    raise RuntimeError("progress potential: goal too close to start; check route/goal logic")
                self._phi = self._potential()
            return obs, info

        def step(self, action):
            obs, r, term, trunc, info = self.env.step(action)
            comp = {"ttc": None, "ttc_pen": 0.0, "phi": None, "F": 0.0}
            if self.use_ttc and not term:
                t = self._ttc()
                comp["ttc"], comp["ttc_pen"] = float(t), W_TTC * self.dt * ttc_penalty(t)
                r -= comp["ttc_pen"]
            if self.use_prog:
                phi_new = 0.0 if term else self._potential()   # Phi(terminal state) = 0
                comp["phi"], comp["F"] = phi_new, self.gamma * phi_new - self._phi
                r += comp["F"]
                self._phi = phi_new
            info["shaping"] = comp
            return obs, r, term, trunc, info

    return Shaped


def make_prefetch(gym):
    import threading

    class Prefetch(gym.Wrapper):
        """Why this exists: the envs of one agent move in lock-step (every env must finish a step before the next one
        starts). Starting a new episode (highway-env reset) takes ~10x longer than a normal step, so while ONE env resets,
        all the others (and the CPU) wait. Here every worker builds its NEXT episode in a background thread while it
        waits for the next action, so the reset at the end of an episode costs almost nothing."""

        def __init__(self, build):
            self._build = build
            super().__init__(build())
            self._first, self._next, self._thread = True, None, None

        def _prepare(self):
            def work():
                try:
                    e = self._build()
                    self._next = (e, e.reset())
                except Exception as ex:                      # fall back to a normal reset if anything goes wrong
                    self._next = ex
            self._next = None
            self._thread = threading.Thread(target=work, daemon=True)
            self._thread.start()

        def reset(self, *, seed=None, options=None, **kw):
            if seed is not None or self._first:              # first / explicitly seeded reset: do it directly
                self._first = False
                out = self.env.reset(seed=seed, options=options)
                self._prepare()
                return out
            if self._thread is not None:
                self._thread.join()
            nxt = self._next
            if isinstance(nxt, tuple):
                old, self.env = self.env, nxt[0]
                out = nxt[1]
                try:
                    old.close()
                except Exception:
                    pass
            else:
                out = self.env.reset()
            self._prepare()
            return out

        def close(self):
            try:
                if self._thread is not None:
                    self._thread.join(timeout=5)
            except Exception:
                pass
            return super().close()

    return Prefetch


class EnvFactory:
    """Picklable env constructor for SubprocVecEnv workers (Windows spawns fresh processes, so the
    no-reverse patch must be applied inside each worker)."""

    def __init__(self, cfg, gamma, prefetch=True):
        self.cfg, self.gamma, self.prefetch = cfg, gamma, prefetch

    def __call__(self):
        apply_noreverse_fix()
        cfg, gamma = self.cfg, self.gamma

        def build():
            return make_env(cfg, shaped=True, gamma=gamma)

        if not self.prefetch:
            return build()
        import gymnasium as gym
        return make_prefetch(gym)(build)


def make_vec(cfg, n_envs, subproc=True, prefetch=True):
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    fns = [EnvFactory(cfg, gamma_step(), prefetch) for _ in range(n_envs)]
    return SubprocVecEnv(fns) if subproc else DummyVecEnv(fns)


def grad_steps(n_envs, utd):
    """Gradient updates per vec step (= per n_envs collected samples).
    utd = updates per collected sample: 1.0 = one per sample (earlier runs), 0.25 = classic DQN (one per 4 samples)."""
    return max(1, int(round(n_envs * utd)))


def new_model(cfg, venv, n_envs, device, buffer_size=None, utd=1.0):
    from stable_baselines3 import DQN
    hp = dict(HP)
    if buffer_size:
        hp["buffer_size"] = buffer_size
    hp["exploration_fraction"] = EXPLORE_STEPS / TOTAL_PLANNED
    return DQN("MlpPolicy", venv, gamma=gamma_step(), seed=cfg.seed, device=device, verbose=0,
               train_freq=1, gradient_steps=grad_steps(n_envs, utd), **hp)


# ----------------------------------------------------------------------------------------------
# Evaluation (greedy policy on the UNSHAPED env, same episode seeds every time)
# ----------------------------------------------------------------------------------------------
def outcome(env, terminated):
    if env.unwrapped.controlled_vehicles[0].crashed:
        return "crash"
    return "arrived" if terminated else "timeout"


def evaluate(model, cfg, episodes, seed0=10_000):
    env = make_env(cfg, shaped=False)
    counts = {"crash": 0, "arrived": 0, "timeout": 0}
    t_arr, errors = [], 0
    for i in range(episodes):
        try:
            obs, _ = env.reset(seed=seed0 + i)
            done, term, steps = False, False, 0
            cap = int(env.unwrapped.config["duration"] * FREQ) + 10
            while not done and steps < cap:
                a, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, _ = env.step(int(a))
                done = term or trunc
                steps += 1
            o = outcome(env, term) if done else "timeout"
            t_end = env.unwrapped.time
        except Exception as e:                       # rare simulator bug: skip this episode
            errors += 1
            print(f"  evaluate: episode seed {seed0 + i} skipped ({type(e).__name__}: {e})", flush=True)
            continue
        counts[o] += 1
        if o == "arrived":
            t_arr.append(t_end)
    env.close()
    n = float(max(episodes - errors, 1))
    return {"crash_pct": round(100 * counts["crash"] / n, 1), "arrived_pct": round(100 * counts["arrived"] / n, 1),
            "timeout_pct": round(100 * counts["timeout"] / n, 1),
            "t_arrive": round(float(np.mean(t_arr)), 2) if t_arr else float("nan"),
            "n": episodes - errors, "errors": errors}


# ----------------------------------------------------------------------------------------------
# One agent (runs in its own process; its envs run in worker processes)
# ----------------------------------------------------------------------------------------------
def make_callback(model, cfg, args, log, ckpt, out, deadline):
    from stable_baselines3.common.callbacks import BaseCallback

    class LongCB(BaseCallback):
        def __init__(self):
            super().__init__()
            n0 = model.num_timesteps
            now = time.time()
            self.t_ckpt = self.t_beat = self.t_buf = self.t_eval = now
            self.n_beat = self.n_eval = n0
            self.next_eval = next_eval_after(n0, args.eval_every)

        def _save_latest(self):
            save_model(self.model, ckpt / "latest.zip", rotate=True)
            (ckpt / "meta.json").write_text(json.dumps({"n_envs": args.n_envs, "utd": args.utd, "device": args.device,
                                                       "steps": int(self.model.num_timesteps)}))

        def _on_step(self):
            now = time.time()
            if now >= deadline:
                return False
            n = self.num_timesteps
            if n >= self.next_eval:
                t0 = time.time()
                res = evaluate(self.model, cfg, args.eval_episodes)
                fps = (n - self.n_eval) / max(t0 - self.t_eval, 1e-9)
                row = {"clock": time.strftime("%Y-%m-%d %H:%M"), "step": n, "sim_h": round(n / FREQ / 3600, 2),
                       "fps": round(fps), **res}
                append_csv(out / "eval.csv", row)
                save_model(self.model, ckpt / f"model_{n:011d}.zip")
                log.log(f"EVAL {n / 1e6:.2f}M steps ({row['sim_h']} sim-h): crash {res['crash_pct']:.0f}% "
                        f"arrived {res['arrived_pct']:.0f}% timeout {res['timeout_pct']:.0f}% | {fps:.0f} steps/s")
                self.next_eval = next_eval_after(n, args.eval_every)
                self.t_eval, self.n_eval = time.time(), n          # evaluation time is not counted in steps/s
            if now - self.t_ckpt >= args.ckpt_min * 60:
                self._save_latest()
                self.t_ckpt = time.time()
            if now - self.t_beat >= 1800:
                fps = (n - self.n_beat) / max(now - self.t_beat, 1e-9)
                buf = buf_samples(self.model)
                eps = getattr(self.model, "exploration_rate", float("nan"))
                epb = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
                epr = float(np.mean([e["r"] for e in epb])) if epb else float("nan")
                left = (deadline - now) / 3600 if deadline != float("inf") else float("nan")
                log.log(f"alive: {n / 1e6:.2f}M steps, {fps:.0f} steps/s, eps {eps:.2f}, buffer {buf / 1e6:.2f}M, "
                        f"train reward {epr:.2f}, {left:.1f} h left, {log.drive_status()}")
                self.t_beat, self.n_beat = now, n
            if now - self.t_buf >= args.buffer_h * 3600:
                t0 = time.time()
                try:
                    save_buffer(self.model, ckpt / "buffer.pkl")
                    log.log(f"replay buffer saved ({time.time() - t0:.0f} s)")
                except Exception as e:
                    log.log(f"replay buffer save failed: {type(e).__name__}: {e}")
                self.t_buf = time.time()
            return True

    return LongCB()


def agent_main(args):
    cfg = Cfg(args.shaping, args.crash, args.seed)
    out = Path(args.runs) / cfg.name
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    if (out / "final.json").exists():
        print(f"{cfg.name}: already finished")
        return 0
    log = RunLog(out, cfg.name, None if args.no_drive else args.drive)
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import DQN
    apply_noreverse_fix()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        log.log("CUDA not available, falling back to cpu")
        device = "cpu"
    args.device = device
    deadline = parse_until(args.until)

    venv = make_vec(cfg, args.n_envs, prefetch=(args.prefetch == "on"))
    try:
        model, resumed = None, False
        for name in ("latest.zip", "latest_prev.zip"):
            p = ckpt / name
            if p.exists():
                try:
                    model = DQN.load(str(p), env=venv, device=device)
                    model.gradient_steps = grad_steps(args.n_envs, args.utd)
                    resumed = True
                    log.log(f"RESUMED from {name} at {model.num_timesteps / 1e6:.2f}M steps")
                    break
                except Exception as e:
                    log.log(f"could not load {name}: {type(e).__name__}: {e}")
        if model is None:
            model = new_model(cfg, venv, args.n_envs, device, utd=args.utd)
            log.log(f"STARTED new run: {cfg.name}, {args.n_envs} envs (prefetch {args.prefetch}), {grad_steps(args.n_envs, args.utd)} updates per "
                    f"{args.n_envs} samples (utd {grad_steps(args.n_envs, args.utd) / args.n_envs:g}), device {device}, until {args.until or 'never'}")
        else:
            bp, meta = ckpt / "buffer.pkl", ckpt / "meta.json"
            same = meta.exists() and json.loads(meta.read_text()).get("n_envs") == args.n_envs
            if bp.exists() and same:
                try:
                    model.load_replay_buffer(str(bp))
                    log.log(f"replay buffer restored ({buf_samples(model) / 1e6:.2f}M samples)")
                except Exception as e:
                    log.log(f"could not restore replay buffer: {type(e).__name__}: {e}")
            if buf_samples(model) == 0:
                model.learning_starts = model.num_timesteps + 20_000    # refill before learning again
                log.log("no replay buffer: refilling 20k samples before learning resumes")

        cb = make_callback(model, cfg, args, log, ckpt, out, deadline)
        try:
            remaining = max(TOTAL_PLANNED - model.num_timesteps, 1)
            model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=False)
        except KeyboardInterrupt:
            save_model(model, ckpt / "latest.zip", rotate=True)
            log.log("interrupted by user: checkpoint saved")
            log.close()
            return 130

        save_model(model, ckpt / "latest.zip", rotate=True)
        try:
            save_buffer(model, ckpt / "buffer.pkl")
        except Exception as e:
            log.log(f"final buffer save failed: {type(e).__name__}: {e}")
        res = evaluate(model, cfg, args.final_episodes)
        res.update({"name": cfg.name, "step": int(model.num_timesteps), "sim_h": round(model.num_timesteps / FREQ / 3600, 2)})
        (out / "final.json").write_text(json.dumps(res))
        log.log(f"FINISHED {model.num_timesteps / 1e6:.2f}M steps: crash {res['crash_pct']:.0f}% "
                f"arrived {res['arrived_pct']:.0f}% timeout {res['timeout_pct']:.0f}% ({res['n']} episodes)")
        log.close()
        return 0
    finally:
        venv.close()


def agent_bench(args):
    """Throughput test: train for a short time, report steps/s after warm-up."""
    cfg = Cfg(args.shaping, args.crash, args.seed)
    import torch
    torch.set_num_threads(1)
    from stable_baselines3.common.callbacks import BaseCallback
    apply_noreverse_fix()
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    venv = make_vec(cfg, args.n_envs, prefetch=(args.prefetch == "on"))
    try:
        model = new_model(cfg, venv, args.n_envs, device, buffer_size=100_000, utd=args.utd)
        warm = max(20.0, 0.25 * args.bench_seconds)
        state = {}

        class BenchCB(BaseCallback):
            def _on_step(self):
                t = time.time() - state.setdefault("t0", time.time())
                if "w" not in state and t >= warm:
                    state["w"] = (time.time(), self.num_timesteps)
                return t < args.bench_seconds

        model.learn(total_timesteps=TOTAL_PLANNED, callback=BenchCB())
        t1, n1 = time.time(), model.num_timesteps
        t0, n0 = state.get("w", (state["t0"], 0))
        Path(args.bench_out).write_text(json.dumps({"fps": (n1 - n0) / max(t1 - t0, 1e-9), "device": device}))
    finally:
        venv.close()
    return 0


# ----------------------------------------------------------------------------------------------
# Master: launches the 4 agents, restarts crashed ones from their last checkpoint
# ----------------------------------------------------------------------------------------------
def agent_cmd(args, shaping, extra=()):
    cmd = [sys.executable, os.path.abspath(__file__), "agent", "--shaping", shaping, "--crash", str(args.crash),
           "--seed", str(args.seed), "--n-envs", str(args.n_envs), "--utd", str(args.utd), "--prefetch", args.prefetch,
           "--device", args.device, "--runs", args.runs,
           "--drive", args.drive, "--until", args.until, "--eval-every", str(args.eval_every),
           "--eval-episodes", str(args.eval_episodes), "--final-episodes", str(args.final_episodes),
           "--ckpt-min", str(args.ckpt_min), "--buffer-h", str(args.buffer_h)]
    if args.no_drive:
        cmd.append("--no-drive")
    return cmd + list(extra)


def status_rows(args):
    rows = []
    for s in AGENTS:
        cfg = Cfg(s, args.crash, args.seed)
        d = Path(args.runs) / cfg.name
        row = {"agent": s, "state": "not started", "step_M": "", "sim_h": "", "fps": "", "crash": "", "arrived": "", "timeout": "", "clock": ""}
        if (d / "final.json").exists():
            f = json.loads((d / "final.json").read_text())
            row.update(state="FINISHED", step_M=f"{f['step'] / 1e6:.1f}", sim_h=f["sim_h"], crash=f["crash_pct"],
                       arrived=f["arrived_pct"], timeout=f["timeout_pct"])
        elif (d / "eval.csv").exists():
            last = list(csv.DictReader(open(d / "eval.csv")))[-1]
            row.update(state="running", step_M=f"{float(last['step']) / 1e6:.1f}", sim_h=last["sim_h"], fps=last["fps"],
                       crash=last["crash_pct"], arrived=last["arrived_pct"], timeout=last["timeout_pct"], clock=last["clock"])
        elif d.exists():
            row["state"] = "started (no eval yet)"
        rows.append(row)
    return rows


def print_status(args):
    rows = status_rows(args)
    print(f"{'agent':<6}{'state':<22}{'steps[M]':>9}{'sim-h':>8}{'steps/s':>9}{'crash%':>8}{'arrived%':>10}{'timeout%':>10}  last eval")
    for r in rows:
        print(f"{r['agent']:<6}{r['state']:<22}{r['step_M']:>9}{r['sim_h']:>8}{r['fps']:>9}{r['crash']:>8}{r['arrived']:>10}{r['timeout']:>10}  {r['clock']}")


def run_master(args):
    if not args.until:
        sys.exit('give --until "YYYY-MM-DD HH:MM" (local time of this PC), e.g. --until "2026-11-16 08:00"')
    deadline = parse_until(args.until)
    if deadline <= time.time():
        sys.exit("--until is in the past")
    root = Path(args.runs)
    root.mkdir(parents=True, exist_ok=True)
    print(f"{len(AGENTS)} agents x {args.n_envs} envs (prefetch {args.prefetch}), {grad_steps(args.n_envs, args.utd)} updates per {args.n_envs} samples, device {args.device}, "
          f"collision penalty {args.crash:g}, until {args.until} "
          f"({(deadline - time.time()) / 3600:.1f} h from now). Keep this window open (minimise it; do not sign out).", flush=True)
    procs, restarts, done = {}, {s: 0 for s in AGENTS}, set()

    def start(s):
        d = root / Cfg(s, args.crash, args.seed).name
        d.mkdir(parents=True, exist_ok=True)
        if (d / "final.json").exists():
            return None
        logf = open(d / "agent.log", "a")
        return subprocess.Popen(agent_cmd(args, s), stdout=logf, stderr=subprocess.STDOUT)

    for s in AGENTS:
        p = start(s)
        if p is None:
            done.add(s)
        else:
            procs[s] = p
    last_print = 0.0
    try:
        while len(done) < len(AGENTS):
            time.sleep(20)
            for s in list(procs):
                rc = procs[s].poll()
                if rc is None:
                    continue
                if rc == 0:
                    done.add(s)
                    del procs[s]
                    print(f"[{time.strftime('%a %H:%M')}] agent {s} finished", flush=True)
                elif time.time() < deadline and restarts[s] < 50:
                    restarts[s] += 1
                    print(f"[{time.strftime('%a %H:%M')}] agent {s} exited with code {rc}; restart #{restarts[s]} from its last checkpoint", flush=True)
                    time.sleep(10)
                    newp = start(s)
                    if newp is None:
                        done.add(s)
                        del procs[s]
                    else:
                        procs[s] = newp
                else:
                    done.add(s)
                    del procs[s]
                    print(f"[{time.strftime('%a %H:%M')}] agent {s} stopped (code {rc}); not restarting", flush=True)
            if time.time() - last_print > 600:
                print(f"\n[{time.strftime('%a %d %b %H:%M')}] {(deadline - time.time()) / 3600:.1f} h left", flush=True)
                print_status(args)
                last_print = time.time()
    except KeyboardInterrupt:
        print("Ctrl-C: asking agents to save and stop ...", flush=True)
        time.sleep(30)
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
    print("\nAll done.")
    print_status(args)


# ----------------------------------------------------------------------------------------------
# bench
# ----------------------------------------------------------------------------------------------
def gpu_snapshot():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "n/a"
    except Exception:
        return "nvidia-smi not available"


def run_bench(args):
    devices = [d for d in args.devices.split(",") if d]
    sizes = [int(x) for x in args.n_envs_list.split(",") if x]
    utds = [float(x) for x in args.utd_list.split(",") if x]
    pfs = [x for x in args.prefetch_list.split(",") if x]
    out_dir = Path(args.runs) / "_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    print(f"bench: {len(devices) * len(sizes) * len(utds) * len(pfs)} configs x {args.bench_seconds} s, all {len(AGENTS)} agents running at once.\n"
          f"Light use of the PC is fine; no heavy programs meanwhile.", flush=True)
    for dev in devices:
      for n in sizes:
        for u in utds:
         for pf in pfs:
            a = argparse.Namespace(**vars(args))
            a.device, a.n_envs, a.utd, a.prefetch = dev, n, u, pf
            procs = []
            for s in AGENTS:
                outp = out_dir / f"{dev}_{n}_{u:g}_{pf}_{s}.json"
                if outp.exists():
                    outp.unlink()
                procs.append((s, outp, subprocess.Popen(
                    agent_cmd(a, s, ["--bench-seconds", str(args.bench_seconds), "--bench-out", str(outp)]),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
            time.sleep(25 + 0.6 * args.bench_seconds)
            snap = gpu_snapshot() if dev == "cuda" else ""
            for _, _, p in procs:
                p.wait()
            fps = []
            for s, outp, p in procs:
                fps.append(json.loads(outp.read_text())["fps"] if outp.exists() else float("nan"))
            total = float(np.nansum(fps)) if not all(math.isnan(x) for x in fps) else float("nan")
            results.append((dev, n, u, total, fps, snap, pf))
            print(f"  {dev:<5} n_envs {n} utd {u:g} prefetch {pf:<3}: total {total:7.0f} steps/s   per agent {', '.join(f'{x:.0f}' for x in fps)}"
                  + (f"   GPU (util %, mem) {snap}" if snap else ""), flush=True)
    good = [r for r in results if not math.isnan(r[3])]
    if good:
        best = max(good, key=lambda r: r[3])
        print(f"\nFastest: --device {best[0]} --n-envs {best[1]} --utd {best[2]:g} --prefetch {best[6]}  ({best[3]:.0f} steps/s in total, "
              f"~{best[3] / len(AGENTS):.0f} per agent, ~{best[3] / len(AGENTS) * 3600 * 100 / 1e6:.0f}M steps per agent in 100 h)")
        print("(utd = learning updates per collected sample: lower = more data per hour, less learning per sample)")
    else:
        print("\nNo bench result: run an agent by hand to see the error:  python long_run.py agent --shaping both --n-envs 2 --bench-seconds 20 --bench-out x.json --no-drive")


# ----------------------------------------------------------------------------------------------
# selftest
# ----------------------------------------------------------------------------------------------
def run_episode(env, action_idx, seed, gamma):
    env.reset(seed=seed)
    rewards, F, phis, ttcs, minspd = [], [], [], [], 1e9
    done, term, steps = False, False, 0
    cap = int(env.unwrapped.config["duration"] * FREQ) + 10
    while not done and steps < cap:
        _, r, term, trunc, info = env.step(action_idx)
        rewards.append(r)
        steps += 1
        done = term or trunc
        c = info.get("shaping")
        if c:
            F.append(c["F"])
            if c["phi"] is not None:
                phis.append(c["phi"])
            if c["ttc"] is not None:
                ttcs.append(c["ttc"])
        ego = env.unwrapped.controlled_vehicles[0]
        for v in env.unwrapped.road.vehicles:
            if v is not ego:
                minspd = min(minspd, v.speed)
    out = outcome(env, term) if done else "timeout"
    G = sum(r * gamma ** t for t, r in enumerate(rewards))
    return {"outcome": out, "G": G, "steps": steps, "F": F, "phis": phis, "ttcs": ttcs, "minspd": minspd, "term": term}


def selftest(args):
    results = []

    only = [x.strip().lower() for x in args.only.split(",") if x.strip()]

    def check(name, fn):
        if only and not any(o in name.lower() for o in only):
            return True
        t0 = time.time()
        try:
            ok, msg = fn()
        except Exception as e:
            import traceback
            traceback.print_exc()
            ok, msg = False, f"{type(e).__name__}: {e}"
        results.append((name, ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name} ({time.time() - t0:.0f}s) {msg}", flush=True)
        return ok

    # 1. versions / GPU
    def t_versions():
        import torch, gymnasium, stable_baselines3, highway_env
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA (cpu-only torch or driver problem)"
        return True, (f"python {sys.version.split()[0]}, torch {torch.__version__}, sb3 {stable_baselines3.__version__}, "
                      f"gymnasium {gymnasium.__version__}, highway-env {getattr(highway_env, '__version__', '?')}, GPU: {gpu}")

    # 2. pure reward maths
    def t_math():
        g = np.array([1.0, 0.0])
        assert abs(min_ttc([0, 0], [9, 0], [[30, 0]], [[-9, 0]], heading=g) - (30 - MARGIN) / 18) < 1e-6, "head-on TTC"
        assert min_ttc([0, 0], [9, 0], [[30, 4]], [[-9, 0]], heading=g) == np.inf, "oncoming lane 4 m away must be ignored"
        assert min_ttc([0, 0], [5, 0], [[-10, 0]], [[9, 0]], heading=g) == np.inf, "follower behind must be ignored"
        assert math.isfinite(min_ttc([0, 0], [5, 0], [[-10, 0]], [[9, 0]])), "follower counts without the heading filter"
        assert min_ttc([0, 0], [0, 0], [[-1, 0]], [[9, 0]], heading=g) == np.inf, "a car even 1 m behind must be ignored"
        assert min_ttc([0, 0], [0, 0], [[10, 0]], [[-9, 0]], heading=g) < 1.0, "a car in front must count"
        t = min_ttc([0, 0], [9, 0], [[20, -20]], [[0, 9]], heading=g)
        assert 1.0 < t < 3.0, f"crossing TTC {t}"
        assert ttc_penalty(3.0) == 0 and abs(ttc_penalty(1.5) - 0.25) < 1e-9 and ttc_penalty(0) == 1.0, "penalty shape"
        assert abs(W_TTC * ttc_penalty(1.5) - HS_PER_SEC) < 1e-9, "TTC penalty should equal the speed bonus at 1.5 s"
        assert abs(gamma_step(0.9, 5) ** 5 - 0.9) < 1e-12, "gamma per second"
        assert next_eval_after(0, 1_000_000) == 100_000 and next_eval_after(600_000, 1_000_000) == 1_000_000 \
            and next_eval_after(1_000_000, 1_000_000) == 2_000_000, "eval schedule"
        return True, f"TTC head-on {(30 - MARGIN) / 18:.2f}s, crossing {t:.2f}s, gamma/decision {gamma_step():.4f}"

    # 3. environment + reward terms
    def t_env():
        apply_noreverse_fix()
        gamma = gamma_step()
        lines = []
        for s in AGENTS:
            cfg = Cfg(s, args.crash)
            env = make_env(cfg, shaped=True, gamma=gamma)
            go = env.unwrapped.action_type.actions_indexes["IDLE"]
            outs, minspd, ttc_steps, steps_total, arrived_phi = [], 1e9, 0, 0, []
            for seed in range(30001, 30013):
                r = run_episode(env, go, seed, gamma)
                outs.append(r["outcome"])
                minspd = min(minspd, r["minspd"])
                ttc_steps += sum(1 for x in r["ttcs"] if x < T_H)
                steps_total += r["steps"]
                if r["F"] and r["term"]:
                    tele = sum(gamma ** t * f for t, f in enumerate(r["F"]))
                    assert abs(tele) < 1e-6, f"{s}: shaping must telescope to 0 on terminated episodes, got {tele}"
                if r["outcome"] == "arrived" and r["phis"] and len(r["phis"]) >= 2:
                    arrived_phi.append(r["phis"][-2])
            env.close()
            msg = (f"{s:<5} always-go outcomes {dict((o, outs.count(o)) for o in set(outs))}, lowest other-car speed {minspd:.2f}"
                   + (f", TTC<{T_H:g}s on {100 * ttc_steps / max(steps_total, 1):.0f}% of steps" if s in ("ttc", "both") else "")
                   + (f", progress before arrival {np.mean(arrived_phi):.2f} of {KAPPA:g}" if arrived_phi else ""))
            lines.append(msg)
            assert minspd > -0.05, f"{s}: cars reverse"
            if arrived_phi:
                assert np.mean(arrived_phi) > 0.8 * KAPPA, f"{s}: progress should be close to {KAPPA:g} at arrival"
        return True, "\n      " + "\n      ".join(lines)

    # 4. return ordering: arrived > timeout > crash for every variant
    def t_order():
        apply_noreverse_fix()
        gamma = gamma_step()
        lines, bad = [], False
        for s in AGENTS:
            cfg = Cfg(s, args.crash)
            env = make_env(cfg, shaped=True, gamma=gamma)
            acts = env.unwrapped.action_type.actions_indexes
            G = {}
            for pol, idx in (("go", acts["IDLE"]), ("stop", acts["SLOWER"])):
                for seed in range(40001, 40013):
                    r = run_episode(env, idx, seed, gamma)
                    G.setdefault(r["outcome"], []).append(r["G"])
            env.close()
            m = {k: float(np.mean(v)) for k, v in G.items()}
            a, t_, c = m.get("arrived", float("nan")), m.get("timeout", float("nan")), m.get("crash", float("nan"))
            ok = (math.isnan(a) or math.isnan(t_) or a > t_) and (math.isnan(t_) or math.isnan(c) or t_ > c)
            bad |= not ok
            lines.append(f"{s:<5} mean return: arrived {a:6.2f} | timeout {t_:6.2f} | crash {c:6.2f}   {'OK' if ok else 'VIOLATED'}")
        return (not bad), "\n      " + "\n      ".join(lines)

    # 5. SubprocVecEnv + DQN, cpu and cuda, checkpoint round trip
    def t_vec(device):
        def run():
            import torch
            if device == "cuda" and not torch.cuda.is_available():
                return True, "skipped (no CUDA)"
            torch.set_num_threads(1)
            from stable_baselines3 import DQN
            apply_noreverse_fix()
            cfg = Cfg("both", args.crash)
            venv = make_vec(cfg, 2, prefetch=(args.prefetch == "on"))
            try:
                model = new_model(cfg, venv, 2, device, buffer_size=20_000)
                t0 = time.time()
                model.learn(total_timesteps=4000)
                fps = 4000 / (time.time() - t0)
                tmp = Path(args.runs) / "_selftest"
                tmp.mkdir(parents=True, exist_ok=True)
                save_model(model, tmp / "latest.zip", rotate=True)
                save_model(model, tmp / "latest.zip", rotate=True)
                assert (tmp / "latest_prev.zip").exists(), "rotation failed"
                save_buffer(model, tmp / "buffer.pkl")
                m2 = DQN.load(str(tmp / "latest.zip"), env=venv, device=device)
                m2.load_replay_buffer(str(tmp / "buffer.pkl"))
                obs = venv.reset()
                a1, _ = model.predict(obs, deterministic=True)
                a2, _ = m2.predict(obs, deterministic=True)
                assert (a1 == a2).all(), "loaded model predicts differently"
                assert buf_samples(m2) == buf_samples(model), "buffer size mismatch after reload"
                return True, f"2 envs, {fps:.0f} steps/s (incl. start-up), save/rotate/load OK, buffer {buf_samples(m2)} samples restored"
            finally:
                venv.close()
        return run

    # 5b. how fast do 8 simulators run without / with the background reset?  (random actions, no learning)
    def t_prefetch():
        apply_noreverse_fix()
        cfg = Cfg("both", args.crash)
        out = {}
        for pf in (False, True):
            venv = make_vec(cfg, 8, prefetch=pf)
            try:
                venv.reset()
                n_act = venv.action_space.n
                rng = np.random.default_rng(0)
                for _ in range(20):                                   # warm-up
                    venv.step(rng.integers(0, n_act, 8))
                t0, steps, eps = time.time(), 0, 0
                while time.time() - t0 < 20:
                    _, _, dones, _ = venv.step(rng.integers(0, n_act, 8))
                    steps += 8
                    eps += int(np.sum(dones))
                out[pf] = (steps / (time.time() - t0), eps)
            finally:
                venv.close()
        sp = out[True][0] / out[False][0]
        return True, (f"8 envs, random actions: without {out[False][0]:.0f} steps/s, with background reset {out[True][0]:.0f} steps/s "
                      f"(x{sp:.2f}; {out[True][1]} episodes finished)")

    # 6. drive logging
    def t_drive():
        if args.no_drive:
            return True, "skipped (--no-drive)"
        d = Path(args.drive)
        t0 = time.time()
        d.mkdir(parents=True, exist_ok=True)
        p = d / "selftest.txt"
        p.write_text(f"selftest {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        ok = p.read_text().startswith("selftest")
        p.unlink()
        return ok, f"wrote and read a file in {d} in {time.time() - t0:.2f}s"

    check("versions / GPU visible to torch", t_versions)
    check("reward maths (unit tests)", t_math)
    check("environment + reward terms (4 variants)", t_env)
    check("return ordering arrived > timeout > crash", t_order)
    check("vec env + DQN on cpu + checkpoint round trip", t_vec("cpu"))
    check("vec env + DQN on cuda + checkpoint round trip", t_vec("cuda"))
    check("prefetch speed (8 simulators)", t_prefetch)
    check("drive log folder writable", t_drive)
    print("\nSUMMARY:", ", ".join(f"{n}: {'PASS' if ok else 'FAIL'}" for n, ok in results))
    return 0 if all(ok for _, ok in results) else 1


# ----------------------------------------------------------------------------------------------
# plot
# ----------------------------------------------------------------------------------------------
def run_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for s in AGENTS:
        p = Path(args.runs) / Cfg(s, args.crash, args.seed).name / "eval.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(open(p)))
        x = [float(r["step"]) / 1e6 for r in rows]
        for ax, m in zip(axes, ("crash_pct", "arrived_pct", "timeout_pct")):
            ax.plot(x, [float(r[m]) for r in rows], marker="o", ms=3, label=s)
    for ax, t in zip(axes, ("Crash %", "Arrived %", "Timeout %")):
        ax.set_title(t)
        ax.set_xlabel("training steps [millions]")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("100 fixed evaluation episodes per point (about +-5 percentage points of noise)")
    fig.tight_layout()
    out = Path(args.runs) / "curves.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "bench", "run", "agent", "status", "plot"])
    ap.add_argument("--shaping", default="both", choices=AGENTS)
    ap.add_argument("--crash", type=float, default=15.0, help="collision penalty magnitude (15 = about 1.5 completed trips; env default is 5)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=6, help="parallel envs per agent")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--utd", type=float, default=1.0, help="learning updates per collected sample (1 = earlier runs, 0.25 = classic DQN)")
    ap.add_argument("--until", default="", help='stop time, local PC time, e.g. "2026-11-16 08:00"')
    ap.add_argument("--runs", default=DEFAULT_RUNS)
    ap.add_argument("--drive", default=DEFAULT_DRIVE, help="folder on the network drive for the mirrored logs")
    ap.add_argument("--no-drive", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--final-episodes", type=int, default=300)
    ap.add_argument("--ckpt-min", type=float, default=30.0, help="minutes between 'latest' checkpoints")
    ap.add_argument("--buffer-h", type=float, default=6.0, help="hours between replay-buffer saves")
    ap.add_argument("--bench-seconds", type=int, default=0)
    ap.add_argument("--bench-out", default="")
    ap.add_argument("--prefetch", default="on", choices=["on", "off"], help="build each worker's next episode in the background")
    ap.add_argument("--prefetch-list", default="off,on")
    ap.add_argument("--only", default="", help="selftest: run only checks whose name contains one of these words, e.g. vec,prefetch")
    ap.add_argument("--devices", default="cpu")
    ap.add_argument("--n-envs-list", default="8,12")
    ap.add_argument("--utd-list", default="1")
    args = ap.parse_args()

    if args.cmd == "selftest":
        sys.exit(selftest(args))
    elif args.cmd == "bench":
        if args.bench_seconds <= 0:
            args.bench_seconds = 75
        run_bench(args)
    elif args.cmd == "run":
        run_master(args)
    elif args.cmd == "agent":
        sys.exit(agent_bench(args) if args.bench_seconds > 0 else agent_main(args))
    elif args.cmd == "status":
        print_status(args)
    elif args.cmd == "plot":
        run_plot(args)


if __name__ == "__main__":
    freeze_support()
    main()