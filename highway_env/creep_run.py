"""
creep_run.py - ONE extra DQN agent with a creep speed. Put it next to long_run.py and watch.py.

The ego's target speeds become 0 / 2 / 4.5 / 9 m/s (default env: 0 / 4.5 / 9), so it can inch forward.
Everything else (reward, traffic, DQN settings, evaluation episodes) is the same as long_run.py.
It writes to its own folders (runs_creep, X:\\vip_runs\\creep), so it never touches the main run.

  python creep_run.py check                                   # ~1 min: confirms the creep speed really exists + short training test
  python creep_run.py run --until "2026-11-16 08:00"          # train (re-run the same command to resume)
  python creep_run.py watch --episodes 5                      # watch the trained creep agent
  python long_run.py status --runs runs_creep --crash 15      # results table (add the same --shaping base via the folder name)

Options: --shaping none|ttc|prog|both (default prog), --speeds 0,2,4.5,9, --timeout-penalty 0 (one-off penalty when the 13 s run out).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, json, sys, time, traceback
from multiprocessing import freeze_support
from pathlib import Path

import long_run as lr


def make_timeout_wrapper(gym):
    class TimeoutPenalty(gym.Wrapper):
        """Subtracts a one-off penalty when the episode ends by the time limit (not by crash/arrival)."""

        def __init__(self, env, penalty):
            super().__init__(env)
            self.penalty = float(penalty)

        def step(self, action):
            obs, r, term, trunc, info = self.env.step(action)
            if trunc and not term:
                r -= self.penalty
            return obs, r, term, trunc, info

    return TimeoutPenalty


class EnvMaker:
    """Same env as long_run.make_env, plus custom target speeds (and an optional timeout penalty while training)."""

    def __init__(self, speeds, timeout_penalty=0.0):
        self.speeds, self.timeout_penalty = [float(s) for s in speeds], float(timeout_penalty)

    def __call__(self, cfg, shaped=True, gamma=None, render_mode=None):
        import gymnasium as gym
        import highway_env
        try:
            gym.register_envs(highway_env)
        except Exception:
            pass
        dt = 1.0 / lr.FREQ
        conf = {
            "policy_frequency": lr.FREQ,
            "simulation_frequency": lr.SIM_FREQ,
            "collision_reward": -float(cfg.crash),
            "arrived_reward": lr.ARRIVED,
            "high_speed_reward": lr.HS_PER_SEC * dt,
            "spawn_probability": lr.SPAWN_PER_SEC * dt,
            "action": {"type": "DiscreteMetaAction", "longitudinal": True, "lateral": False,
                       "target_speeds": list(self.speeds)},
        }
        try:
            env = gym.make(lr.ENV_ID, config=conf, render_mode=render_mode)
        except TypeError:
            env = gym.make(lr.ENV_ID, render_mode=render_mode)
            env.unwrapped.configure(conf)
        if shaped and cfg.shaping != "none":
            env = lr.make_wrapper(gym)(env, cfg, gamma if gamma is not None else lr.gamma_step())
        if shaped and self.timeout_penalty > 0:
            env = make_timeout_wrapper(gym)(env, self.timeout_penalty)
        return env


class CreepFactory:
    """Env constructor for the worker processes."""

    def __init__(self, maker, cfg, gamma):
        self.maker, self.cfg, self.gamma = maker, cfg, gamma

    def __call__(self):
        lr.apply_noreverse_fix()
        return self.maker(self.cfg, shaped=True, gamma=self.gamma)


def install(maker):
    """Make long_run use the creep env everywhere in THIS process (training envs + evaluation)."""
    def make_vec(cfg, n_envs, subproc=True, prefetch=True):
        from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
        fns = [CreepFactory(maker, cfg, lr.gamma_step()) for _ in range(n_envs)]
        return SubprocVecEnv(fns) if subproc else DummyVecEnv(fns)

    lr.make_env = maker
    lr.make_vec = make_vec


def check_settings(args):
    """A run folder belongs to one setting: refuse to resume it with different speeds/penalty."""
    root = Path(args.runs)
    root.mkdir(parents=True, exist_ok=True)
    cur = {"speeds": args.speed_list, "timeout_penalty": args.timeout_penalty}
    f = root / "settings.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old != cur:
            sys.exit(f"{root} was started with {old}, now asked for {cur}. Use the same options, or another --runs folder.")
    else:
        f.write_text(json.dumps(cur))


def agent_args(args):
    return argparse.Namespace(
        shaping=args.shaping, crash=args.crash, seed=args.seed, runs=args.runs, drive=args.drive, no_drive=args.no_drive,
        device="cpu", until=args.until, n_envs=args.n_envs, prefetch="off", utd=args.utd, eval_every=1_000_000,
        eval_episodes=100, final_episodes=300, ckpt_min=30.0, buffer_h=6.0)


def run(args):
    if not args.until:
        sys.exit('give --until "YYYY-MM-DD HH:MM", e.g. --until "2026-11-16 08:00"')
    if lr.parse_until(args.until) <= time.time():
        sys.exit("--until is in the past")
    check_settings(args)
    print(f"creep agent: base reward '{args.shaping}', target speeds {args.speed_list} m/s, timeout penalty {args.timeout_penalty:g}, "
          f"collision penalty {args.crash:g}, {args.n_envs} envs, until {args.until}. Keep this window open.", flush=True)
    for attempt in range(50):
        try:
            rc = lr.agent_main(agent_args(args))
            if rc in (0, 130):
                break
        except KeyboardInterrupt:
            break
        except Exception:
            traceback.print_exc()
        if time.time() >= lr.parse_until(args.until):
            break
        print(f"[{time.strftime('%a %H:%M')}] agent stopped unexpectedly; restart #{attempt + 1} from its last checkpoint", flush=True)
        time.sleep(10)
    print("creep run ended.")


def check(args, maker):
    lr.apply_noreverse_fix()
    cfg = lr.Cfg(args.shaping, args.crash, args.seed)
    env = maker(cfg, shaped=True)
    env.reset(seed=1)
    ego = env.unwrapped.controlled_vehicles[0]
    acts = env.unwrapped.action_type.actions_indexes
    print("actions:", dict(acts))
    print("ego target speeds:", [float(x) for x in getattr(ego, "target_speeds", [])], "(expected", args.speed_list, ")")
    seen = []
    for k in range(len(args.speed_list) + 1):
        env.step(acts["SLOWER"])
        ego = env.unwrapped.controlled_vehicles[0]
        seen.append(round(float(getattr(ego, "target_speed", float("nan"))), 2))
    print("target speed after each SLOWER:", seen)
    env.close()
    ok = len(args.speed_list) > 1 and sorted(args.speed_list)[1] in seen
    print("creep speed reachable:", "YES" if ok else "NO  <-- paste this output to Claude")
    r = lr.evaluate(Fixed(acts["IDLE"]), cfg, 20)
    print(f"always-go, 20 episodes: crash {r['crash_pct']:.0f}% arrived {r['arrived_pct']:.0f}% timeout {r['timeout_pct']:.0f}%")
    import torch
    torch.set_num_threads(1)
    venv = lr.make_vec(cfg, 2)
    try:
        model = lr.new_model(cfg, venv, 2, "cpu", buffer_size=20_000)
        t0 = time.time()
        model.learn(total_timesteps=2500)
        print(f"training test OK: 2 envs, {2500 / (time.time() - t0):.0f} steps/s (incl. start-up)")
    finally:
        venv.close()


class Fixed:
    def __init__(self, a):
        self.a = a

    def predict(self, obs, deterministic=True):
        return self.a, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "watch"])
    ap.add_argument("--shaping", default="prog", choices=lr.AGENTS, help="base reward of the creep agent")
    ap.add_argument("--speeds", default="0,2,4.5,9", help="ego target speeds [m/s]")
    ap.add_argument("--timeout-penalty", type=float, default=0.0)
    ap.add_argument("--crash", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--utd", type=float, default=1.0)
    ap.add_argument("--until", default="")
    ap.add_argument("--runs", default="runs_creep")
    ap.add_argument("--drive", default=r"X:\vip_runs\creep")
    ap.add_argument("--no-drive", action="store_true")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=10_000)
    ap.add_argument("--model", default="")
    args = ap.parse_args()
    args.speed_list = [float(x) for x in args.speeds.split(",") if x]

    maker = EnvMaker(args.speed_list, args.timeout_penalty)
    install(maker)
    if args.cmd == "check":
        check(args, maker)
    elif args.cmd == "run":
        run(args)
    else:
        import watch
        watch.watch(args)


if __name__ == "__main__":
    freeze_support()
    main()
