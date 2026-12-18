"""
watch.py - watch trained agents and measure trivial baselines. Put it next to long_run.py.

  python watch.py baseline                              # always-go / always-stop on the 100 evaluation episodes
  python watch.py watch --shaping none --episodes 5     # window + outcome per episode (none | ttc | prog | both)
  python watch.py record                                # videos: ~10 crash / arrived / timeout episodes for each of the 4 models
  python watch.py record --shaping ttc --per-outcome 5  # one model only
  python watch.py longer --duration 20                  # re-score the 4 models with a longer time limit (no retraining)
  python watch.py shield                                # re-score the 4 models with a rule-based safety shield on top (no retraining)
  python watch.py shield --rules follow,cross           # switch rules on/off: follow | cross | creep

record: picks episodes at random from a pool of evaluation episodes, using each model's latest checkpoint.
Output: videos/<model>/<outcome>/seed_XXXXX.mp4 plus videos/<model>/index.csv.
MP4 needs:  python -m pip install imageio imageio-ffmpeg   (without it, GIFs are written instead)

Uses the same evaluation episodes (seeds 10000, 10001, ...) and the same unshaped env as long_run.py.
Safe to run while training is running.
"""
import argparse, csv, random
from pathlib import Path

import numpy as np

import long_run as lr


class Fixed:
    """Fake 'model' that always picks the same action."""
    def __init__(self, a):
        self.a = a

    def predict(self, obs, deterministic=True):
        return self.a, None


def baseline(args):
    lr.apply_noreverse_fix()
    cfg = lr.Cfg("none", args.crash, args.seed)
    env = lr.make_env(cfg, shaped=False)
    idx = dict(env.unwrapped.action_type.actions_indexes)
    env.close()
    print(f"{args.episodes} evaluation episodes, {lr.FREQ} Hz, actions {idx}")
    for name, key in (("always-go (IDLE)", "IDLE"), ("always-faster", "FASTER"), ("always-stop (SLOWER)", "SLOWER")):
        r = lr.evaluate(Fixed(idx[key]), cfg, args.episodes)
        print(f"  {name:<22} crash {r['crash_pct']:.0f}%  arrived {r['arrived_pct']:.0f}%  timeout {r['timeout_pct']:.0f}%")


def watch(args):
    from stable_baselines3 import DQN
    lr.apply_noreverse_fix()
    cfg = lr.Cfg(args.shaping, args.crash, args.seed)
    path = Path(args.model) if args.model else Path(args.runs) / cfg.name / "ckpt" / "latest.zip"
    if not path.exists():
        raise SystemExit(f"model not found: {path}")
    model = DQN.load(str(path), device="cpu")
    print(f"{cfg.name}: {path} ({model.num_timesteps / 1e6:.1f}M steps)")
    env = lr.make_env(cfg, shaped=False, render_mode="human")
    env.unwrapped.config["real_time_rendering"] = True
    names = {v: k for k, v in env.unwrapped.action_type.actions_indexes.items()}
    counts = {}
    for i in range(args.episodes):
        obs, _ = env.reset(seed=args.first_seed + i)
        done, term, acts = False, False, []
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(int(a))
            acts.append(int(a))
            done = term or trunc
            env.render()
        o = lr.outcome(env, term)
        counts[o] = counts.get(o, 0) + 1
        share = ", ".join(f"{names[k]} {100 * acts.count(k) / len(acts):.0f}%" for k in sorted(names))
        print(f"  episode seed {args.first_seed + i}: {o:<8} {env.unwrapped.time:5.1f} s   actions: {share}")
    env.close()
    print("  total:", counts)


def play(env, model, seed, frames=None):
    """One greedy episode. Returns (outcome, duration [s], action counts). Appends frames if a list is given."""
    obs, _ = env.reset(seed=seed)
    if frames is not None:
        frames.append(env.render())
    done, term, acts, steps = False, False, [], 0
    cap = int(env.unwrapped.config["duration"] * lr.FREQ) + 10
    while not done and steps < cap:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(int(a))
        acts.append(int(a))
        steps += 1
        done = term or trunc
        if frames is not None:
            frames.append(env.render())
    return (lr.outcome(env, term) if done else "timeout"), float(env.unwrapped.time), acts


def save_video(frames, path, repeat=3):
    """MP4 (15 fps, each decision frame shown 3 times = real time) with imageio; GIF with Pillow otherwise."""
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401  (the ffmpeg binary)
        p = path.with_suffix(".mp4")
        with imageio.get_writer(str(p), fps=lr.FREQ * repeat, macro_block_size=1) as w:
            for f in frames:
                for _ in range(repeat):
                    w.append_data(f)
        return p
    except ImportError:
        from PIL import Image
        p = path.with_suffix(".gif")
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(str(p), save_all=True, append_images=imgs[1:], duration=int(1000 / lr.FREQ), loop=0)
        return p


def record(args):
    from stable_baselines3 import DQN
    lr.apply_noreverse_fix()
    rng = random.Random(args.pick_seed)
    for shaping in ([args.shaping] if args.shaping else lr.AGENTS):
        cfg = lr.Cfg(shaping, args.crash, args.seed)
        path = Path(args.model) if args.model else Path(args.runs) / cfg.name / "ckpt" / "latest.zip"
        if not path.exists():
            print(f"{cfg.name}: no model at {path}, skipped")
            continue
        model = DQN.load(str(path), device="cpu")
        out = Path(args.out) / cfg.name
        out.mkdir(parents=True, exist_ok=True)
        names = None
        # pass 1 (no rendering, fast): outcome of every episode in the pool
        env = lr.make_env(cfg, shaped=False)
        names = {v: k for k, v in env.unwrapped.action_type.actions_indexes.items()}
        by = {"crash": [], "arrived": [], "timeout": []}
        for i in range(args.pool):
            o, _, _ = play(env, model, args.first_seed + i)
            by[o].append(args.first_seed + i)
        env.close()
        n = float(args.pool)
        print(f"{cfg.name} ({model.num_timesteps / 1e6:.1f}M steps), {args.pool} episodes: "
              + ", ".join(f"{k} {100 * len(v) / n:.0f}%" for k, v in by.items()))
        # pass 2: replay a random sample of each outcome with rendering
        env = lr.make_env(cfg, shaped=False, render_mode="rgb_array")
        env.unwrapped.config["offscreen_rendering"] = True          # no window while recording
        rows = []
        for o, seeds in by.items():
            for seed in sorted(rng.sample(seeds, min(args.per_outcome, len(seeds)))):
                frames = []
                o2, t, acts = play(env, model, seed, frames)
                d = out / o2                                         # folder = what really happened in the replay
                d.mkdir(exist_ok=True)
                p = save_video(frames, d / f"seed_{seed}")
                share = {names[k]: round(100 * acts.count(k) / max(len(acts), 1)) for k in sorted(names)}
                rows.append({"seed": seed, "outcome": o2, "expected": o, "duration_s": round(t, 1), **share,
                             "file": str(p.relative_to(out)) if p else ""})
        env.close()
        with open(out / "index.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["seed"])
            w.writeheader()
            w.writerows(rows)
        diff = sum(1 for r in rows if r["outcome"] != r["expected"])
        print(f"  saved {len(rows)} videos in {out}" + (f"  (note: {diff} replays ended differently from pass 1)" if diff else ""))


class Shield:
    """Rule-based safety layer on top of a policy. The policy proposes an action; the shield may replace it.

    follow: keep a gap to the car ahead in the ego's lane corridor:  gap >= d0 + headway * (speed the action leads to)
    cross : assume every car keeps its velocity and the ego drives straight at the speed the action leads to;
            if any car comes closer than `margin` within `horizon` seconds, the action is unsafe
    creep : if the ego has stood still for `creep_after` decisions and going is safe by the rules above, go
    An unsafe action is replaced by the fastest slower action that is safe, otherwise SLOWER.
    It uses the simulator's true positions and velocities (the same information the observation holds)."""

    def __init__(self, model, env, rules=("follow", "cross", "creep"), horizon=2.5, margin=3.5, d0=6.0, headway=1.0,
                 corridor=2.0, creep_after=10):
        self.model, self.env, self.rules = model, env, set(rules)
        self.horizon, self.margin, self.d0, self.headway, self.corridor, self.creep_after = horizon, margin, d0, headway, corridor, creep_after
        self.idx = dict(env.unwrapped.action_type.actions_indexes)
        self._ego, self.still, self.n, self.overrides = None, 0, 0, 0

    def _speeds(self, ego):
        """Target speed each action leads to (same logic as the simulator: one level below / keep / one level above)."""
        ts = [float(x) for x in ego.target_speeds]
        try:
            i = int(ego.speed_to_index(ego.speed))
        except Exception:
            i = min(range(len(ts)), key=lambda k: abs(ts[k] - ego.speed))
        cur = float(getattr(ego, "target_speed", ts[i]))
        return {self.idx["SLOWER"]: ts[max(i - 1, 0)], self.idx["IDLE"]: cur, self.idx["FASTER"]: ts[min(i + 1, len(ts) - 1)]}

    def safe(self, p, heading, v_cand, P, V):
        """p: ego position, heading: ego heading [rad], v_cand: candidate ego speed, P/V: other cars' positions/velocities."""
        if v_cand <= 0.05 or len(P) == 0:
            return True                                       # stopping is always allowed
        h = np.array([np.cos(heading), np.sin(heading)])
        nrm = np.array([-h[1], h[0]])
        r = np.asarray(P, dtype=float).reshape(-1, 2) - np.asarray(p, dtype=float)
        V = np.asarray(V, dtype=float).reshape(-1, 2)
        ahead, lat = r @ h, np.abs(r @ nrm)
        if "follow" in self.rules:
            lead = (ahead > 0) & (lat < self.corridor)
            if np.any(ahead[lead] < self.d0 + self.headway * v_cand):
                return False
        if "cross" in self.rules:
            keep = ahead > -2.0                               # cars behind the ego cannot be avoided by braking
            rr, v = r[keep], V[keep] - h * v_cand
            if len(rr):
                vv = (v * v).sum(1)
                t = np.clip(-(rr * v).sum(1) / np.maximum(vv, 1e-9), 0.0, self.horizon)
                dmin = np.linalg.norm(rr + v * t[:, None], axis=1)
                if np.any(dmin < self.margin):
                    return False
        return True

    def predict(self, obs, deterministic=True):
        a, _ = self.model.predict(obs, deterministic=True)
        a = int(a)
        u = self.env.unwrapped
        ego = u.controlled_vehicles[0]
        if ego is not self._ego:                              # new episode
            self._ego, self.still = ego, 0
        others = [v for v in u.road.vehicles if v is not ego]
        P = np.array([v.position for v in others]).reshape(-1, 2)
        V = np.array([v.velocity for v in others]).reshape(-1, 2)
        sp = self._speeds(ego)
        ok = lambda act: self.safe(ego.position, ego.heading, sp[act], P, V)
        self.still = self.still + 1 if ego.speed < 0.5 else 0
        choice = None
        if "creep" in self.rules and self.still >= self.creep_after and ok(self.idx["FASTER"]):
            choice = self.idx["FASTER"]
        if choice is None:
            cands = [a] + sorted((c for c in sp if c != a and sp[c] < sp[a]), key=lambda c: -sp[c])
            choice = next((c for c in cands if ok(c)), self.idx["SLOWER"])
        self.n += 1
        self.overrides += int(choice != a)
        return choice, None


def score(env, model, episodes, first_seed):
    c = {"crash": 0, "arrived": 0, "timeout": 0}
    for i in range(episodes):
        o, _, _ = play(env, model, first_seed + i)
        c[o] += 1
    n = float(episodes)
    return f"crash {100 * c['crash'] / n:3.0f}%  arrived {100 * c['arrived'] / n:3.0f}%  timeout {100 * c['timeout'] / n:3.0f}%"


def shield(args):
    """Same models, same episodes, with and without the rule-based shield. Also the shield on top of blind driving."""
    from stable_baselines3 import DQN
    lr.apply_noreverse_fix()
    rules = [x for x in args.rules.split(",") if x]
    print(f"shield rules: {rules}, {args.episodes} episodes, time limit {args.duration or 'default'} s")
    first = True
    for shaping in ([args.shaping] if args.shaping else lr.AGENTS):
        cfg = lr.Cfg(shaping, args.crash, args.seed)
        env = lr.make_env(cfg, shaped=False)
        if args.duration:
            env.unwrapped.config["duration"] = float(args.duration)
        env.reset(seed=0)
        if first:
            go = Fixed(env.unwrapped.action_type.actions_indexes["IDLE"])
            sh = Shield(go, env, rules)
            print(f"  always-go            : {score(env, go, args.episodes, args.first_seed)}")
            print(f"  always-go + shield   : {score(env, sh, args.episodes, args.first_seed)}   (shield changed {100 * sh.overrides / max(sh.n, 1):.0f}% of actions)")
            first = False
        path = Path(args.model) if args.model else Path(args.runs) / cfg.name / "ckpt" / "latest.zip"
        if path.exists():
            model = DQN.load(str(path), device="cpu")
            sh = Shield(model, env, rules)
            print(f"  {shaping:<5} DQN            : {score(env, model, args.episodes, args.first_seed)}   ({model.num_timesteps / 1e6:.1f}M steps)")
            print(f"  {shaping:<5} DQN + shield   : {score(env, sh, args.episodes, args.first_seed)}   (shield changed {100 * sh.overrides / max(sh.n, 1):.0f}% of actions)")
        else:
            print(f"  {shaping}: no model at {path}, skipped")
        env.close()


def longer(args):
    """Same models, same episodes, two time limits: how many timeouts are only the clock?"""
    from stable_baselines3 import DQN
    lr.apply_noreverse_fix()
    for shaping in ([args.shaping] if args.shaping else lr.AGENTS):
        cfg = lr.Cfg(shaping, args.crash, args.seed)
        path = Path(args.model) if args.model else Path(args.runs) / cfg.name / "ckpt" / "latest.zip"
        if not path.exists():
            print(f"{cfg.name}: no model at {path}, skipped")
            continue
        model = DQN.load(str(path), device="cpu")
        env = lr.make_env(cfg, shaped=False)
        default = float(env.unwrapped.config["duration"])
        print(f"{cfg.name} ({model.num_timesteps / 1e6:.1f}M steps), {args.episodes} episodes")
        for d in (default, float(args.duration)):
            env.unwrapped.config["duration"] = d
            c = {"crash": 0, "arrived": 0, "timeout": 0}
            for i in range(args.episodes):
                o, _, _ = play(env, model, args.first_seed + i)
                c[o] += 1
            n = float(args.episodes)
            print(f"  limit {d:4.0f} s: crash {100 * c['crash'] / n:.0f}%  arrived {100 * c['arrived'] / n:.0f}%  timeout {100 * c['timeout'] / n:.0f}%")
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baseline", "watch", "record", "longer", "shield"])
    ap.add_argument("--duration", type=float, default=0.0, help="longer / shield: time limit [s] (longer: default 20; shield: default = env's 13)")
    ap.add_argument("--rules", default="follow,cross,creep", help="shield rules to use")
    ap.add_argument("--shaping", default="", choices=[""] + lr.AGENTS, help="record: empty = all four models")
    ap.add_argument("--per-outcome", type=int, default=10, help="record: videos per outcome")
    ap.add_argument("--pool", type=int, default=200, help="record: episodes to pick from")
    ap.add_argument("--pick-seed", type=int, default=0, help="record: seed of the random choice")
    ap.add_argument("--out", default="videos")
    ap.add_argument("--crash", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=0)
    ap.add_argument("--first-seed", type=int, default=10_000)
    ap.add_argument("--runs", default=lr.DEFAULT_RUNS)
    ap.add_argument("--model", default="", help="path to a specific .zip (default: the agent's latest checkpoint)")
    args = ap.parse_args()
    if args.episodes <= 0 and args.cmd not in ("longer", "shield"):
        args.episodes = 100 if args.cmd == "baseline" else 5
    if args.cmd == "record":
        record(args)
    elif args.cmd in ("longer", "shield"):
        if args.episodes <= 0:
            args.episodes = 100
        if args.cmd == "longer":
            args.duration = args.duration or 20.0
            longer(args)
        else:
            shield(args)
    else:
        args.shaping = args.shaping or "none"
        baseline(args) if args.cmd == "baseline" else watch(args)