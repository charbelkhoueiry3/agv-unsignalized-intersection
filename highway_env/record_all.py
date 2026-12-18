"""
record_all.py - videos of every trained model, with and without the safety shield.

  python record_all.py                         # 5 videos per outcome, 20 s time limit, all models
  python record_all.py --per-outcome 3 --duration 13
  python record_all.py --only prog             # only the main "prog" agent
  python record_all.py --only none --per-outcome 1    # a quick sample: a few videos only

Output:  videos_all/<model>/no_shield/{arrived,crash,timeout}/seed_XXXXX.mp4
         videos_all/<model>/shield/{arrived,crash,timeout}/seed_XXXXX.mp4
         videos_all/<model>/index.csv          (seed, outcome, duration, how often the shield stepped in)

- Episodes are picked at random from the formal test results (formal_test/), so each folder holds real examples
  of that outcome. If the formal test was not run for this time limit, the outcomes are worked out first.
- With the shield, the episodes that CRASHED WITHOUT the shield are recorded too, so you can see what the shield does to them.
- Each video shows the time, the DQN's action, and "SHIELD -> action" in red whenever the shield replaced it.
Put it next to long_run.py, creep_run.py, watch.py and formal_test.py.  MP4 needs imageio + imageio-ffmpeg (already installed).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, csv, json, random, re, subprocess, sys, time
from pathlib import Path

OUT = Path("videos_all")
OUTCOMES = ("arrived", "crash", "timeout")


class Tap:
    """Remembers what the DQN proposed, so the video can show when the shield changed it."""
    def __init__(self, model):
        self.model, self.last = model, None

    def predict(self, obs, deterministic=True):
        a, s = self.model.predict(obs, deterministic=True)
        self.last = int(a)
        return a, s


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def annotate(frame, lines):
    """Write text lines (text, colour) in the top-left corner of a frame."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        img = Image.fromarray(frame)
        d = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default(size=20)
        except TypeError:
            font = ImageFont.load_default()
        y = 8
        for text, col in lines:
            d.text((10, y), text, fill=col, font=font)
            y += 26
        return np.asarray(img)
    except Exception:
        return frame


# ----------------------------------------------------------------------------------------------
# worker: one model in one mode (no_shield / shield)
# ----------------------------------------------------------------------------------------------
def worker(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    import long_run as lr
    import watch
    import formal_test as ft
    lr.apply_noreverse_fix()
    cfg = lr.Cfg("none", 15.0, 0)

    def make(render):
        if spec["speeds"] and [float(s) for s in spec["speeds"]] != ft.STD_SPEEDS:
            import creep_run as cr
            env = cr.EnvMaker(spec["speeds"], 0.0)(cfg, shaped=False, render_mode=render)
        else:
            env = lr.make_env(cfg, shaped=False, render_mode=render)
        env.unwrapped.config["duration"] = float(spec["duration"])
        tr = float(spec.get("traffic", 1.0))
        if tr != 1.0:                                      # same rule as formal_test.py --traffic
            c = env.unwrapped.config
            c["spawn_probability"] = min(1.0, float(c["spawn_probability"]) * tr)
            c["initial_vehicle_count"] = int(round(int(c.get("initial_vehicle_count", 10)) * tr))
        if render:
            env.unwrapped.config["offscreen_rendering"] = True
        return env

    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import DQN
    base = DQN.load(spec["model"], device="cpu")
    cap = int(float(spec["duration"]) * lr.FREQ) + 10

    def policy(env):
        tap = Tap(base)
        pol = watch.Shield(tap, env, spec["rules"], **spec["shield_kw"]) if spec["shield"] else tap
        return tap, pol

    def play(env, seed, frames=None):
        tap, pol = policy(env)
        names = {v: k for k, v in env.unwrapped.action_type.actions_indexes.items()}
        obs, _ = env.reset(seed=seed)
        done, term, steps, changed = False, False, 0, 0
        while not done and steps < cap:
            a, _ = pol.predict(obs, deterministic=True)
            a = int(a)
            obs, _, term, trunc, _ = env.step(a)
            steps += 1
            done = term or trunc
            over = spec["shield"] and a != tap.last
            changed += int(over)
            if frames is not None:
                ego = env.unwrapped.controlled_vehicles[0]
                lines = [(f"t {env.unwrapped.time:4.1f} s   speed {ego.speed:4.1f} m/s", (255, 255, 255)),
                         (f"DQN: {names[tap.last]}", (255, 255, 255))]
                if over:
                    lines.append((f"SHIELD -> {names[a]}", (255, 60, 60)))
                frames.append(annotate(env.render(), lines))
        o = lr.outcome(env, term) if done else "timeout"
        return o, float(env.unwrapped.time), changed, steps

    todo = spec["episodes"]                                   # list of [seed, note]
    if spec["classify"]:                                      # no formal results: work the outcomes out first
        env = make(None)
        by = {o: [] for o in OUTCOMES}
        for seed in spec["classify"]:
            try:
                by[play(env, seed)[0]].append(seed)
            except Exception:
                pass
        env.close()
        rng = random.Random(spec["pick_seed"])
        todo = [[s, ""] for o in OUTCOMES for s in sorted(rng.sample(by[o], min(spec["per_outcome"], len(by[o]))))] + todo
    env = make("rgb_array")
    rows, seen = [], set()
    out = Path(spec["out_dir"])
    for seed, note in todo:
        if seed in seen:
            continue
        seen.add(seed)
        try:
            frames = []
            o, t, changed, steps = play(env, seed, frames)
            d = out / o
            d.mkdir(parents=True, exist_ok=True)
            p = watch.save_video(frames, d / f"seed_{seed}")
            rows.append({"mode": spec["mode"], "seed": seed, "outcome": o, "duration_s": round(t, 1),
                         "shield_changed_pct": round(100 * changed / max(steps, 1)), "note": note,
                         "file": str(p.relative_to(out.parent)) if p else ""})
        except Exception as e:
            rows.append({"mode": spec["mode"], "seed": seed, "outcome": "error", "duration_s": 0, "shield_changed_pct": 0,
                         "note": f"{type(e).__name__}: {e}", "file": ""})
    env.close()
    Path(spec["result"]).write_text(json.dumps(rows))


# ----------------------------------------------------------------------------------------------
# master
# ----------------------------------------------------------------------------------------------
def formal_outcomes(label, shield, duration, traffic=1.0):
    """seed -> outcome from the formal test blocks, if they exist."""
    res = {}
    tag = ("shield" if shield else "plain") + (f"_traffic{traffic:g}" if traffic != 1.0 else "") + "__"
    for f in Path("formal_test/blocks").glob(tag + "*.json"):
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if r["label"] == label and bool(r["shield"]) == shield and float(r["duration"]) == float(duration):
            for row in r["rows"]:
                if row["outcome"] in OUTCOMES:
                    res[row["seed"]] = row["outcome"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "worker"])
    ap.add_argument("--per-outcome", type=int, default=5)
    ap.add_argument("--duration", type=float, default=20.0, help="time limit [s]")
    ap.add_argument("--only", default="", help="only the model with exactly this name: none | ttc | prog | both")
    ap.add_argument("--folder", default="runs_long", help="run folder to take the models from (default: the 4 main agents)")
    ap.add_argument("--ckpt", default="", help="checkpoint file name inside each ckpt folder, e.g. eval_127M.zip (default: latest.zip)")
    ap.add_argument("--traffic", type=float, default=1.0, help="traffic multiplier, as in formal_test.py")
    ap.add_argument("--modes", default="no_shield,shield", help="no_shield, shield, or both (comma-separated)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--pick-seed", type=int, default=0)
    ap.add_argument("--pool", type=int, default=200, help="episodes to look through when there are no formal results")
    ap.add_argument("--rules", default="follow,cross,creep")
    ap.add_argument("--horizon", type=float, default=2.5)
    ap.add_argument("--headway", type=float, default=1.0)
    ap.add_argument("--d0", type=float, default=6.0)
    ap.add_argument("--creep-s", type=float, default=2.0)
    ap.add_argument("--spec", default="")
    args = ap.parse_args()
    if args.cmd == "worker":
        return worker(args.spec)

    import formal_test as ft
    pols = [p for p in ft.discover(Path(".")) if p["model"] and p["label"].startswith(args.folder)
            and (not args.only or p["name"].lower() == args.only.lower())]
    if args.ckpt:                                          # a frozen checkpoint instead of latest.zip
        for p in pols:
            m = Path(p["model"]).parent / args.ckpt
            if not m.exists():
                sys.exit(f"checkpoint not found: {m}")
            p["model"] = str(m)
            p["label"] = f"ckpt/{m.parent.parent.name}/{m.stem}"   # same label formal_test.py --model uses
    if not pols:
        sys.exit("no trained models found")
    kw = dict(horizon=args.horizon, headway=args.headway, d0=args.d0, creep_after=max(int(round(args.creep_s * 5)), 1))
    (OUT / "_specs").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.pick_seed)
    jobs = []
    for p in pols:
        folder = OUT / (slug(p["name"]) + (f"_traffic{args.traffic:g}" if args.traffic != 1.0 else ""))
        picks = {}
        for shield in [m == "shield" for m in args.modes.split(",") if m]:
            known = formal_outcomes(p["label"], shield, args.duration, args.traffic)
            picks[shield] = [[s, ""] for o in OUTCOMES
                             for s in sorted(rng.sample(sorted(k for k, v in known.items() if v == o),
                                                        min(args.per_outcome, sum(1 for v in known.values() if v == o))))]
            mode = "shield" if shield else "no_shield"
            eps = list(picks[shield])
            if shield and "no_shield" in args.modes:          # also: the episodes that crashed WITHOUT the shield
                plain = formal_outcomes(p["label"], False, args.duration, args.traffic)
                eps += [[s, "crashed without shield"] for s, _ in picks[False] if plain.get(s) == "crash"]
            jid = f"{folder.name}__{mode}"
            jobs.append({"id": jid, "name": p["name"], "model": p["model"], "speeds": p["speeds"], "duration": args.duration,
                         "traffic": args.traffic, "shield": shield, "mode": mode, "rules": [x for x in args.rules.split(",") if x], "shield_kw": kw,
                         "episodes": eps, "classify": [] if known else list(range(10_000, 10_000 + args.pool)),
                         "per_outcome": args.per_outcome, "pick_seed": args.pick_seed,
                         "out_dir": str(folder / mode), "result": str(OUT / "_specs" / f"{jid}.result.json"), "folder": str(folder)})
    print(f"{len(pols)} models x {len(args.modes.split(','))} modes, up to {args.per_outcome} videos per outcome, {args.duration:g} s limit, {args.workers} at a time", flush=True)
    todo, running, t0 = list(jobs), [], time.time()
    while todo or running:
        while todo and len(running) < args.workers:
            j = todo.pop(0)
            Path(j["result"]).unlink(missing_ok=True)
            sp = OUT / "_specs" / f"{j['id']}.json"
            sp.write_text(json.dumps(j))
            log = open(OUT / "_specs" / f"{j['id']}.log", "w")
            running.append((j, subprocess.Popen([sys.executable, os.path.abspath(__file__), "worker", "--spec", str(sp)],
                                                stdout=log, stderr=subprocess.STDOUT)))
        time.sleep(1)
        for j, pr in list(running):
            if pr.poll() is None:
                continue
            running.remove((j, pr))
            if Path(j["result"]).exists():
                rows = json.loads(Path(j["result"]).read_text())
                c = {o: sum(1 for r in rows if r["outcome"] == o) for o in OUTCOMES}
                print(f"  [{time.strftime('%H:%M')}] {j['name']:<30} {j['mode']:<10} saved {len(rows)} videos "
                      f"(arrived {c['arrived']}, crash {c['crash']}, timeout {c['timeout']})", flush=True)
            else:
                print(f"  [{time.strftime('%H:%M')}] {j['name']:<30} {j['mode']:<10} FAILED: see {OUT / '_specs' / (j['id'] + '.log')}", flush=True)
    for folder in sorted({j["folder"] for j in jobs}):          # one index.csv per model
        rows = []
        for j in jobs:
            if j["folder"] == folder and Path(j["result"]).exists():
                rows += json.loads(Path(j["result"]).read_text())
        if rows:
            with open(Path(folder) / "index.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print(f"finished in {(time.time() - t0) / 60:.0f} min. Videos are in {OUT.resolve()}")


if __name__ == "__main__":
    main()
