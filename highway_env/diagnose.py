"""
diagnose.py - plays every test episode, works out WHAT happened and WHOSE FAULT it was, and sorts the videos by problem.

  python diagnose.py --only none                     # default agent (eval_127M.zip), 500 episodes, 20 s limit, with videos
  python diagnose.py --only none --no-video          # labels only (fast)
  python diagnose.py --only none --traffic 2         # in double traffic

Output:  diagnosis/<agent>/<category>/seed_XXXXX.mp4
         diagnosis/<agent>/diagnosis.csv      one row per episode: outcome, category, fault, details
         a summary table printed at the end

Categories (rules are simple geometry; check a few videos per category before trusting them):
  ARRIVED   arrived_free     always-go also arrives in this episode (no skill needed)
            arrived_earned   always-go crashes here, the agent got through (it yielded)
  CRASH     rear_end         ego drove into the car in front of it                 fault: ego
            side_not_yield   side impact while the ego was moving (ego must yield) fault: ego
            hit_from_behind  a car drove into the back of the ego                  fault: other car
            side_while_stopped  side impact while the ego stood still              fault: other car
  TIMEOUT   frozen_clear     ego stood still although going was safe most of the time   fault: ego
            blocked_ahead    a stopped car in front blocked the ego                      fault: traffic
            waiting_cross    ego waited because crossing traffic kept it unsafe          fault: traffic (heavy)
            too_slow         ego never stopped long but did not finish in time           fault: ego
"Going was safe" uses the shield's follow + cross rules (watch.py) for the speed FASTER would give.
Put it next to long_run.py, watch.py, formal_test.py and record_all.py.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, csv, json, subprocess, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path("diagnosis")
CATS = {"arrived": ["arrived_free", "arrived_earned", "arrived"],
        "crash": ["rear_end", "side_not_yield", "hit_from_behind", "side_while_stopped"],
        "timeout": ["frozen_clear", "blocked_ahead", "waiting_cross", "too_slow"]}
FAULT = {"rear_end": "ego", "side_not_yield": "ego", "hit_from_behind": "other car", "side_while_stopped": "other car",
         "frozen_clear": "ego", "blocked_ahead": "traffic", "waiting_cross": "traffic", "too_slow": "ego",
         "arrived_free": "-", "arrived_earned": "-", "arrived": "-"}


def location(veh):
    """approach / junction / exit, from highway-env's lane names (o = outer road, ir = entry, il = exit)."""
    li = getattr(veh, "lane_index", None)
    if not li:
        return "unknown"
    a = str(li[0])
    return "approach" if a.startswith("o") else "junction" if a.startswith("ir") else "exit" if a.startswith("il") else a


def frame(ego, other):
    h = np.array([np.cos(ego.heading), np.sin(ego.heading)])
    n = np.array([-h[1], h[0]])
    r = np.asarray(other.position, float) - np.asarray(ego.position, float)
    return float(r @ h), float(r @ n)


# ----------------------------------------------------------------------------------------------
def worker(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    import long_run as lr
    import watch
    import formal_test as ft
    lr.apply_noreverse_fix()
    cfg = lr.Cfg("none", 15.0, 0)
    render = "rgb_array" if spec["video"] else None
    if spec["speeds"] and [float(s) for s in spec["speeds"]] != ft.STD_SPEEDS:
        import creep_run as cr
        env = cr.EnvMaker(spec["speeds"], 0.0)(cfg, shaped=False, render_mode=render)
    else:
        env = lr.make_env(cfg, shaped=False, render_mode=render)
    c = env.unwrapped.config
    c["duration"] = float(spec["duration"])
    if render:
        c["offscreen_rendering"] = True
    tr = float(spec["traffic"])
    if tr != 1.0:
        c["spawn_probability"] = min(1.0, float(c["spawn_probability"]) * tr)
        c["initial_vehicle_count"] = int(round(int(c.get("initial_vehicle_count", 10)) * tr))
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import DQN
    model = DQN.load(spec["model"], device="cpu")
    judge = watch.Shield(model, env)                    # only its safety geometry is used, it never changes actions
    fast = env.unwrapped.action_type.actions_indexes["FASTER"]
    names = {v: k for k, v in env.unwrapped.action_type.actions_indexes.items()}
    cap = int(float(spec["duration"]) * lr.FREQ) + 10
    rows = []
    for seed in spec["seeds"]:
        try:
            obs, _ = env.reset(seed=seed)
            frames = [env.render()] if render else None
            log, done, term, steps = [], False, False, 0
            while not done and steps < cap:
                a, _ = model.predict(obs, deterministic=True)
                a = int(a)
                u = env.unwrapped
                ego = u.controlled_vehicles[0]
                others = [v for v in u.road.vehicles if v is not ego]
                P = np.array([v.position for v in others]).reshape(-1, 2)
                V = np.array([v.velocity for v in others]).reshape(-1, 2)
                go_safe = judge.safe(ego.position, ego.heading, judge._speeds(ego)[fast], P, V)
                blocked = False
                for v in others:                          # a (nearly) stopped car right in front, same lane
                    lon, lat = frame(ego, v)
                    if 0 < lon < 15 and abs(lat) < 2.0 and np.linalg.norm(v.velocity) < 1.0:
                        blocked = True
                        break
                log.append((float(ego.speed), go_safe, blocked))
                obs, _, term, trunc, _ = env.step(a)
                steps += 1
                done = term or trunc
                if render:
                    e2 = env.unwrapped.controlled_vehicles[0]
                    import record_all as ra
                    frames.append(ra.annotate(env.render(), [(f"t {env.unwrapped.time:4.1f} s  speed {e2.speed:4.1f} m/s  {names[a]}", (255, 255, 255))]))
            u = env.unwrapped
            ego = u.controlled_vehicles[0]
            o = lr.outcome(env, term) if done else "timeout"
            det = {}
            if o == "crash":
                hit = [v for v in u.road.vehicles if v is not ego and getattr(v, "crashed", False)]
                if not hit:
                    hit = [v for v in u.road.vehicles if v is not ego]
                v = min(hit, key=lambda v: np.linalg.norm(np.asarray(v.position) - np.asarray(ego.position)))
                lon, lat = frame(ego, v)
                sp = log[-1][0] if log else float(ego.speed)
                if abs(lat) < 2.5 and lon > 1.0:
                    cat = "rear_end"
                elif abs(lat) < 2.5 and lon < -1.0:
                    cat = "hit_from_behind"
                elif sp < 0.5:
                    cat = "side_while_stopped"
                else:
                    cat = "side_not_yield"
                det = {"ego_speed": round(sp, 1), "other_speed": round(float(np.linalg.norm(v.velocity)), 1),
                       "other_ahead_m": round(lon, 1), "other_side_m": round(lat, 1), "where": location(ego)}
            elif o == "timeout":
                st = [x for x in log if x[0] < 0.5]
                stopped_s = len(st) / lr.FREQ
                if stopped_s < 1.0:
                    cat = "too_slow"
                else:
                    f_safe = sum(x[1] for x in st) / len(st)
                    f_block = sum(x[2] for x in st) / len(st)
                    cat = "blocked_ahead" if f_block >= 0.5 else "frozen_clear" if f_safe >= 0.5 else "waiting_cross"
                    det = {"stopped_s": round(stopped_s, 1), "safe_to_go_pct": round(100 * f_safe), "blocked_pct": round(100 * f_block)}
                det["where"] = location(ego)
            else:
                b = spec["blind"].get(str(seed))
                cat = "arrived" if b is None else "arrived_free" if b == "arrived" else "arrived_earned"
                det = {"min_speed": round(min(x[0] for x in log), 1) if log else 0.0}
            row = {"seed": seed, "outcome": o, "category": cat, "fault": FAULT[cat], "time_s": round(float(u.time), 1), **det}
            if render:
                d = Path(spec["out_dir"]) / cat
                d.mkdir(parents=True, exist_ok=True)
                import watch as w
                p = w.save_video(frames, d / f"seed_{seed}")
                row["file"] = str(p.relative_to(Path(spec["out_dir"]))) if p else ""
            rows.append(row)
        except Exception as e:
            rows.append({"seed": seed, "outcome": "error", "category": "error", "fault": "-", "time_s": 0, "note": f"{type(e).__name__}: {e}"})
    Path(spec["result"]).write_text(json.dumps(rows))


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "worker"])
    ap.add_argument("--only", default="none", help="agent: none | ttc | prog | both")
    ap.add_argument("--folder", default="runs_long")
    ap.add_argument("--ckpt", default="eval_127M.zip", help="checkpoint file in the agent's ckpt folder")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--first-seed", type=int, default=10_000)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--traffic", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--spec", default="")
    args = ap.parse_args()
    if args.cmd == "worker":
        return worker(args.spec)

    import formal_test as ft
    import record_all as ra
    pols = [p for p in ft.discover(Path(".")) if p["model"] and p["label"].startswith(args.folder) and p["name"].lower() == args.only.lower()]
    if not pols:
        sys.exit(f"agent '{args.only}' not found in {args.folder}")
    p = pols[0]
    m = Path(p["model"]).parent / args.ckpt
    if not m.exists():
        sys.exit(f"checkpoint not found: {m}")
    blind = {str(k): v for k, v in ra.formal_outcomes("blind", False, args.duration, args.traffic).items()}
    if not blind:
        print("note: no always-go results for this time limit/traffic in formal_test/, so arrivals are not split into free/earned")
    name = args.only + (f"_traffic{args.traffic:g}" if args.traffic != 1.0 else "")
    out = OUT / name
    (OUT / "_specs").mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    jobs = []
    for i in range(0, len(seeds), args.block):
        blk = seeds[i:i + args.block]
        jid = f"{name}__{blk[0]}_{blk[-1]}"
        jobs.append({"id": jid, "model": str(m), "speeds": p["speeds"], "duration": args.duration, "traffic": args.traffic,
                     "video": not args.no_video, "seeds": blk, "blind": blind, "out_dir": str(out),
                     "result": str(OUT / "_specs" / f"{jid}.result.json")})
    print(f"{args.only} ({m.name}), {args.episodes} episodes, {args.duration:g} s limit, traffic x{args.traffic:g}, "
          f"{'with' if not args.no_video else 'no'} videos, {args.workers} at a time", flush=True)
    todo, running, t0, last, done = list(jobs), [], time.time(), 0, 0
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
            if pr.poll() is not None:
                running.remove((j, pr))
                done += 1
                if not Path(j["result"]).exists():
                    print(f"  block {j['id']} FAILED: see {OUT / '_specs' / (j['id'] + '.log')}", flush=True)
        if time.time() - last > 30:
            print(f"  [{time.strftime('%H:%M')}] {done}/{len(jobs)} blocks", flush=True)
            last = time.time()
    rows = []
    for j in jobs:
        if Path(j["result"]).exists():
            rows += json.loads(Path(j["result"]).read_text())
    rows.sort(key=lambda r: r["seed"])
    out.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out / "diagnosis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    cnt = Counter(r["category"] for r in rows)
    print(f"\n{args.only}: {n} episodes, {args.duration:g} s limit, traffic x{args.traffic:g}")
    print(f"{'outcome':<9}{'category':<20}{'fault':<11}{'episodes':>9}{'%':>7}")
    for o, cats in CATS.items():
        for c_ in cats:
            if cnt[c_]:
                print(f"{o:<9}{c_:<20}{FAULT[c_]:<11}{cnt[c_]:>9}{100 * cnt[c_] / n:>7.1f}")
    if cnt["error"]:
        print(f"{'error':<40}{cnt['error']:>9}")
    fl = Counter(FAULT.get(r["category"], "-") for r in rows if r["outcome"] in ("crash", "timeout"))
    print(f"\nfailures by fault: " + ", ".join(f"{k} {v}" for k, v in fl.most_common()))
    print(f"saved {out / 'diagnosis.csv'}" + ("" if args.no_video else f" and the videos in {out}\\<category>\\") + f"  ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
