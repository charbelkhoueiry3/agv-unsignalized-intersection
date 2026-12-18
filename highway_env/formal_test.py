"""
formal_test.py - the formal test: every trained model on the SAME episodes, at several time limits, in parallel.

  python formal_test.py run                      # all models in runs_*, 500 episodes, time limits 13 / 20 / 30 s
  python formal_test.py run --shield             # the same with the rule-based shield on top (adds rows, keeps the old ones)
  python formal_test.py table                    # print the table again (also saved as formal_results.txt / .csv)
  python formal_test.py run --model runs_long\\none_f5_C15_s0\\ckpt\\eval_127M.zip --traffic 2   # denser traffic (blind driving is added)
  python formal_test.py run --model runs_long\\none_f5_C15_s0\\ckpt\\model_00027000000.zip    # one saved checkpoint only

Put it next to long_run.py, creep_run.py and watch.py. Stop the training runs first: it uses most of the CPU.
- Models: the last checkpoint of each run (ckpt/latest.zip), plus blind driving (always go).
- Episodes: seeds 10000, 10001, ... : identical traffic for every model and every time limit.
- Each block of episodes runs in its own process. If the simulator itself crashes, only that block is retried,
  then run episode by episode; an episode that keeps crashing the simulator is left out and counted.
- Re-running continues where it stopped (finished blocks are kept in formal_test/).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, csv, json, math, subprocess, sys, time
from pathlib import Path

OUT = Path("formal_test")
STD_SPEEDS = [0.0, 4.5, 9.0]


class Fixed:
    def __init__(self, a):
        self.a = a

    def predict(self, obs, deterministic=True):
        return self.a, None


# ----------------------------------------------------------------------------------------------
# worker: one block of episodes for one policy at one time limit
# ----------------------------------------------------------------------------------------------
def worker(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    import long_run as lr
    lr.apply_noreverse_fix()
    cfg = lr.Cfg("none", 15.0, 0)                      # reward settings do not matter here: only outcomes are counted
    if spec["speeds"] and [float(s) for s in spec["speeds"]] != STD_SPEEDS:
        import creep_run as cr
        env = cr.EnvMaker(spec["speeds"], 0.0)(cfg, shaped=False)
    else:
        env = lr.make_env(cfg, shaped=False)
    env.unwrapped.config["duration"] = float(spec["duration"])
    tr = float(spec.get("traffic", 1.0))
    if tr != 1.0:                                          # denser traffic: more cars at the start, more spawned
        c = env.unwrapped.config
        c["spawn_probability"] = min(1.0, float(c["spawn_probability"]) * tr)
        c["initial_vehicle_count"] = int(round(int(c.get("initial_vehicle_count", 10)) * tr))
    idx = env.unwrapped.action_type.actions_indexes
    steps_trained = 0
    if spec["model"]:
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import DQN
        pol = DQN.load(spec["model"], device="cpu")
        steps_trained = int(pol.num_timesteps)
    else:
        pol = Fixed(idx["IDLE"])
    if spec["shield"]:
        import watch
        pol = watch.Shield(pol, env, spec["rules"], **spec["shield_kw"])
    rows = []
    cap = int(float(spec["duration"]) * lr.FREQ) + 10
    for seed in spec["seeds"]:
        try:
            obs, _ = env.reset(seed=seed)
            done, term, steps = False, False, 0
            while not done and steps < cap:
                a, _ = pol.predict(obs, deterministic=True)
                obs, _, term, trunc, _ = env.step(int(a))
                done = term or trunc
                steps += 1
            o = lr.outcome(env, term) if done else "timeout"
            rows.append({"seed": seed, "outcome": o, "t": round(float(env.unwrapped.time), 2)})
        except Exception as e:                           # ordinary simulator error: note it and go on
            rows.append({"seed": seed, "outcome": "error", "t": 0.0, "msg": f"{type(e).__name__}: {e}"})
    res = {k: spec[k] for k in ("name", "label", "duration", "shield")}
    res.update(rows=rows, steps_trained=steps_trained)
    out = Path(spec["out"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)


# ----------------------------------------------------------------------------------------------
# master
# ----------------------------------------------------------------------------------------------
def discover(root):
    pols = [{"name": "blind (always go)", "label": "blind", "model": "", "speeds": None}]
    for folder in sorted(root.glob("runs_*")):
        if not folder.is_dir():
            continue
        st = json.loads((folder / "settings.json").read_text()) if (folder / "settings.json").exists() else {}
        for d in sorted(folder.iterdir()):
            m = d / "ckpt" / "latest.zip"
            if not m.exists():
                continue
            shaping = d.name.split("_")[0]
            speeds = [float(s) for s in st.get("speeds", STD_SPEEDS)]
            name = shaping + (" + creep" if speeds != STD_SPEEDS else "") + (" + timeout pen." if st.get("timeout_penalty", 0) else "")
            pols.append({"name": name, "label": f"{folder.name}/{d.name}", "model": str(m), "speeds": speeds})
    return pols


def run(args):
    root = Path(".")
    durations = [float(x) for x in args.durations.split(",") if x]
    if args.model:                                         # one specific checkpoint only
        m = Path(args.model)
        if not m.exists():
            sys.exit(f"model not found: {m}")
        agent = m.parent.parent.name if m.parent.name == "ckpt" else m.parent.name
        pols = [{"name": args.name or f"{agent.split('_')[0]} checkpoint", "label": f"ckpt/{agent}/{m.stem}", "model": str(m),
                 "speeds": [float(x) for x in args.speeds.split(",")] if args.speeds else None}]
        if args.traffic != 1.0:                            # always compare with blind driving in the same traffic
            pols.insert(0, {"name": "blind (always go)", "label": "blind", "model": "", "speeds": None})
    else:
        pols = discover(root)
        if len(pols) == 1:
            sys.exit("no trained models found (runs_*/<agent>/ckpt/latest.zip)")
    tag = ("shield" if args.shield else "plain") + (f"_traffic{args.traffic:g}" if args.traffic != 1.0 else "")
    for p in pols:
        if args.traffic != 1.0:
            p["name"] = f"{p['name']} [traffic x{args.traffic:g}]"
    kw = dict(horizon=args.horizon, headway=args.headway, d0=args.d0, creep_after=max(int(round(args.creep_s * 5)), 1))
    (OUT / "blocks").mkdir(parents=True, exist_ok=True)
    (OUT / "specs").mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    jobs = []
    for p in pols:
        for d in durations:
            for i in range(0, len(seeds), args.block):
                blk = seeds[i:i + args.block]
                jid = f"{tag}__{p['label'].replace('/', '__')}__d{d:g}__{blk[0]}_{blk[-1]}"
                jobs.append({"id": jid, "name": p["name"], "label": p["label"], "model": p["model"], "speeds": p["speeds"],
                             "traffic": args.traffic, "duration": d, "shield": bool(args.shield), "rules": [x for x in args.rules.split(",") if x],
                             "shield_kw": kw, "seeds": blk, "out": str(OUT / "blocks" / f"{jid}.json"), "tries": 0})
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    if todo:                                               # pre-flight: one episode, errors shown, before starting everything
        pf = dict(todo[0], id="preflight", seeds=todo[0]["seeds"][:1], out=str(OUT / "preflight.json"))
        Path(pf["out"]).unlink(missing_ok=True)
        sp = OUT / "specs" / "preflight.json"
        sp.write_text(json.dumps(pf))
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "worker", "--spec", str(sp)], capture_output=True, text=True)
        if not Path(pf["out"]).exists():
            sys.exit("the test episode failed, nothing was started. Error:\n" + (r.stderr or r.stdout)[-3000:])
    print(f"{len(pols)} policies x {len(durations)} time limits x {args.episodes} episodes"
          f"{' with shield' if args.shield else ''}: {len(jobs)} blocks, {len(todo)} to run, {args.workers} at a time", flush=True)
    running, done, lost, t0, last = [], 0, 0, time.time(), 0.0
    total = len(todo)
    while todo or running:
        while todo and len(running) < args.workers:
            j = todo.pop(0)
            sp = OUT / "specs" / f"{j['id']}.json"
            sp.write_text(json.dumps(j))
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "worker", "--spec", str(sp)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running.append((j, p))
        time.sleep(0.5)
        for j, p in list(running):
            if p.poll() is None:
                continue
            running.remove((j, p))
            if Path(j["out"]).exists():
                done += 1
                continue
            j["tries"] += 1                                # the process died (simulator crash) without a result
            if j["tries"] < 2:
                todo.append(j)
            elif len(j["seeds"]) > 1:                      # run this block episode by episode
                for s in j["seeds"]:
                    k = dict(j, id=f"{j['id']}__s{s}", seeds=[s], tries=0)
                    k["out"] = str(OUT / "blocks" / f"{k['id']}.json")
                    if not Path(k["out"]).exists():
                        todo.append(k)
                        total += 1
                done += 1
            else:                                          # this single episode keeps crashing the simulator
                res = {k: j[k] for k in ("name", "label", "duration", "shield")}
                res.update(rows=[{"seed": j["seeds"][0], "outcome": "simcrash", "t": 0.0}], steps_trained=0)
                Path(j["out"]).write_text(json.dumps(res))
                done += 1
                lost += 1
        if time.time() - last > 30:
            el = time.time() - t0
            eta = el / done * (total - done) / 60 if done else float("nan")
            print(f"  [{time.strftime('%H:%M')}] {done}/{total} blocks, about {eta:.0f} min left"
                  + (f", {lost} episodes left out" if lost else ""), flush=True)
            last = time.time()
    print(f"finished in {(time.time() - t0) / 60:.0f} min\n")
    table(args, only={(j["label"], j["name"], bool(j["shield"]), float(j["duration"])) for j in jobs})


def table(args, only=None):
    acc = {}
    for f in sorted((OUT / "blocks").glob("*.json")):
        r = json.loads(f.read_text())
        key = (r["label"], r["name"], bool(r["shield"]), float(r["duration"]))
        a = acc.setdefault(key, {"crash": 0, "arrived": 0, "timeout": 0, "error": 0, "simcrash": 0, "steps": 0, "seeds": set()})
        for row in r["rows"]:
            if row["seed"] in a["seeds"]:
                continue                                   # a seed is counted once (block + single-episode reruns)
            a["seeds"].add(row["seed"])
            a[row["outcome"]] += 1
        a["steps"] = max(a["steps"], r.get("steps_trained", 0))
    if not acc:
        sys.exit("no results yet: run  python formal_test.py run")
    lines = [f"{'policy':<34}{'run folder':<32}{'steps[M]':>9}{'limit':>7}{'episodes':>9}{'crash%':>8}{'arrived%':>10}{'timeout%':>10}{'+-':>5}{'left out':>9}"]
    rows = []
    if only is None and not getattr(args, "all", False):
        only = None                                        # "table" with no filter: everything (as before)
    order = sorted((k for k in acc if only is None or k in only), key=lambda k: (k[0] != "blind", k[0], k[2], k[3]))
    prev = None
    for key in order:
        label, name, sh, d = key
        a = acc[key]
        n = a["crash"] + a["arrived"] + a["timeout"]
        if n == 0:
            continue
        c, ar, to = (100 * a[k] / n for k in ("crash", "arrived", "timeout"))
        pm = 196 * math.sqrt(max(c / 100 * (1 - c / 100), 1e-9) / n)
        nm = name + (" + SHIELD" if sh else "")
        if prev is not None and prev != (label, sh):
            lines.append("")
        prev = (label, sh)
        lines.append(f"{nm:<34}{label:<32}{a['steps'] / 1e6:>9.1f}{d:>6g}s{n:>9}{c:>8.1f}{ar:>10.1f}{to:>10.1f}{pm:>5.1f}{a['error'] + a['simcrash']:>9}")
        rows.append({"policy": nm, "run": label, "steps_M": round(a["steps"] / 1e6, 1), "limit_s": d, "episodes": n, "crash_pct": round(c, 1),
                     "arrived_pct": round(ar, 1), "timeout_pct": round(to, 1), "ci95_crash": round(pm, 1), "left_out": a["error"] + a["simcrash"]})
    lines.append("")
    lines.append("+- = 95% margin on the crash %. 'left out' = episodes where the simulator itself failed.")
    text = "\n".join(lines)
    print(text)
    Path("formal_results.txt").write_text(text, encoding="utf-8")
    with open("formal_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nsaved formal_results.txt and formal_results.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table", "worker"])
    ap.add_argument("--durations", default="13,20,30", help="time limits to test [s]")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--first-seed", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=20, help="processes at a time")
    ap.add_argument("--block", type=int, default=50, help="episodes per process")
    ap.add_argument("--shield", action="store_true")
    ap.add_argument("--rules", default="follow,cross,creep")
    ap.add_argument("--horizon", type=float, default=2.5)
    ap.add_argument("--headway", type=float, default=1.0)
    ap.add_argument("--d0", type=float, default=6.0)
    ap.add_argument("--creep-s", type=float, default=2.0)
    ap.add_argument("--spec", default="")
    ap.add_argument("--model", default="", help="test only this checkpoint file (.zip)")
    ap.add_argument("--all", action="store_true", help="table: show every result ever run")
    ap.add_argument("--traffic", type=float, default=1.0, help="traffic multiplier: 2 = twice the cars (start count and spawn rate)")
    ap.add_argument("--name", default="", help="row name for --model")
    ap.add_argument("--speeds", default="", help="for --model: speed levels if not 0,4.5,9 (e.g. 0,2,4.5,9)")
    args = ap.parse_args()
    if args.cmd == "worker":
        worker(args.spec)
    elif args.cmd == "run":
        run(args)
    else:
        table(args)


if __name__ == "__main__":
    main()
