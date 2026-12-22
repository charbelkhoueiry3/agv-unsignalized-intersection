"""Deterministic baseline in SUMO: gap acceptance, inspired by the yield rule of Boss (Urmson et al., 2008).
No training, no neural network. Uses the same environment as the RL agents (SumoIntersection in sumo_run.py).

  python gap_rule.py settings                     print every setting (runs nothing)
  python gap_rule.py watch light                  watch 5 episodes live, with each decision explained
  python gap_rule.py watch normal --seed 30010 --n 1 --speed 0.5
  python gap_rule.py test                         formal test: 200 episodes per traffic level
  python gap_rule.py sweep                        safety margins 1, 0, -1, -2, -3 s (100 other episodes each)
  python gap_rule.py tune                         try many settings on other episodes and print the best one
Options for watch / test / sweep:  --margin 0 (safety margin, s; not for sweep)   --limit 60 (time limit, s)   --hold 0.5 (gap must stay open, s)
  --junction empty     wait while any car is inside the junction (default, original rule)
  --junction predict   wait only if a car is predicted to come within --clear metres of the ego
"""
import argparse, csv, math, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import numpy as np
import sumo_run as S

# ------------------------------------------------------------ settings you can change
T_DELAY = 0.5        # s    reaction delay                       (my choice)
T_SPACING = 1.0      # s    safety margin                        (Boss paper)
HOLD = 1.0           # s    the gap must stay open this long     (Boss paper)
CROSS = 18.0         # m    path through the junction + ego length (left turn 14.3 m + car 4.5 m, rounded)
VMAX, ACC = 9.0, 3.0 # m/s, m/s^2   ego top speed and acceleration
DECIDE_AT = 20.0     # m    the ego may commit once it is this close to the line   (my choice)
CLEAR = 2.5          # m    predicted distance between car centre lines that counts as a conflict (lanes are 3.2 m apart)
DENS = {"light": 0.75, "normal": 1.25, "dense": 2.0}     # traffic factor, same as the RL test
SEEDS = range(30000, 30200)                              # same 200 episodes as the RL test


# ------------------------------------------------------------ the algorithm
def t_cross(d, v):
    """Time to drive d metres from speed v: accelerate at ACC up to VMAX, then constant speed."""
    ta = max(0.0, (VMAX - v) / ACC)
    da = v * ta + 0.5 * ACC * ta * ta
    if da >= d:
        return (-v + math.sqrt(v * v + 2 * ACC * d)) / ACC
    return ta + (d - da) / VMAX


def polyline(T):
    """Ego path: approach road, left turn, exit road. Returns distance along the path, x, y."""
    pts = []
    for lane in ("sC_0", ":C_8_0", "Cw_0"):
        pts += [q for q in T.lane.getShape(lane) if not pts or q != pts[-1]]
    pts = np.array(pts, float)
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    return d, pts[:, 0], pts[:, 1]


def closest(env, path, pos, v, d_end, dt=0.2):
    """If the ego goes now and every other car keeps its speed and direction, how close does any car get (m)?"""
    T, e = env.T, env.ego
    ta = max(0.0, (VMAX - v) / ACC)
    t = np.arange(0.0, t_cross(d_end, v) + dt, dt)
    s = np.where(t < ta, v * t + 0.5 * ACC * t * t, v * ta + 0.5 * ACC * ta * ta + VMAX * (t - ta))
    es = pos + s[:, None] - np.array([0.0, 2.25, 4.5])                  # front, middle, rear of the ego
    ex, ey = np.interp(es, path[0], path[1]), np.interp(es, path[0], path[2])
    x0, y0 = T.vehicle.getPosition(e)
    best = math.inf
    for o in T.vehicle.getIDList():
        if o == e:
            continue
        x, y = T.vehicle.getPosition(o)
        if math.hypot(x - x0, y - y0) > S.RADIUS:
            continue
        a = math.radians(T.vehicle.getAngle(o)); ux, uy = math.sin(a), math.cos(a)
        L = T.vehicle.getLength(o)
        back = np.linspace(0.0, L, max(2, int(math.ceil(L / 1.5)) + 1))  # points from front to rear
        f = T.vehicle.getSpeed(o) * t[:, None] - back
        d = np.hypot(ex[:, :, None] - (x + ux * f)[:, None, :], ey[:, :, None] - (y + uy * f)[:, None, :])
        best = min(best, float(d.min()))
    return best


class GapRule:
    """Called every 0.2 s. Returns an action index into SPEEDS = [0, 2, 4.5, 6.75, 9] m/s."""
    def __init__(self, margin=T_SPACING, hold=HOLD, junction="empty", clear=CLEAR):
        self.junction, self.clear, self.path = junction, clear, None
        self.hold = hold     # how long the gap must stay open (s); 0 = go at the first open moment
        self.margin = margin # safety margin (s); negative = accepts a gap shorter than the time it needs
        self.open = 0.0      # how long the gap has been open (s)
        self.go = False      # once True, the ego is committed and crosses
        self.why = ""        # explanation, used by `watch`

    def act(self, env):
        T, e = env.T, env.ego
        road, v = T.vehicle.getRoadID(e), T.vehicle.getSpeed(e)

        # A. already in the junction or leaving it: drive, but do not hit the car ahead
        if road != "sC":
            lead = T.vehicle.getLeader(e, 30)
            if lead and lead[0] and lead[1] < 2 + 4.5 * v / 4.47:      # one car length per 10 mph (Boss) + 2 m
                self.why = "crossing, following the car ahead"
                vl = T.vehicle.getSpeed(lead[0])
                return max(i for i, s in enumerate(S.SPEEDS) if s <= vl + 1e-6)
            self.why = "crossing"
            return 4

        # B. on the approach road
        dj = T.lane.getLength(T.vehicle.getLaneID(e)) - T.vehicle.getLanePosition(e)   # distance to the line
        if self.go:
            self.why = "GO (committed)"
            return 4
        need = t_cross(dj + CROSS, v) + T_DELAY + self.margin           # time the ego needs
        ex, ey = T.vehicle.getPosition(e)
        ok, inside, first = True, 0, math.inf
        for o in T.vehicle.getIDList():
            if o == e:
                continue
            x, y = T.vehicle.getPosition(o)
            if math.hypot(x - ex, y - ey) > S.RADIUS:                   # same sensor range as the RL agents
                continue
            r = T.vehicle.getRoadID(o)
            if r.startswith(":"):                                       # a car is inside the junction
                inside += 1
                if self.junction == "empty":
                    ok = False
            elif r in ("nC", "eC", "wC"):                               # a car is approaching from another road
                d = T.lane.getLength(T.vehicle.getLaneID(o)) - T.vehicle.getLanePosition(o)
                s = T.vehicle.getSpeed(o)
                if s > 0.1:
                    first = min(first, d / s)                           # its arrival time
                    if d / s <= need:
                        ok = False
        near = ""
        if self.junction == "predict":
            if self.path is None:
                self.path = polyline(T)
            c = closest(env, self.path, T.vehicle.getLanePosition(e), v, dj + CROSS + 4.0)
            ok = ok and c >= self.clear
            near = f" | closest car {min(c, 99):4.1f} m"
        self.open = self.open + S.DT if ok else 0.0
        arr = "none" if first == math.inf else f"{first:4.1f} s"
        self.why = (f"line in {dj:4.1f} m | need {need:4.1f} s | next car {arr} | in junction {inside}{near} | "
                    f"gap open {self.open:.1f}/{self.hold:.1f} s")
        if ok and self.open >= self.hold - 1e-6 and dj < DECIDE_AT:
            self.go = True
            self.why += " -> GO"
            return 4
        if dj > 20:
            return 4                          # far away: 9 m/s
        return 2 if dj > 6 else 1 if dj > 2 else 0     # slow (4.5), creep (2), stop at the line


# ------------------------------------------------------------ run modes
def episode(env, seed, show=False, **rule_settings):
    env.reset(seed=seed)
    rule, last, done = GapRule(**rule_settings), None, False
    while not done:
        a = rule.act(env)
        if show and (a != last or round(env.t / S.DT) % 5 == 0):
            print(f"  {env.t:5.1f} s  speed target {S.SPEEDS[a]:4.2f} m/s | {rule.why}")
        last = a
        _, _, te, tr, info = env.step(a)
        done = te or tr
    return info["outcome"], round(env.t, 1), rule.go


def watch(level, seed, n, speed, limit, cfg):
    S.DURATION = limit
    env = S.SumoIntersection(DENS[level], 0, gui=True)
    base = env._args
    env._args = lambda sd: base(sd) + ["--start", "--delay", "0", "--window-size", "1000,850"]
    env_start = env._start

    def start(sd):                           # after the 30 s traffic warm-up: set the camera
        if env.started:
            env.T.simulationStep = env._fast
        env_start(sd)
        T = env.T
        v = T.gui.getIDList()[0]
        T.gui.setSchema(v, "real world")
        x, y = T.junction.getPosition("C")
        T.gui.setOffset(v, x, y); T.gui.setZoom(v, 230)
        env._fast = T.simulationStep

        def paced(*a):                       # play at real time x speed
            r = env._fast(*a); time.sleep(S.STEP / speed); return r
        T.simulationStep = paced
    env._start = start
    print("Red car = ego. Traffic warms up for 30 s of simulation first, then the ego appears.")
    for sd in range(seed, seed + n):
        print(f"\nEpisode {sd} ({level} traffic)")
        out, t, went = episode(env, sd, True, **cfg)
        print(f"  RESULT: {out} at {t} s" + ("" if went else "  (never found a safe gap)"))
    input("\nPress Enter to close ")
    env.close()


def name(c):
    return f"margin {c['margin']:g} s, hold {c['hold']:g} s, {c['junction']}" + (f" {c['clear']:g} m" if c["junction"] == "predict" else "")


def job(arg):
    level, cfg, limit, seeds = arg
    S.DURATION = limit
    # the network and traffic files are written once, in run(); workers only read them
    S.build_network = lambda d=1.0: (S.NET_DIR / "cross.net.xml", S.NET_DIR / f"cross_d{d:g}.rou.xml")
    env = S.SumoIntersection(DENS[level], 0)
    rows = [(level, cfg["margin"], sd, *episode(env, sd, False, **cfg)) for sd in seeds]
    env.close()
    return rows


def run(cfgs, limit, seeds, out):
    import os
    from multiprocessing import Pool
    t0 = time.time()
    for d in DENS.values():
        S.build_network(d)
    jobs = [(lv, c, limit, seeds) for c in cfgs for lv in DENS]
    with Pool(max(3, min(8, (os.cpu_count() or 4) // 2))) as p:
        res = p.map(job, jobs, chunksize=1)
    with open(HERE / out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["margin_s", "hold_s", "junction", "clear_m", "traffic", "seed", "outcome", "time_s", "found_gap"])
        for (lv, c, _, _), rows in zip(jobs, res):
            w.writerows([c["margin"], c["hold"], c["junction"], c["clear"], lv, *r[2:]] for r in rows)
    print(f"{len(seeds)} episodes per traffic level, time limit {limit:g} s. Each cell: crash / arrived / timeout %")
    print(f"{'rule':42s}" + "".join(f"{h:>20s}" for h in (*DENS, "average")) + f"{'score':>8s}")
    scores = []
    for k, c in enumerate(cfgs):
        ps = [[100 * sum(r[3] == o for r in rows) / len(rows) for o in ("crash", "arrived", "timeout")] for rows in res[3 * k:3 * k + 3]]
        ps.append([sum(q) / 3 for q in zip(*ps)])
        scores.append((5 * ps[3][1] - 15 * ps[3][0]) / 100)               # same weights as the RL reward: +5 arrival, -15 crash
        print(f"{name(c):42s}" + "".join(f"{' / '.join(f'{x:.1f}' for x in q):>20s}" for q in ps) + f"{scores[-1]:8.2f}")
    print(f"score = 5 x arrived - 15 x crash (per episode), the RL reward weights\nEvery episode: {out}   ({time.time() - t0:.0f} s)")
    return scores


def tune():
    mk = lambda m, h, j, c=CLEAR: dict(margin=m, hold=h, junction=j, clear=c)
    cfgs = [mk(m, h, "empty") for m in (1.0, -2.0, -4.0, -6.0) for h in (1.0, 0.0)]
    cfgs += [mk(m, h, "predict", c) for m in (1.0, -1.0, -6.0) for h in (1.0, 0.0) for c in (2.0, 2.5, 3.0)]
    sc = run(cfgs, 30.0, range(40000, 40100), "gap_rule_tune.csv")
    for j in ("empty", "predict"):
        k = max((i for i, c in enumerate(cfgs) if c["junction"] == j), key=lambda i: sc[i]); b = cfgs[k]
        print(f"\nBest '{j}' rule: {name(b)} (score {sc[k]:.2f}). Final test:\n  venv\\Scripts\\python gap_rule.py test "
              f"\"--margin={b['margin']:g}\" \"--hold={b['hold']:g}\" --junction {j} --clear {b['clear']:g}")


def settings():
    print(f"""ENVIRONMENT (sumo_run.py, same as the RL agents)
  4 arms of {S.ARM:.0f} m, no traffic lights, east-west is the main road
  ego: from the south, turns left; starts about 55 m before the center; fixed path
  traffic: {S.FLOW_MAJOR} veh/s per main arm, {S.FLOW_MINOR} per minor (north) arm, times {DENS}
  mix: car 70%, motorcycle 15%, truck 10%, bus 5%; at junctions, SUMO's ignore-right-of-way
       probability is 0.1 for cars and 0.2 for motorcycles
  no traffic behind the ego
  decision every {S.DT:.1f} s, time limit {S.DURATION:.0f} s, sensor radius {S.RADIUS:.0f} m, speeds {S.SPEEDS} m/s
  arrived = {S.GOAL:.0f} m into the exit road; crash = any collision of the ego; else timeout
ALGORITHM (gap_rule.py)
  T_required = T_cross + T_delay ({T_DELAY} s) + T_spacing ({T_SPACING} s)
  T_arrival  = distance to the junction / speed, for each car on the 3 other roads
  GO if T_arrival > T_required for all cars, no car in the junction, for {HOLD} s, within {DECIDE_AT:.0f} m of the line
  otherwise: 4.5 m/s below 20 m, 2 m/s below 6 m, stop below 2 m
TEST
  seeds {SEEDS[0]}-{SEEDS[-1]}, {len(SEEDS)} episodes per traffic level, no training""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["settings", "watch", "test", "sweep", "tune"])
    ap.add_argument("level", nargs="?", default="light", choices=list(DENS))
    ap.add_argument("--seed", type=int, default=30000)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time, 2 = twice as fast")
    ap.add_argument("--margin", type=float, default=T_SPACING, help="safety margin (s)")
    ap.add_argument("--limit", type=float, default=30.0, help="episode time limit (s)")
    ap.add_argument("--hold", type=float, default=HOLD, help="time the gap must stay open (s)")
    ap.add_argument("--junction", choices=["empty", "predict"], default="empty")
    ap.add_argument("--clear", type=float, default=CLEAR, help="predict: conflict distance (m)")
    a = ap.parse_args()
    cfg = dict(margin=a.margin, hold=a.hold, junction=a.junction, clear=a.clear)
    h = "" if a.hold == HOLD else f"_hold{a.hold:g}"
    h += f"_predict{a.clear:g}" if a.junction == "predict" else ""
    tag = "" if (a.margin, a.limit, h) == (T_SPACING, 30.0, "") else f"_margin{a.margin:g}_limit{a.limit:g}{h}"
    if a.mode == "settings":
        settings()
    elif a.mode == "watch":
        watch(a.level, a.seed, a.n, a.speed, a.limit, cfg)
    elif a.mode == "test":
        run([cfg], a.limit, SEEDS, f"gap_rule_episodes{tag}.csv")
    elif a.mode == "tune":
        tune()
    else:
        run([dict(cfg, margin=m) for m in (1.0, 0.0, -1.0, -2.0, -3.0)], a.limit, range(40000, 40100), f"gap_rule_sweep_limit{a.limit:g}{h}.csv")
