"""SUMO unsignalized intersection: DQN (Double + Dueling) and PPO.

  python sumo_run.py check                          build the network, test baselines and speed (~2 min)
  python sumo_run.py run --algo dqn --until "2026-12-18 08:00"
  python sumo_run.py run --algo ppo --until "2026-12-18 08:00"
  python sumo_run.py status                         training progress of both agents

Rerunning the same `run` command resumes from the last checkpoint (saved every 30 min).
Output: runs_sumo/<algo>/{progress.csv, agent.log, ckpt/}; progress is mirrored to X:\\vip_runs\\sumo.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, csv, math, shutil, subprocess, sys, time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

ROOT = Path(__file__).resolve().parent
NET_DIR = ROOT / "sumo_net"
RUNS = ROOT / "runs_sumo"
DRIVE = Path(r"X:\vip_runs\sumo")

# ---------------------------------------------------------------- settings
ARM = 100.0                 # road length per arm (m)
STEP = 0.1                  # SUMO step (s)
SUBSTEPS = 2                # SUMO steps per decision -> 5 Hz
DT = STEP * SUBSTEPS
DURATION = 30.0             # episode limit (s)
SPEEDS = [0.0, 2.0, 4.5, 6.75, 9.0]   # target speeds (m/s): stop, creep, slow, medium, fast
N_OBS = 15                  # observed vehicles
RADIUS = 70.0               # observation radius (m)
FEAT = 8                    # per vehicle: present, dx, dy, dvx, dvy, cos, sin, length
EGO_FEAT = 5
EGO_START = 45.0            # ego starts 55 m before the junction
GOAL = 25.0                 # arrived = 25 m into the exit road
R_ARRIVE, R_CRASH, R_WAIT, R_SPEED = 5.0, -15.0, -0.1, 0.1   # per event / per second
NEAR_TTC, NEAR_GAP, HARD_BRAKE = 1.5, 2.5, -4.5   # near-miss: predicted gap < 2.5 m within 1.5 s; hard braking < -4.5 m/s^2
FLOW_MAJOR, FLOW_MINOR = 0.20, 0.10   # vehicles per second per arm at density 1
CRASH_LIMIT, LAM_LR, LAM_MAX = 0.05, 0.5, 50.0   # safe RL: target crash rate, multiplier step, cap


# ---------------------------------------------------------------- network
def sumo_bin(name):
    import sumo
    exe = name + (".exe" if os.name == "nt" else "")
    return str(Path(sumo.SUMO_HOME) / "bin" / exe)


def build_network(density=1.0):
    """4-arm priority junction: east-west is the main road, ego comes from the south and turns left."""
    NET_DIR.mkdir(exist_ok=True)
    net = NET_DIR / "cross.net.xml"
    (NET_DIR / "cross.nod.xml").write_text(
        '<nodes>\n'
        '  <node id="C" x="0" y="0" type="priority"/>\n'
        f'  <node id="N" x="0" y="{ARM}"/>\n  <node id="S" x="0" y="-{ARM}"/>\n'
        f'  <node id="E" x="{ARM}" y="0"/>\n  <node id="W" x="-{ARM}" y="0"/>\n'
        '</nodes>\n')
    edges = []
    for a in "NSEW":
        pr = 2 if a in "EW" else 1
        edges.append(f'  <edge id="{a.lower()}C" from="{a}" to="C" numLanes="1" speed="13.9" priority="{pr}"/>')
        edges.append(f'  <edge id="C{a.lower()}" from="C" to="{a}" numLanes="1" speed="13.9" priority="{pr}"/>')
    (NET_DIR / "cross.edg.xml").write_text("<edges>\n" + "\n".join(edges) + "\n</edges>\n")
    if not net.exists():
        subprocess.run([sumo_bin("netconvert"), "-n", str(NET_DIR / "cross.nod.xml"),
                        "-e", str(NET_DIR / "cross.edg.xml"), "-o", str(net),
                        "--no-turnarounds", "true", "--junctions.internal-link-detail", "20",
                        "--no-warnings", "true"], check=True)
    # mixed traffic: cars, trucks, motorcycles, buses; some drivers ignore right of way (informal)
    vtypes = (
        '  <vTypeDistribution id="mix">\n'
        '    <vType id="car" vClass="passenger" length="4.5" accel="2.6" decel="4.5" sigma="0.5" '
        'speedDev="0.15" jmIgnoreFoeProb="0.1" jmIgnoreFoeSpeed="5" impatience="0.5" probability="0.70"/>\n'
        '    <vType id="moto" vClass="motorcycle" length="2.2" accel="4" decel="6" sigma="0.6" '
        'speedDev="0.2" jmIgnoreFoeProb="0.2" jmIgnoreFoeSpeed="6" impatience="0.8" probability="0.15"/>\n'
        '    <vType id="truck" vClass="truck" length="10" accel="1.2" decel="4" sigma="0.4" '
        'speedDev="0.1" probability="0.10"/>\n'
        '    <vType id="bus" vClass="bus" length="12" accel="1.0" decel="4" sigma="0.3" probability="0.05"/>\n'
        '  </vTypeDistribution>\n'
        '  <vType id="ego" vClass="passenger" length="4.5" width="1.8" accel="3" decel="6" '
        'emergencyDecel="9" maxSpeed="10" sigma="0" color="1,0,0"/>\n'
        '  <route id="ego_r" edges="sC Cw"/>\n')
    flows = []
    turns = {"n": "swe", "e": "wns", "w": "ens"}   # no traffic behind the ego (south arm)
    for a, outs in turns.items():
        p = (FLOW_MAJOR if a in "ew" else FLOW_MINOR) * density / len(outs)
        for o in outs:
            flows.append(f'  <flow id="f_{a}{o}" type="mix" begin="0" end="1e9" probability="{p:.5f}" '
                         f'from="{a}C" to="C{o}" departSpeed="max" departLane="best"/>')
    rou = NET_DIR / f"cross_d{density:g}.rou.xml"
    rou.write_text("<routes>\n" + vtypes + "\n".join(flows) + "\n</routes>\n")
    return net, rou


# ---------------------------------------------------------------- environment
class SumoIntersection(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, density=1.0, seed=0, warmup=30.0, gui=False, courtesy=0.0):
        super().__init__()
        self.net, self.rou = build_network(density)
        self.base_seed, self.warmup, self.gui = seed, warmup, gui
        self.courtesy = courtesy   # penalty per second while the ego forces another car to brake hard (0 = off)
        self.action_space = spaces.Discrete(len(SPEEDS))
        self.observation_space = spaces.Box(-1.5, 1.5, (N_OBS * FEAT + EGO_FEAT,), np.float32)
        self.t = None
        self.started = False
        self.ego_n = 0
        self.lam = 0.0          # Lagrange multiplier: extra crash cost (safe RL agent only)

    # -- simulator
    def _args(self, seed):
        return ["-n", str(self.net), "-r", str(self.rou), "--step-length", str(STEP),
                "--collision.action", "remove", "--collision.check-junctions", "true",
                "--collision.mingap-factor", "0", "--time-to-teleport", "60",
                "--no-step-log", "true", "--no-warnings", "true", "--seed", str(seed),
                "--max-depart-delay", "3"]   # drop cars that cannot enter (else a backlog slows SUMO)

    def _start(self, seed):
        if self.gui:
            import traci as T
        else:
            try:
                import libsumo as T
            except ImportError:
                import traci as T
        self.T = T
        if self.started:
            T.load(self._args(seed))
        else:
            T.start([sumo_bin("sumo-gui" if self.gui else "sumo")] + self._args(seed))
            self.started = True
        for _ in range(int(self.warmup / STEP)):
            T.simulationStep()

    def _insert_ego(self):
        T = self.T
        rng = self.np_random
        for _ in range(20):
            self.ego = f"ego{self.ego_n}"
            self.ego_n += 1
            T.vehicle.add(self.ego, "ego_r", typeID="ego", departPos=str(EGO_START + rng.uniform(-5, 5)),
                          departSpeed=str(rng.uniform(4, 8)), departLane="0")
            T.vehicle.setSpeedMode(self.ego, 38)   # respect accel/decel limits only: ego can crash
            T.vehicle.setLaneChangeMode(self.ego, 0)
            T.simulationStep()
            if self.ego in T.vehicle.getIDList():
                return
            try:
                T.vehicle.remove(self.ego)       # not inserted (start blocked): cancel and retry
            except Exception:
                pass
            for _ in range(10):
                T.simulationStep()
        raise RuntimeError("could not insert ego vehicle")

    # -- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.episodes = getattr(self, "episodes", 0) + 1
        if seed is not None or not self.started or self.episodes % 200 == 0:
            # fresh traffic on a fixed seed, at start, and every 200 episodes (clears jams)
            self._start(seed if seed is not None else self.base_seed + 7919 * self.episodes)
        elif self.ego in self.T.vehicle.getIDList():
            self.T.vehicle.remove(self.ego)
        self._insert_ego()
        self.t = 0.0
        return self._obs(), {}

    def step(self, action):
        T = self.T
        target = SPEEDS[int(action)]
        T.vehicle.setSpeed(self.ego, target)
        crashed = False
        for _ in range(SUBSTEPS):
            T.simulationStep()
            if self.ego in T.simulation.getCollidingVehiclesIDList():
                crashed = True
                break
        self.t += DT
        alive = self.ego in T.vehicle.getIDList()
        if not alive and not crashed:
            arrived = True                       # left the network at the end of its route
        else:
            arrived = alive and T.vehicle.getRoadID(self.ego) == "Cw" and T.vehicle.getLanePosition(self.ego) >= GOAL
        v = T.vehicle.getSpeed(self.ego) if alive else 0.0
        r = R_SPEED * DT * v / SPEEDS[-1] + (R_WAIT * DT if v < 0.5 else 0.0)
        term, outcome = False, None
        if crashed:
            r, term, outcome = r + R_CRASH - self.lam, True, "crash"
        elif arrived:
            r, term, outcome = r + R_ARRIVE, True, "arrived"
        trunc = not term and self.t >= DURATION - 1e-6
        if trunc:
            outcome = "timeout"
        near, forced = self._interaction() if alive else (False, False)
        if forced and self.courtesy:
            r -= self.courtesy * DT
        obs = self._obs() if alive else np.zeros(self.observation_space.shape, np.float32)
        return obs, float(r), term, trunc, {"outcome": outcome, "speed": v, "near_miss": near, "forced_brake": forced}

    def _interaction(self):
        """near-miss: at constant velocities, another vehicle would come within NEAR_GAP in the next NEAR_TTC s;
        forced brake: a vehicle within 25 m that is approaching the ego and braking harder than HARD_BRAKE."""
        T = self.T
        ex, ey = T.vehicle.getPosition(self.ego)
        eh = math.radians(90.0 - T.vehicle.getAngle(self.ego)); ev = T.vehicle.getSpeed(self.ego)
        evx, evy = ev * math.cos(eh), ev * math.sin(eh)
        near = forced = False
        for vid in T.vehicle.getIDList():
            if vid == self.ego:
                continue
            x, y = T.vehicle.getPosition(vid)
            dx, dy = x - ex, y - ey
            d = math.hypot(dx, dy)
            if d > 25.0:
                continue
            h = math.radians(90.0 - T.vehicle.getAngle(vid)); sp = T.vehicle.getSpeed(vid)
            rvx, rvy = sp * math.cos(h) - evx, sp * math.sin(h) - evy
            closing = -(dx * rvx + dy * rvy) / max(d, 1e-6)          # > 0 when the gap shrinks
            v2 = rvx * rvx + rvy * rvy
            if v2 > 1e-6:                                            # constant-velocity closest approach
                tc = -(dx * rvx + dy * rvy) / v2
                if 0.0 < tc < NEAR_TTC and math.hypot(dx + rvx * tc, dy + rvy * tc) < NEAR_GAP:
                    near = True
            if closing > 0 and T.vehicle.getAcceleration(vid) < HARD_BRAKE:
                forced = True
        return near, forced

    def _obs(self):
        T = self.T
        ex, ey = T.vehicle.getPosition(self.ego)
        eh = math.radians(90.0 - T.vehicle.getAngle(self.ego))
        ev = T.vehicle.getSpeed(self.ego)
        c, s = math.cos(-eh), math.sin(-eh)
        rows = []
        for vid in T.vehicle.getIDList():
            if vid == self.ego:
                continue
            x, y = T.vehicle.getPosition(vid)
            dx, dy = x - ex, y - ey
            d = math.hypot(dx, dy)
            if d > RADIUS:
                continue
            h = math.radians(90.0 - T.vehicle.getAngle(vid))
            sp = T.vehicle.getSpeed(vid)
            vx, vy = sp * math.cos(h) - ev * math.cos(eh), sp * math.sin(h) - ev * math.sin(eh)
            rows.append((d, [1.0, (c * dx - s * dy) / RADIUS, (s * dx + c * dy) / RADIUS,
                             (c * vx - s * vy) / 15.0, (s * vx + c * vy) / 15.0,
                             math.cos(h - eh), math.sin(h - eh), T.vehicle.getLength(vid) / 12.0]))
        rows.sort(key=lambda r: r[0])
        o = np.zeros((N_OBS, FEAT), np.float32)
        for i, (_, f) in enumerate(rows[:N_OBS]):
            o[i] = f
        road, pos = T.vehicle.getRoadID(self.ego), T.vehicle.getLanePosition(self.ego)
        to_junction = (T.lane.getLength(T.vehicle.getLaneID(self.ego)) - pos) if road == "sC" else 0.0
        in_junction = 1.0 if road.startswith(":") else 0.0
        exit_prog = pos / GOAL if road == "Cw" else 0.0
        ego = np.array([ev / 10.0, to_junction / ARM, in_junction, exit_prog,
                        (DURATION - self.t) / DURATION], np.float32)
        return np.clip(np.concatenate([o.ravel(), ego]), -1.5, 1.5)

    def set_lam(self, lam):
        self.lam = float(lam)

    def close(self):
        if self.started:
            try:
                self.T.close()
            except Exception:
                pass
            self.started = False


class EnvFn:
    """Picklable constructor for SubprocVecEnv workers."""
    def __init__(self, density, seed, courtesy=0.0):
        self.density, self.seed, self.courtesy = density, seed, courtesy

    def __call__(self):
        from stable_baselines3.common.monitor import Monitor
        return Monitor(SumoIntersection(self.density, self.seed, courtesy=self.courtesy), info_keywords=("outcome",))


def make_vec(n, density, seed0=0, stack=4, density_max=None, courtesy=0.0):
    """density_max set: workers spread evenly from density to density_max (light to very dense traffic)."""
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecFrameStack
    ds = np.linspace(density, density_max, n) if density_max and n > 1 else [density] * n
    fns = [EnvFn(round(float(d), 2), seed0 + i, courtesy) for i, d in enumerate(ds)]
    venv = SubprocVecEnv(fns) if n > 1 else DummyVecEnv(fns)
    return VecFrameStack(venv, stack) if stack > 1 else venv


# ---------------------------------------------------------------- ego-attention network
def attention_extractor():
    """Ego-attention (social attention, Leurent & Mercat 2019): the ego car asks 'which vehicles matter?'
    and gets one weight per vehicle. Input: one frame (15 vehicles x 8 features + 5 ego features)."""
    import torch as th
    from torch import nn
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    class EgoAttention(BaseFeaturesExtractor):
        def __init__(self, observation_space, dim=64, heads=4):
            super().__init__(observation_space, features_dim=2 * dim)
            self.ego_enc = nn.Sequential(nn.Linear(EGO_FEAT, dim), nn.ReLU(), nn.Linear(dim, dim))
            self.veh_enc = nn.Sequential(nn.Linear(FEAT, dim), nn.ReLU(), nn.Linear(dim, dim))
            self.q, self.k, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.heads, self.dh = heads, dim // heads
            self.last_weights = None

        def forward(self, obs):
            veh = obs[:, :N_OBS * FEAT].reshape(-1, N_OBS, FEAT)
            ego = obs[:, N_OBS * FEAT:]
            e = self.ego_enc(ego).unsqueeze(1)                       # (B, 1, dim)
            tokens = th.cat([e, self.veh_enc(veh)], dim=1)           # ego + 15 vehicles
            absent = th.cat([th.zeros_like(veh[:, :1, 0]), veh[:, :, 0]], dim=1) < 0.5   # empty slots ignored
            B, H, D = tokens.shape[0], self.heads, self.dh
            q = self.q(e).view(B, 1, H, D).transpose(1, 2)            # (B, H, 1, D)
            k = self.k(tokens).view(B, -1, H, D).transpose(1, 2)      # (B, H, 16, D)
            v = self.v(tokens).view(B, -1, H, D).transpose(1, 2)
            score = (q @ k.transpose(-1, -2)) / D ** 0.5              # (B, H, 1, 16)
            score = score.masked_fill(absent[:, None, None, :], -1e9)
            w = th.softmax(score, dim=-1)
            out = (w @ v).transpose(1, 2).reshape(B, H * D)
            self.last_weights = w.mean(dim=1).detach()               # (B, 1, 16): who the ego looks at
            return th.cat([e.squeeze(1), out], dim=1)

    return EgoAttention


def att_kwargs():
    return dict(features_extractor_class=attention_extractor(), net_arch=[128, 128])


# ---------------------------------------------------------------- Double + Dueling DQN
def dqn_classes():
    import torch as th
    import torch.nn.functional as F
    from torch import nn
    from stable_baselines3 import DQN
    from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

    class DuelingQNetwork(QNetwork):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            arch = self.net_arch or [256, 256]
            layers, last = [], self.features_dim
            for h in arch:
                layers += [nn.Linear(last, h), self.activation_fn()]
                last = h
            body = nn.Sequential(*layers)
            n_act = int(self.action_space.n)
            self.q_net = DuelingHead(body, last, n_act)

    class DuelingHead(nn.Module):
        def __init__(self, body, last, n_act):
            super().__init__()
            self.body, self.v, self.a = body, nn.Linear(last, 1), nn.Linear(last, n_act)

        def forward(self, x):
            h = self.body(x)
            a = self.a(h)
            return self.v(h) + a - a.mean(dim=1, keepdim=True)

    class DuelingPolicy(DQNPolicy):
        def make_q_net(self):
            net_args = self._update_features_extractor(self.net_args, features_extractor=None)
            return DuelingQNetwork(**net_args).to(self.device)

    class DoubleDQN(DQN):
        def train(self, gradient_steps, batch_size=100):
            self.policy.set_training_mode(True)
            self._update_learning_rate(self.policy.optimizer)
            losses = []
            for _ in range(gradient_steps):
                d = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
                disc = getattr(d, "discounts", None)
                disc = self.gamma if disc is None else disc
                with th.no_grad():
                    best = self.q_net(d.next_observations).argmax(dim=1, keepdim=True)   # online picks
                    nq = self.q_net_target(d.next_observations).gather(1, best)          # target scores
                    target = d.rewards + (1 - d.dones) * disc * nq
                q = self.q_net(d.observations).gather(1, d.actions.long())
                loss = F.smooth_l1_loss(q, target)
                losses.append(loss.item())
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += gradient_steps
            self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
            self.logger.record("train/loss", float(np.mean(losses)))

    return DoubleDQN, DuelingPolicy


# ---------------------------------------------------------------- training
class Tracker:
    """Callback: outcome rates, progress.csv every minute, checkpoint every 30 min, stop at deadline."""

    def __new__(cls, *a, **kw):
        from stable_baselines3.common.callbacks import BaseCallback

        class _T(BaseCallback):
            def __init__(self, folder, algo, until, ckpt_every=1800, log_every=60):
                super().__init__()
                self.folder, self.algo, self.until = folder, algo, until
                self.ckpt_every, self.log_every = ckpt_every, log_every
                self.recent = deque(maxlen=1000)
                self.episodes = 0
                self.t_ckpt = self.t_log = time.time()
                self.steps_log = 0

            def _on_training_start(self):
                self.steps_log = self.num_timesteps
                self.lam = read_lam(self.folder) if self.algo.endswith("safe") else 0.0
                if self.algo.endswith("safe"):
                    self.training_env.env_method("set_lam", self.lam)

            def _on_rollout_end(self):
                # PPO-Lagrangian (dual ascent): raise the crash cost while crash rate > limit, lower it otherwise
                if not self.algo.endswith("safe") or len(self.recent) < 200:
                    return
                rate = sum(o == "crash" for o in self.recent) / len(self.recent)
                self.lam = float(np.clip(self.lam + LAM_LR * (rate - CRASH_LIMIT), 0.0, LAM_MAX))
                self.training_env.env_method("set_lam", self.lam)

            def _on_step(self):
                for info, done in zip(self.locals["infos"], self.locals["dones"]):
                    if done and info.get("outcome"):
                        self.recent.append(info["outcome"])
                        self.episodes += 1
                now = time.time()
                if now - self.t_log >= self.log_every:
                    self.write_progress(now)
                if now - self.t_ckpt >= self.ckpt_every:
                    save(self.model, self.folder, self.algo)
                    self.t_ckpt = now
                if datetime.now() >= self.until or (ROOT / "STOP").exists() or (ROOT / f"STOP_{self.algo}").exists():
                    return False                 # deadline, or stop file (stop.bat): save and exit cleanly
                return True

            def _on_training_end(self):
                self.write_progress(time.time())

            def write_progress(self, now):
                n = max(len(self.recent), 1)
                rate = {k: 100.0 * sum(o == k for o in self.recent) / n for k in ("arrived", "crash", "timeout")}
                sps = (self.num_timesteps - self.steps_log) / max(now - self.t_log, 1e-9)
                row = [datetime.now().strftime("%Y-%m-%d %H:%M"), self.num_timesteps, self.episodes,
                       f"{rate['arrived']:.1f}", f"{rate['crash']:.1f}", f"{rate['timeout']:.1f}", f"{sps:.0f}"]
                f = self.folder / "progress.csv"
                new = not f.exists()
                with open(f, "a", newline="") as fh:
                    w = csv.writer(fh)
                    if new:
                        w.writerow(["time", "steps", "episodes", "arrived%", "crash%", "timeout%", "steps_per_s"])
                    w.writerow(row)
                if self.algo.endswith("safe"):
                    write_lam(self.folder, self.lam)
                    with open(self.folder / "lambda.csv", "a") as fh:
                        fh.write(f"{row[0]},{self.num_timesteps},{self.lam:.3f}\n")
                mirror(self.folder, self.algo)
                self.t_log, self.steps_log = now, self.num_timesteps

        return _T(*a, **kw)


def read_lam(folder):
    try:
        return float((folder / "lambda.txt").read_text())
    except Exception:
        return 0.0


def write_lam(folder, lam):
    (folder / "lambda.txt").write_text(f"{lam:.4f}")


def mirror(folder, algo):
    try:
        dst = DRIVE / algo
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("progress.csv", "agent.log"):
            if (folder / name).exists():
                shutil.copy2(folder / name, dst / name)
    except Exception:
        pass                                     # network problems never stop training


def save(model, folder, algo):
    ck = folder / "ckpt"
    ck.mkdir(exist_ok=True)
    model.save(ck / "latest_tmp.zip")
    os.replace(ck / "latest_tmp.zip", ck / "latest.zip")
    if algo == "dqn":
        model.save_replay_buffer(ck / "buffer_tmp.pkl")
        os.replace(ck / "buffer_tmp.pkl", ck / "buffer.pkl")
    log(folder, f"checkpoint at {model.num_timesteps:,} steps")
    try:
        dst = DRIVE / algo
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ck / "latest.zip", dst / "latest.zip")
    except Exception:
        pass


def log(folder, msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(folder / "agent.log", "a") as f:
        f.write(line + "\n")


def run(args):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(args.threads)
    folder = RUNS / args.algo
    folder.mkdir(parents=True, exist_ok=True)
    until = datetime.strptime(args.until, "%Y-%m-%d %H:%M")
    seed0 = {"dqn": 1000, "ppo": 2000, "ppo_att": 3000, "ppo_att_safe": 4000}[args.algo]
    stack = 1 if args.algo.startswith("ppo_att") else 4      # attention reads one frame (velocities are in the features)
    venv = make_vec(args.n_envs, args.density, seed0 + int(time.time()) % 997 * 100, stack=stack,
                    density_max=args.density_max, courtesy=args.courtesy)
    ck = folder / "ckpt" / "latest.zip"
    DoubleDQN, DuelingPolicy = dqn_classes()
    if ck.exists():
        if args.algo == "dqn":
            model = DoubleDQN.load(ck, env=venv, device="cpu", custom_objects={"policy_class": DuelingPolicy})
            if (folder / "ckpt" / "buffer.pkl").exists():
                model.load_replay_buffer(folder / "ckpt" / "buffer.pkl")
        elif args.algo.startswith("ppo_att"):
            model = PPO.load(ck, env=venv, device="cpu",
                             custom_objects={"policy_kwargs": att_kwargs()})
        else:
            model = PPO.load(ck, env=venv, device="cpu")
        log(folder, f"resumed at {model.num_timesteps:,} steps")
    elif args.algo == "dqn":
        model = DoubleDQN(DuelingPolicy, venv, learning_rate=1e-4, buffer_size=300_000, learning_starts=20_000,
                          batch_size=256, gamma=0.98, train_freq=1, gradient_steps=max(1, round(args.n_envs * args.utd)),
                          target_update_interval=10_000, exploration_fraction=0.002,
                          exploration_final_eps=0.03, policy_kwargs=dict(net_arch=[256, 256]),
                          device="cpu", seed=seed0)
        log(folder, "new Double+Dueling DQN")
    elif args.algo.startswith("ppo_att"):
        model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=256, batch_size=64 * args.n_envs, n_epochs=10,
                    gamma=0.98, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2,
                    policy_kwargs=att_kwargs(), device="cpu", seed=seed0)
        log(folder, "new PPO + ego-attention" + (" + Lagrangian safety (crash limit "
                                                   f"{CRASH_LIMIT:.0%})" if args.algo.endswith("safe") else ""))
    else:
        model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=256, batch_size=64 * args.n_envs, n_epochs=10,
                    gamma=0.98, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2,
                    policy_kwargs=dict(net_arch=[256, 256]), device="cpu", seed=seed0)
        log(folder, "new PPO")
    for f in (ROOT / "STOP", ROOT / f"STOP_{args.algo}"):
        if f.exists():
            f.unlink()                           # a new run clears old stop files
    log(folder, f"training until {until:%Y-%m-%d %H:%M}, {args.n_envs} envs, {args.threads} threads, density {args.density}-{args.density_max}")
    cb = Tracker(folder, args.algo, until, ckpt_every=args.ckpt_min * 60)
    try:
        model.learn(total_timesteps=10**10, callback=cb, reset_num_timesteps=False, progress_bar=False)
    finally:
        save(model, folder, args.algo)
        venv.close()
        log(folder, f"stopped at {model.num_timesteps:,} steps")


# ---------------------------------------------------------------- check / status
def check(args):
    print(f"network + routes: {build_network(args.density)[0].name}")
    env = SumoIntersection(args.density, seed=0)
    for name, pol in (("always-go", lambda: len(SPEEDS) - 1), ("always-stop", lambda: 0),
                      ("random", lambda: env.action_space.sample())):
        out, t0, steps = {"arrived": 0, "crash": 0, "timeout": 0}, time.time(), 0
        for ep in range(args.episodes):
            env.reset(seed=10000 + ep)
            done = False
            while not done:
                _, r, term, trunc, info = env.step(pol())
                steps += 1
                done = term or trunc
            out[info["outcome"]] += 1
        n = args.episodes
        print(f"{name:12s} arrived {100*out['arrived']/n:5.1f}%  crash {100*out['crash']/n:5.1f}%  "
              f"timeout {100*out['timeout']/n:5.1f}%   ({steps/(time.time()-t0):.0f} steps/s, 1 process)")
    env.close()
    print("parallel check (DQN + PPO, a few seconds each)...")
    for algo in ("dqn", "ppo"):
        venv = make_vec(2, args.density, 50)
        DoubleDQN, DuelingPolicy = dqn_classes()
        from stable_baselines3 import PPO
        m = (DoubleDQN(DuelingPolicy, venv, learning_starts=100, buffer_size=5000, gradient_steps=2, device="cpu")
             if algo == "dqn" else PPO("MlpPolicy", venv, n_steps=64, batch_size=64, device="cpu"))
        m.learn(600)
        venv.close()
        print(f"  {algo}: ok")
    print("CHECK DONE")


def status(_):
    for algo in ("dqn", "ppo", "ppo_att", "ppo_att_safe"):
        f = RUNS / algo / "progress.csv"
        if not f.exists():
            print(f"{algo}: not started")
            continue
        rows = list(csv.reader(open(f)))
        h, last = rows[0], rows[-1]
        print(f"{algo}: " + ", ".join(f"{k} {v}" for k, v in zip(h, last)))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--episodes", type=int, default=30)
    c.add_argument("--density", type=float, default=1.0)
    r = sub.add_parser("run")
    r.add_argument("--algo", choices=["dqn", "ppo", "ppo_att", "ppo_att_safe"], required=True)
    r.add_argument("--until", required=True)
    r.add_argument("--n-envs", type=int, default=14)
    r.add_argument("--density", type=float, default=0.75)
    r.add_argument("--density-max", type=float, default=2.0)
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--ckpt-min", type=float, default=30)
    r.add_argument("--utd", type=float, default=0.25, help="DQN gradient steps per env step")
    r.add_argument("--courtesy", type=float, default=0.0, help="penalty per second for forcing another car to brake hard")
    sub.add_parser("status")
    a = p.parse_args()
    {"check": check, "run": run, "status": status}[a.cmd](a)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
