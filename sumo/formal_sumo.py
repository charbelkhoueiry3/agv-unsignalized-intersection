"""Formal SUMO test: every agent + baselines, 200 fixed episodes per traffic level, no exploration."""
import sys, math, time, json, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sumo_run as S
from multiprocessing import Pool
M = sys.argv[1] if len(sys.argv) > 1 else "runs_sumo"   # folder with <agent>/latest.zip (or <agent>/ckpt/latest.zip copied up)
SEEDS = list(range(30000, 30200))
DENS = {"light": 0.75, "normal": 1.25, "dense": 2.0}

def cautious(env):
    T=env.T; e=env.ego; cx,cy=T.junction.getPosition("C")
    if T.vehicle.getRoadID(e)!="sC": return 4
    dj=T.lane.getLength(T.vehicle.getLaneID(e))-T.vehicle.getLanePosition(e)
    if dj>20: return 4
    for v in T.vehicle.getIDList():
        if v==e: continue
        x,y=T.vehicle.getPosition(v); d=math.hypot(x-cx,y-cy); sp=T.vehicle.getSpeed(v); r=T.vehicle.getRoadID(v)
        if sp>0.5 and (r.startswith(":") or (r.endswith("C") and d/sp<4)): return 0 if dj<10 else 1
    return 4

def load(name):
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    if name=="dqn":
        D,P=S.dqn_classes(); return D.load(f"{M}/dqn/latest.zip", device="cpu", custom_objects={"policy_class":P}), 4
    if name.startswith("ppo_att"):
        return PPO.load(f"{M}/{name}/latest.zip", device="cpu", custom_objects={"policy_kwargs":S.att_kwargs()}), 1
    return PPO.load(f"{M}/{name}/latest.zip", device="cpu"), 4

def job(arg):
    name, lvl = arg
    env = S.SumoIntersection(DENS[lvl], 0)
    model, k = (None, 1) if name in ("always_go","cautious") else load(name)
    out = {"arrived":0,"crash":0,"timeout":0}; times=[]
    for sd in SEEDS:
        obs,_ = env.reset(seed=sd); stack=[obs]*k; done=False
        while not done:
            if name=="always_go": a=4
            elif name=="cautious": a=cautious(env)
            else: a=int(model.predict(np.concatenate(stack), deterministic=True)[0])
            obs,r,te,tr,info = env.step(a); done=te or tr; stack=stack[1:]+[obs]
        out[info["outcome"]]+=1
        if info["outcome"]=="arrived": times.append(env.t)
    env.close()
    return name, lvl, out, float(np.mean(times)) if times else None

if __name__=="__main__":
    names=["always_go","cautious","dqn","ppo","ppo_att","ppo_att_safe"]
    jobs=[(n,l) for l in DENS for n in names]
    t0=time.time()
    with Pool(2) as p:
        res=p.map(job, jobs)
    json.dump(res, open("formal_sumo.json","w"), indent=1)
    n=len(SEEDS)
    for name,l,o,t in res:
        print(f"{l:7s} {name:13s} arrived {100*o['arrived']/n:5.1f}  crash {100*o['crash']/n:5.1f}  timeout {100*o['timeout']/n:5.1f}  t_arrive {t if t is None else round(t,1)}")
    print(f"done in {time.time()-t0:.0f}s")
