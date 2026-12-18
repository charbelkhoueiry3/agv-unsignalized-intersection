# Learning-Based Decision-Making for an AGV at Unsignalized Intersections

VIP 301A Context-Aware AGV, American University of Beirut, Fall 2026.
Author: Charbel Khoueiry. Advisor: Dr. Naseem Daher.

**Project page (videos, results):** https://charbelkhoueiry3.github.io/agv-unsignalized-intersection/
**Final report:** [`docs/assets/report.pdf`](docs/assets/report.pdf)

## Summary
An autonomous vehicle must turn left at an unsignalized intersection with dense, mixed, partly rule-breaking traffic.
Deep RL agents were trained in two simulators:

| Phase | Simulator | Agents |
|---|---|---|
| 1 | highway-env | DQN with 4 reward designs, safety shield, failure diagnosis |
| 2 | SUMO | DQN (Double + Dueling), PPO, PPO + ego-attention, PPO + attention + Lagrangian safety |

Best result (SUMO, 600 test episodes over 3 traffic densities): **PPO + attention, 2.5% crashes, 91.3% arrivals**
(always-go baseline: 36.3% crashes).

## Repository
```
highway_env/        Phase 1: long_run.py (training), formal_test.py, watch.py (shield, videos), diagnose.py, ...
highway_env/first_tests/   early scripts (presentations 2-4)
sumo/               Phase 2: sumo_run.py (environment + all agents), formal_sumo.py (test), run_*.bat, stop.bat
results/            formal test results and training logs
docs/               project website and assets
```

## Reproduce (SUMO)
```
pip install -r requirements.txt
python sumo/sumo_run.py check                      # build network, test baselines (~2 min)
python sumo/sumo_run.py run --algo ppo_att --until "2026-12-31 00:00" --n-envs 10
python sumo/sumo_run.py status
```
Algorithms: `dqn`, `ppo`, `ppo_att`, `ppo_att_safe`. Rerunning `run` resumes from the last checkpoint.
