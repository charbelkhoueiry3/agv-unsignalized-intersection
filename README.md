# Learning-Based Decision-Making for an AGV at Unsignalized Intersections

Charbel Khoueiry, American University of Beirut, Fall 2026.

- **Project page (videos, results):** https://charbelkhoueiry3.github.io/agv-unsignalized-intersection/
- **Video gallery (every method and outcome):** https://charbelkhoueiry3.github.io/agv-unsignalized-intersection/videos.html
- **Slides:** [`docs/assets/slides.pdf`](docs/assets/slides.pdf)
- **Report:** [`docs/assets/report.pdf`](docs/assets/report.pdf)

## Summary
An autonomous vehicle must turn left at an unsignalized intersection with dense, mixed, partly rule-breaking traffic.

| Phase | Simulator | Methods |
|---|---|---|
| 1. Deterministic | SUMO | Gap acceptance, empty junction, collision prediction |
| 2. DQN | highway-env, SUMO | DQN with 4 reward designs; Double + Dueling DQN |
| 3. PPO | SUMO | PPO, PPO + ego-attention, PPO + attention + Lagrangian safe RL |

SUMO test, 600 fixed episodes over 3 traffic densities (average, %):

| Method | Crash | Arrived | Timeout |
|---|---|---|---|
| Always-go (baseline) | 36.3 | 63.7 | 0 |
| A. Gap acceptance | 0 | 10.0 | 90.0 |
| B. Empty junction | 11.3 | 49.7 | 39.0 |
| C. Collision prediction | 16.5 | 60.0 | 23.5 |
| DQN | 14.3 | 80.5 | 5.2 |
| PPO | 19.7 | 74.8 | 5.5 |
| **PPO + attention** | **2.5** | **91.3** | **6.2** |
| PPO + attention + safe RL | 8.2 | 39.8 | 52.0 |

## Repository
```
highway_env/               DQN in highway-env: long_run.py (training), formal_test.py, watch.py (shield, videos), diagnose.py, ...
highway_env/first_tests/   early scripts
sumo/                      sumo_run.py (environment + all agents), gap_rule.py (deterministic rules), formal_sumo.py (test), *.bat
results/                   formal test results, training logs, gap rule episodes
docs/                      project website, video gallery, report, slides
```

## Reproduce (SUMO)
```
pip install -r requirements.txt

# Phase 1: deterministic rules (no training)
python sumo/gap_rule.py test                                                        # A
python sumo/gap_rule.py test "--margin=-6" "--hold=0"                               # B
python sumo/gap_rule.py test "--margin=-6" "--hold=0" --junction predict --clear 2  # C
python sumo/gap_rule.py watch light                                                 # live view

# Phases 2 and 3: learned agents
python sumo/sumo_run.py check
python sumo/sumo_run.py run --algo ppo_att --until "2026-12-31 00:00" --n-envs 10
python sumo/sumo_run.py status
```
Algorithms: `dqn`, `ppo`, `ppo_att`, `ppo_att_safe`. Rerunning `run` resumes from the last checkpoint.
