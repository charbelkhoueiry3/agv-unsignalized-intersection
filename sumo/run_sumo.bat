@echo off
rem Start (or resume) both SUMO agents. Rerun after a sign-out: training continues from the last checkpoint.
cd /d C:\vip_long
start "DQN" cmd /k venv\Scripts\python.exe sumo_run.py run --algo dqn --until "2026-12-31 00:00" --n-envs 12 --threads 6 --utd 0.25
start "PPO" cmd /k venv\Scripts\python.exe sumo_run.py run --algo ppo --until "2026-12-31 00:00" --n-envs 14 --threads 2
start "PPO-ATT" cmd /k venv\Scripts\python.exe sumo_run.py run --algo ppo_att --until "2026-12-31 00:00" --n-envs 10 --threads 4
start "PPO-ATT-SAFE" cmd /k venv\Scripts\python.exe sumo_run.py run --algo ppo_att_safe --until "2026-12-31 00:00" --n-envs 8 --threads 3
