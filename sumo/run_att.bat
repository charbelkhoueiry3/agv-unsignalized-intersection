@echo off
cd /d C:\vip_long
start "PPO-ATT" cmd /k venv\Scripts\python.exe sumo_run.py run --algo ppo_att --until "2026-12-31 00:00" --n-envs 10 --threads 4
