@echo off
cd /d C:\vip_long
start "PPO-ATT-SAFE" cmd /k venv\Scripts\python.exe sumo_run.py run --algo ppo_att_safe --until "2026-12-31 00:00" --n-envs 8 --threads 3
