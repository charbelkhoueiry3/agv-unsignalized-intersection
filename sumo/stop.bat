@echo off
rem Stop all SUMO agents cleanly: each saves a checkpoint within a few seconds, then exits.
cd /d C:\vip_long
type nul > STOP
echo Stop requested. Wait until all windows show "stopped at ... steps".
