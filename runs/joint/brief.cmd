@echo off
cd /d D:\tiny-tts\match
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set NUMBA_CACHE_DIR=D:\tiny-tts\tmp
set TEMP=D:\tiny-tts\tmp
set TMP=D:\tiny-tts\tmp
set PYTHONPATH=D:\tiny-tts\deps
E:\Miniconda3\envs\sparktts\python.exe -W ignore -u joint.py train --minutes 60 --init runs/joint/start --data runs/joint/brief.pt --name brief > joint-brief.log 2>&1
echo exit %ERRORLEVEL% > joint-brief.done
