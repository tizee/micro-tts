@echo off
cd /d D:\tiny-tts\match
set PYTHONPATH=D:\tiny-tts\deps
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set NUMBA_CACHE_DIR=D:\tiny-tts\tmp
set TEMP=D:\tiny-tts\tmp
set TMP=D:\tiny-tts\tmp
E:\Miniconda3\envs\sparktts\python.exe -W ignore -u joint.py train --minutes 60 --init runs/joint/joint --name hard --data runs/joint/hard.pt > joint-hard.log 2>&1
echo exit %ERRORLEVEL% > joint-hard.done
E:\Miniconda3\envs\sparktts\python.exe -W ignore -u joint.py train --minutes 60 --init runs/joint/joint --name longer > joint-longer.log 2>&1
echo exit %ERRORLEVEL% > joint-longer.done
