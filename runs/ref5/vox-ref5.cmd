@echo off
cd /d D:\tiny-tts
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set NUMBA_CACHE_DIR=D:\tiny-tts\tmp
set TEMP=D:\tiny-tts\tmp
set TMP=D:\tiny-tts\tmp
vox\Scripts\python.exe -W ignore vox_speak.py ref5\plain.tsv ref5\refs\r00.wav ref5\out\r00 --seed 42 >> ref5\vox.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref5\plain.tsv ref5\refs\r01.wav ref5\out\r01 --seed 42 >> ref5\vox.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref5\plain.tsv ref5\refs\r02.wav ref5\out\r02 --seed 42 >> ref5\vox.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref5\plain.tsv ref5\refs\r08.wav ref5\out\r08 --seed 42 >> ref5\vox.log 2>&1
echo exit %ERRORLEVEL% > ref5\vox.done
