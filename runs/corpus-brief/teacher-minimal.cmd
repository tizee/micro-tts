@echo off
cd /d D:\tiny-tts
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set NUMBA_CACHE_DIR=D:\tiny-tts\tmp
set TEMP=D:\tiny-tts\tmp
set TMP=D:\tiny-tts\tmp
vox\Scripts\python.exe -W ignore vox_speak.py corpus-brief\minimal-weak.tsv ref5\refs\r00.wav corpus-brief\teacher-minimal --seed 42  > corpus-brief\teacher-minimal.log 2>&1
echo exit %ERRORLEVEL% > corpus-brief\teacher-minimal.done
