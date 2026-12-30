@echo off
cd /d D:\tiny-tts
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set NUMBA_CACHE_DIR=D:\tiny-tts\tmp
set TEMP=D:\tiny-tts\tmp
set TMP=D:\tiny-tts\tmp
vox\Scripts\python.exe -W ignore vox_speak.py corpus4\texts.tsv ref4\refs\n416.wav corpus4\a --seed 42 --lora lora\run1\0020  > corpus4\a.log 2>&1
echo exit %ERRORLEVEL% > corpus4\a.done
