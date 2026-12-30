@echo off
cd /d D:\tiny-tts
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set NUMBA_CACHE_DIR=D:\tiny-tts\tmp
set TEMP=D:\tiny-tts\tmp
set TMP=D:\tiny-tts\tmp
del vox-ref4.done 2>nul
vox\Scripts\python.exe -W ignore vox_speak.py ref2\plain.tsv ref4\refs\n042.wav ref4\out\n042 --seed 42 >> vox-ref4.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref2\plain.tsv ref4\refs\n024.wav ref4\out\n024 --seed 42 >> vox-ref4.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref2\plain.tsv ref4\refs\n137.wav ref4\out\n137 --seed 42 >> vox-ref4.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref2\plain.tsv ref4\refs\n305.wav ref4\out\n305 --seed 42 >> vox-ref4.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref2\plain.tsv ref4\refs\n416.wav ref4\out\n416 --seed 42 >> vox-ref4.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref2\plain.tsv ref4\refs\n575.wav ref4\out\n575 --seed 42 >> vox-ref4.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref2\plain.tsv ref4\refs\n064.wav ref4\out\n064 --seed 42 >> vox-ref4.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py ref2\plain.tsv ref4\refs\mix.wav ref4\out\mix --seed 42 >> vox-ref4.log 2>&1
echo exit %ERRORLEVEL% > vox-ref4.done
