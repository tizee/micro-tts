@echo off
cd /d D:\tiny-tts
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set NUMBA_CACHE_DIR=D:\tiny-tts\tmp
set TEMP=D:\tiny-tts\tmp
set TMP=D:\tiny-tts\tmp
vox\Scripts\python.exe -W ignore vox_lora.py lora\data.json lora\wav ref4\refs\n416.wav lora\run1 --steps 120 --save 10 > lora\train.log 2>&1 || goto end
vox\Scripts\python.exe -W ignore vox_speak.py lora\test.tsv ref4\refs\n416.wav lora\out\0000 --seed 42 > lora\speak.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py lora\test.tsv ref4\refs\n416.wav lora\out\0010 --seed 42 --lora lora\run1\0010 >> lora\speak.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py lora\test.tsv ref4\refs\n416.wav lora\out\0020 --seed 42 --lora lora\run1\0020 >> lora\speak.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py lora\test.tsv ref4\refs\n416.wav lora\out\0040 --seed 42 --lora lora\run1\0040 >> lora\speak.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py lora\test.tsv ref4\refs\n416.wav lora\out\0080 --seed 42 --lora lora\run1\0080 >> lora\speak.log 2>&1
vox\Scripts\python.exe -W ignore vox_speak.py lora\test.tsv ref4\refs\n416.wav lora\out\0120 --seed 42 --lora lora\run1\0120 >> lora\speak.log 2>&1
:end
echo exit %ERRORLEVEL% > lora\lora.done
