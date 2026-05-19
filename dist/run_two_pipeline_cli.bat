@echo off
cd /d %~dp0..
call venv\Scripts\activate.bat
cd src
python main.py --video ..\data\raw\your_video.mp4 --labels ..\data\labels\manual_labels.csv --optimize
pause
