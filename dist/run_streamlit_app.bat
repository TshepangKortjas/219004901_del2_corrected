@echo off
cd /d %~dp0..
call venv\Scripts\activate.bat
cd src
streamlit run app.py
pause
