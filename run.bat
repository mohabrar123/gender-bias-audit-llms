@echo off
REM ============================================================
REM run.bat
REM Sets PYTHONPATH to the project root so all scripts can
REM import config.py and src.* modules correctly, then runs
REM whatever command you pass in.
REM
REM Usage examples:
REM   run.bat python setup_check.py
REM   run.bat python src\data_collection\run_collection.py --models gpt
REM   run.bat python src\data_collection\run_collection.py --models llama mistral
REM ============================================================

set PYTHONPATH=%~dp0
%*
