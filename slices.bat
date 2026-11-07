@echo off
rem Slice picking, double-clicked: no terminal needed. Its own code and data,
rem this folder's, whichever branch the other checkout is on.
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
call "%USERPROFILE%\miniconda3\condabin\conda.bat" run --no-capture-output -n lab python -m micropick.slices %*
if errorlevel 1 pause
