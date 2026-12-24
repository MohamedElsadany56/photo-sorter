@echo off
rem Usage:  run_sort.bat                      sorts .\photos into .\Sorted
rem         run_sort.bat "D:\in" "D:\out"     sorts any folder into any new folder
rem         run_sort.bat "D:\in" "D:\out" --face-threshold 0.65   (extra options)
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Run install.bat first.
  pause
  exit /b 1
)
set "IN=%~1"
set "OUT=%~2"
if "%IN%"=="" set "IN=%~dp0photos"
if "%OUT%"=="" set "OUT=%~dp0Sorted"
if not exist "%IN%\" (
  echo Photo folder not found: %IN%
  echo Put your photos in the "photos" folder next to this file, or pass a folder path.
  pause
  exit /b 1
)
if exist "%OUT%\" (
  echo Output folder already exists: %OUT%
  echo Delete or rename it first, then run this again.
  pause
  exit /b 1
)
shift
shift
set EXTRA=
:collect
if "%~1"=="" goto run
set EXTRA=%EXTRA% %1
shift
goto collect
:run
"%~dp0venv\Scripts\python.exe" sort_photos.py "%IN%" "%OUT%" %EXTRA%
echo.
pause
