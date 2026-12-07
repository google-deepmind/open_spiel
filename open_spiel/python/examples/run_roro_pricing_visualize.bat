@echo off
setlocal

set SCRIPT_DIR=%~dp0
set REPO_ROOT=%SCRIPT_DIR%..\..\..

if "%PYTHON_EXE%"=="" (
  set PYTHON_EXE=python
)

pushd "%REPO_ROOT%" >nul
"%PYTHON_EXE%" "%SCRIPT_DIR%roro_pricing_visualize.py" %*
set EXITCODE=%ERRORLEVEL%
popd >nul

if not "%EXITCODE%"=="0" (
  echo.
  echo Failed with exit code %EXITCODE%.
  echo Tip: set PYTHON_EXE to your interpreter, e.g.
  echo   set PYTHON_EXE=C:\Users\micqu\AppData\Local\miniconda3\python.exe
)

exit /b %EXITCODE%
