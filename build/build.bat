@echo off
REM Build Podmetrix into a single self-contained Windows .exe with Nuitka.
REM RUN THIS ON THE WINDOWS MACHINE (Nuitka cannot cross-compile from Linux).
REM Needs: Python 3.10+ on PATH. Nuitka auto-downloads the C compiler on first run.
setlocal
cd /d "%~dp0\.."

python -m pip install -r requirements.txt -r build\requirements-build.txt
if errorlevel 1 goto :err

python -m nuitka ^
  --standalone ^
  --onefile ^
  --assume-yes-for-downloads ^
  --windows-console-mode=disable ^
  --include-package=podmetrix ^
  --include-data-dir=podmetrix\ui\web=podmetrix\ui\web ^
  --output-filename=Podmetrix ^
  --output-dir=build\dist ^
  podmetrix\__main__.py
if errorlevel 1 goto :err

echo.
echo Built: build\dist\Podmetrix.exe
goto :eof

:err
echo BUILD FAILED
exit /b 1
