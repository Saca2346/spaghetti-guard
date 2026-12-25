@echo off
rem Buat dataset lengkap; tutup kapan saja dan jalankan lagi untuk melanjutkan
setlocal
if not defined ISAAC_PY set "ISAAC_PY=C:\isaacsim_venv\Scripts\python.exe"
if not exist "%ISAAC_PY%" echo Python Isaac Sim tidak ditemukan: %ISAAC_PY% & pause & exit /b 1
set OMNI_KIT_ACCEPT_EULA=YES
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
"%ISAAC_PY%" "%~dp0isaac_ender3.py" --mode data %*
echo.
echo Selesai. Hasil ada di folder "hasil".
pause
