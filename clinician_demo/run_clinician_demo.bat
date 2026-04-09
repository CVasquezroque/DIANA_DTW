@echo off
setlocal
set SCRIPT_DIR=%~dp0
for %%I in ("%SCRIPT_DIR%..") do set ROOT=%%~fI
set PY=C:\Users\LEGION CARLOS\anaconda3\envs\DL-env\python.exe
if exist "%PY%" (
  "%PY%" "%SCRIPT_DIR%build_clinician_package.py" --data_root "%ROOT%\data" --template_root "%ROOT%\artifacts\templates" --ages A,B,C --split valid --strategy medoid --out_dir "%ROOT%\results\clinician_demo" %*
) else (
  python "%SCRIPT_DIR%build_clinician_package.py" --data_root "%ROOT%\data" --template_root "%ROOT%\artifacts\templates" --ages A,B,C --split valid --strategy medoid --out_dir "%ROOT%\results\clinician_demo" %*
)
