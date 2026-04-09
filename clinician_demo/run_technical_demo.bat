@echo off
setlocal
set SCRIPT_DIR=%~dp0
for %%I in ("%SCRIPT_DIR%..") do set ROOT=%%~fI
set PY=C:\Users\LEGION CARLOS\anaconda3\envs\DL-env\python.exe
if exist "%PY%" (
  "%PY%" "%SCRIPT_DIR%build_clinician_package.py" --data_root "%ROOT%\data" --template_root "%ROOT%\artifacts\templates" --ages A,B,C --split valid --strategy medoid --selection_mode per_action --out_dir "%ROOT%\results\clinician_demo_technical" --cache_dir "%ROOT%\results\clinician_demo\cache" %*
) else (
  python "%SCRIPT_DIR%build_clinician_package.py" --data_root "%ROOT%\data" --template_root "%ROOT%\artifacts\templates" --ages A,B,C --split valid --strategy medoid --selection_mode per_action --out_dir "%ROOT%\results\clinician_demo_technical" --cache_dir "%ROOT%\results\clinician_demo\cache" %*
)
