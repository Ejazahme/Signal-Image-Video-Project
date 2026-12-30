@echo off
setlocal
echo [%time%] step 1/11  install packages
python -m pip install -r requirements.txt || goto :error
if not exist results\tables mkdir results\tables
python -m pip freeze > results\environment.txt
echo [%time%] step 2/11  kodak images
python src\data.py || goto :error
echo [%time%] step 3/11  sanity checks
python src\checks.py || goto :error
echo [%time%] step 4/11  tune the deblocking filter (non-kodak photos)
python src\tune_deblock.py || goto :error
echo [%time%] step 5/11  main experiment: 24 images x 72 operating points
python src\run_all.py --resume || goto :error
echo [%time%] step 6/11  validation
python src\validate.py
if errorlevel 1 echo validation found problems, see results\tables\validation.txt, continuing
echo [%time%] step 7/11  robustness check with lpips-vgg
python src\robustness.py || goto :error
echo [%time%] step 8/11  analysis, figures, tables, hypothesis verdicts
python src\analysis.py || goto :error
echo [%time%] step 9/11  visual crops
python src\crops.py || goto :error
echo [%time%] step 10/11 error spectrum
python src\spectrum.py || goto :error
echo [%time%] step 11/11 mini-jpeg ablations and workflow figure
python src\ablation.py || goto :error
python src\diagram.py || goto :error
echo [%time%] done. results in results\, verdict in results\tables\verdict.txt
exit /b 0
:error
echo [%time%] failed, see the message above. fix it and run run_everything.bat again, finished work is kept
exit /b 1
