@echo off
echo Running Tesseract baseline (requires Tesseract installed)...
py -3.11 baseline_tesseract.py

echo.
echo Running CNN recognition evaluation...
py -3.11 evaluate_recognition.py

echo.
echo Running end-to-end solver evaluation...
py -3.11 evaluate_solver.py

echo.
echo Evaluation complete. Check models/ for confusion_matrix.png and JSON results.
pause
