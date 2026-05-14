@echo off
echo Step 1: Preparing dataset (train/val/test split + augmentation)...
py -3.11 prepare_dataset.py
if %errorlevel% neq 0 ( echo Dataset prep failed & pause & exit /b 1 )

echo.
echo Step 2: Training CNN model (this will take 10-30 minutes)...
py -3.11 train_model.py
if %errorlevel% neq 0 ( echo Training failed & pause & exit /b 1 )

echo.
echo Training complete! Model saved to models/cnn_model.h5
echo Run evaluate.bat next to measure accuracy.
pause
