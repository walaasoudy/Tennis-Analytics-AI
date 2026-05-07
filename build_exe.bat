@echo off
echo ================================================
echo  AIE 501 - Sports Analytics - Build EXE
echo  Zewail City of Science and Technology
echo ================================================
echo.

echo [1/3] Installing dependencies...
pip install -r requirements.txt
pip install pyinstaller

echo.
echo [2/3] Building EXE with PyInstaller...
pyinstaller --onefile --windowed ^
  --name "SportsAnalytics_AIE501" ^
  --add-data "src;src" ^
  --hidden-import cv2 ^
  --hidden-import numpy ^
  --hidden-import matplotlib ^
  --hidden-import PIL ^
  main.py

echo.
echo [3/3] Done!
echo EXE located at: dist\SportsAnalytics_AIE501.exe
echo.
pause
