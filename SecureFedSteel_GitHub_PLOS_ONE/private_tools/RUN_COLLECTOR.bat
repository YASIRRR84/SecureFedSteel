@echo off
cd /d "%~dp0"
py -3 collect_original_evidence.py
echo Review SecureFedSteel_original_evidence\collection_report.json
pause
