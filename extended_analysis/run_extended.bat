@echo off
cd /d "%~dp0.."
python extended_analysis\extended.py outputs extended_analysis\results
python extended_analysis\robust.py outputs extended_analysis\results
python extended_analysis\figures.py outputs extended_analysis\results extended_analysis\figures
python extended_analysis\figs_extra.py outputs extended_analysis\results extended_analysis\figures
echo Done. See extended_analysis\results and extended_analysis\figures
pause
