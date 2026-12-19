@echo off
rem EXFEM command prompt: the installed Python and the gfem command are on PATH.
call "%~dp0runtime\Scripts\activate.bat"
title EXFEM Shell
echo.
echo   EXFEM command line
echo     gfem gui        start the GUI
echo     gfem run job.inp    run a solver deck
echo     gfem info       devices and versions
echo     gfem --help     all commands
echo.
cd /d "%USERPROFILE%"
