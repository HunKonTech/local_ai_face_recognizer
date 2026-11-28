@echo off
:: Build (venv + deps + models) and launch Tree Studio instead of Face-Local.
:: Extra arguments are passed through, e.g. --db PATH.
call "%~dp0build_and_run.bat" --tree-studio %*
exit /b %ERRORLEVEL%
