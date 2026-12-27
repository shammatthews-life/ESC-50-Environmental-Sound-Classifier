$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

& ".\.venv\Scripts\python.exe" -m pip install fastapi uvicorn python-multipart
& ".\.venv\Scripts\python.exe" app.py