@echo off
echo Starting Vera Bot...
echo.
echo IMPORTANT: Set your LLM API key before running!
echo.
echo Edit .env file with your API key, then run this script.
echo.

if not exist ".env" (
    copy .env.example .env
    echo Created .env from .env.example - please edit it with your API key!
    pause
    exit /b 1
)

echo Loading environment from .env...
for /f "tokens=1,2 delims==" %%a in (.env) do (
    if not "%%a"=="" if not "%%b"=="" (
        if not "%%a:~0,1%"=="#" set "%%a=%%b"
    )
)

echo Starting bot on port %PORT%...
uvicorn bot:app --host 0.0.0.0 --port %PORT%
