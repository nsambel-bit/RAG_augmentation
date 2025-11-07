@echo off
REM Setup script for RAG Embedding Fine-Tuning System (Windows)

echo ==========================================
echo RAG Fine-Tuning System Setup
echo ==========================================
echo.

REM Check Python version
echo Checking Python version...
python --version >nul 2>&1
if errorlevel 1 (
    echo X Python not found. Please install Python 3.8+
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo + Python %PYTHON_VERSION% detected

REM Create virtual environment
echo.
echo Creating virtual environment...
if exist "venv\" (
    echo Virtual environment already exists. Skipping...
) else (
    python -m venv venv
    echo + Virtual environment created
)

REM Activate virtual environment
echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo + Virtual environment activated

REM Upgrade pip
echo.
echo Upgrading pip...
python -m pip install --upgrade pip -q
echo + pip upgraded

REM Install dependencies
echo.
echo Installing dependencies...
echo (This may take 5-10 minutes)
pip install -r requirements.txt
if errorlevel 1 (
    echo X Failed to install dependencies
    exit /b 1
)
echo + Dependencies installed

REM Verify installation
echo.
echo Verifying installation...
python -c "import llama_index; import sentence_transformers; print('+ Core libraries imported successfully')"
if errorlevel 1 (
    echo X Installation verification failed
    exit /b 1
)

REM Create .env from example
if not exist ".env" (
    if exist ".env.example" (
        copy .env.example .env >nul
        echo + Created .env file from template
    )
)

echo.
echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo Next steps:
echo   1. Activate environment: venv\Scripts\activate
echo   2. Run quick start: python main.py --baseline-only
echo   3. Run full pipeline: python main.py
echo   4. Run tests: pytest tests/ -v
echo.
echo For more information, see:
echo   - QUICKSTART.md for basic usage
echo   - README.md for full documentation
echo   - INSTALLATION.md for troubleshooting
echo.
pause

