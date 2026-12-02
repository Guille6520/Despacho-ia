@echo off
REM arrancar.bat - Script de arranque para Windows
REM Doble click para ejecutar

echo.
echo ╔══════════════════════════════════════════╗
echo ║        DESPACHO IA - Arranque            ║
echo ╚══════════════════════════════════════════╝
echo.

REM Ir al directorio del script
cd /d "%~dp0"

REM ── 1. Comprobar Python ──────────────────────────────────────────────────────
echo Comprobando Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ✗ Python no encontrado. Descargalo desde https://python.org
    echo   Asegurate de marcar "Add Python to PATH" al instalar
    pause
    exit /b 1
)
echo   OK

REM ── 2. Instalar dependencias ──────────────────────────────────────────────────
echo.
echo Instalando dependencias ^(solo primera vez^)...
pip install -r requirements.txt -q
if %errorlevel% neq 0 (
    echo ✗ Error instalando dependencias
    pause
    exit /b 1
)
echo   OK

REM ── 3. Comprobar Ollama ───────────────────────────────────────────────────────
echo.
echo Comprobando Ollama...
curl -s http://localhost:11434/api/tags >nul 2>&1
if %errorlevel% neq 0 (
    echo   Ollama no esta corriendo. Intentando iniciarlo...
    start /b ollama serve
    timeout /t 3 /nobreak >nul
    curl -s http://localhost:11434/api/tags >nul 2>&1
    if %errorlevel% neq 0 (
        echo ✗ Ollama no disponible.
        echo   Descargalo desde: https://ollama.com
        echo   Despues ejecuta en una terminal: ollama pull qwen3:8b
        pause
        exit /b 1
    )
)
echo   OK

REM ── 4. Crear carpetas ─────────────────────────────────────────────────────────
if not exist "datos\expedientes" mkdir datos\expedientes
echo   Recuerda: PostgreSQL debe estar corriendo y con pgvector instalado.

REM ── 5. Arrancar servidor ──────────────────────────────────────────────────────
echo.
echo Iniciando servidor en http://localhost:8000
echo.
echo El TOKEN DE ACCESO aparecera en esta ventana.
echo Copialo y pegalo en CONFIG del frontend.
echo.
echo Para compartir con el cliente:
echo   1. Descarga ngrok desde https://ngrok.com
echo   2. En otra ventana: ngrok http 8000
echo   3. El cliente abre la URL que da ngrok y pone el token en CONFIG
echo.
echo ══════════════════════════════════════════
echo.

cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
pause
