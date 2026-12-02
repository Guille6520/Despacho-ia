#!/bin/bash
# arrancar.sh
# ===========
# Script de arranque del sistema Despacho IA.
# Uso: ./arrancar.sh
# En Windows usa arrancar.bat en su lugar.

set -e  # Salir si cualquier comando falla

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║        DESPACHO IA - Arranque            ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# ── Directorio del script ─────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── 1. Comprobar Python ───────────────────────────────────────────────────────
echo "▶ Comprobando Python..."
if ! command -v python3 &>/dev/null; then
    echo "✗ Python 3 no encontrado. Instálalo desde https://python.org"
    exit 1
fi
PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "  ✓ Python $PYTHON_VERSION"

# ── 2. Instalar dependencias si no están ─────────────────────────────────────
echo ""
echo "▶ Comprobando dependencias..."
if ! python3 -c "import fastapi, psycopg, pypdf, httpx, sentence_transformers" 2>/dev/null; then
    echo "  Instalando dependencias (solo la primera vez)..."
    pip3 install -r requirements.txt -q
    echo "  ✓ Dependencias instaladas"
else
    echo "  ✓ Dependencias OK"
fi

# ── 3. Comprobar Ollama ───────────────────────────────────────────────────────
echo ""
echo "▶ Comprobando Ollama..."
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "  ✓ Ollama está corriendo"
    # Listar modelos disponibles
    MODELS=$(curl -s http://localhost:11434/api/tags | python3 -c "
import sys,json
data=json.load(sys.stdin)
names=[m['name'] for m in data.get('models',[])]
print(', '.join(names) if names else 'ninguno')
" 2>/dev/null || echo "—")
    echo "  ✓ Modelos instalados: $MODELS"

    # Advertir si no hay ningún modelo conocido instalado
    if [[ "$MODELS" != *"qwen"* && "$MODELS" != *"mistral"* && "$MODELS" != *"llama"* ]]; then
        echo ""
        echo "  ⚠️  No tienes ningún modelo instalado."
        echo "  Instala uno con: ollama pull qwen3:8b"
        echo "  (Se hará la descarga una sola vez, ~5GB)"
        echo ""
        read -p "¿Continuar de todas formas? (s/N): " CONTINUE
        [[ "$CONTINUE" =~ ^[sS]$ ]] || exit 0
    fi
else
    echo "  ⚠️  Ollama no está corriendo."
    echo "  Iniciándolo en segundo plano..."
    # Intentar iniciarlo si está instalado
    if command -v ollama &>/dev/null; then
        ollama serve &>/dev/null &
        sleep 2
        if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
            echo "  ✓ Ollama iniciado"
        else
            echo "  ✗ No se pudo iniciar Ollama automáticamente."
            echo "  Ábrelo manualmente y vuelve a ejecutar este script."
            exit 1
        fi
    else
        echo ""
        echo "  ✗ Ollama no está instalado."
        echo "  Descárgalo gratis desde: https://ollama.com"
        echo "  Después ejecuta: ollama pull qwen3:8b"
        echo ""
        exit 1
    fi
fi

# ── 4. Crear carpetas necesarias ──────────────────────────────────────────────
echo ""
echo "▶ Preparando carpetas..."
mkdir -p datos/expedientes
echo "  ✓ Carpetas listas"
echo "  ℹ  Recuerda: PostgreSQL debe estar corriendo y con pgvector instalado."

# ── 5. Arrancar el servidor FastAPI ───────────────────────────────────────────
echo ""
echo "▶ Iniciando servidor..."
echo ""
echo "  📡 API Backend:  http://localhost:8000"
echo "  🖥️  Frontend:    http://localhost:8000 (o abre frontend/index.html)"
echo ""
echo "  ⚠️  El TOKEN DE ACCESO aparecerá abajo cuando arranque el servidor"
echo "  ⚠️  Cópialo y pégalo en ⚙ CONFIG del frontend"
echo ""
echo "  Para exponer con ngrok (enviar enlace al cliente):"
echo "  En otra terminal: ngrok http 8000"
echo "  El cliente abre la URL que da ngrok y pone el token en ⚙ CONFIG"
echo ""
echo "════════════════════════════════════════════"
echo ""

# Arrancar uvicorn desde la carpeta backend
cd backend
python3 -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
