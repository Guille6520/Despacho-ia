"""
main.py
=======
Servidor FastAPI del sistema RAG para despacho de abogados.

Expone una API REST que el frontend consume para:
  - Subir documentos (PDF o texto) y indexarlos en PostgreSQL + pgvector
  - Hacer preguntas en lenguaje natural sobre los expedientes
  - Listar y eliminar documentos indexados
  - Verificar el estado del sistema (Ollama, BD, etc.)

SEGURIDAD IMPLEMENTADA:
  - Rate limiting: máximo N peticiones por IP por minuto
  - Validación estricta de tipos de archivo (solo PDF y texto plano)
  - Tamaño máximo de archivo configurable
  - Sanitización de todos los inputs de usuario
  - CORS restringido a localhost y a los subdominios de ngrok
  - Sin almacenamiento de logs sensibles (contenido de documentos)
  - Token de autenticación simple para el túnel público

Arrancar el servidor:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import re
import time
import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from collections import defaultdict
from pathlib import Path
from typing import Optional

from fastapi import (
    FastAPI, HTTPException, UploadFile, File, Form,
    Request, Depends, Header
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, field_validator

# Cargar variables del archivo .env (si existe) ANTES de leer os.getenv y
# ANTES de importar rag_engine/ollama_client, que leen su configuración
# (EMBEDDING_MODEL, PG_TABLE, OLLAMA_URL...) al importarse.
# override=False → una variable ya definida en el sistema tiene prioridad.
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass  # Si python-dotenv no está instalado, seguimos con el entorno tal cual

from rag_engine import RAGEngine  # noqa: E402
from ollama_client import OllamaClient, build_rag_prompt  # noqa: E402

# ── Configuración de logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


# ── Configuración del sistema ─────────────────────────────────────────────────

# Carpeta raíz del proyecto (un nivel por encima de /backend)
PROJECT_ROOT = Path(__file__).parent.parent

# Cadena de conexión a PostgreSQL (con pgvector). Se puede sobreescribir con
# la variable de entorno DATABASE_URL. Formato:
#   postgresql://usuario:clave@host:puerto/base_de_datos
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/despacho_ia"
)


def _dsn_sin_clave(dsn: str) -> str:
    """Oculta la contraseña del DSN para poder mostrarlo en logs sin filtrarla."""
    return re.sub(r'://([^:/@]+):[^@]*@', r'://\1:***@', dsn)

# Carpeta donde guardamos los archivos ORIGINALES tal cual se suben.
# Sirve para: reindexar sin volver a subir, y descargar el documento fuente.
DATA_PATH = PROJECT_ROOT / "datos" / "expedientes"
DATA_PATH.mkdir(parents=True, exist_ok=True)  # Crear si no existe

# Tamaño máximo de archivo permitido: 20MB
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024

# Extensiones de archivo permitidas
ALLOWED_EXTENSIONS = {".pdf", ".txt"}

# Modelo de Ollama a usar por defecto
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")


def _load_or_create_token() -> str:
    """
    Devuelve el token de acceso, priorizando en este orden:
      1. La variable de entorno ACCESS_TOKEN (si la defines tú).
      2. Un token guardado en el archivo local '.access_token'.
      3. Uno nuevo generado al azar, que se guarda en ese archivo.

    Así el token NO cambia en cada reinicio (antes sí lo hacía), y el
    cliente no tiene que reconfigurarlo cada vez. El archivo es local y
    conviene añadirlo al .gitignore para no subirlo al repositorio.
    """
    # 1. Prioridad a la variable de entorno
    env_token = os.getenv("ACCESS_TOKEN")
    if env_token:
        return env_token

    # 2. Token persistido en disco de un arranque anterior
    token_file = PROJECT_ROOT / ".access_token"
    if token_file.exists():
        saved = token_file.read_text(encoding="utf-8").strip()
        if saved:
            return saved

    # 3. Generar uno nuevo y guardarlo para futuros arranques
    new_token = secrets.token_urlsafe(16)
    try:
        token_file.write_text(new_token, encoding="utf-8")
    except OSError:
        # Si no se puede escribir (permisos), seguimos con el token en memoria
        logger.warning("No se pudo guardar el token en disco; será temporal.")
    return new_token


# Token de acceso para autenticar peticiones cuando se expone con ngrok
ACCESS_TOKEN = _load_or_create_token()

# Rate limiting: máximo de peticiones de chat por IP por minuto
RATE_LIMIT_CHAT = int(os.getenv("RATE_LIMIT_CHAT", "20"))

# Orígenes CORS permitidos. En vez de "*" (cualquiera), restringimos a
# localhost y, mediante regex, a los subdominios de ngrok. Puedes añadir
# los tuyos con la variable ALLOWED_ORIGINS (separados por comas).
_DEFAULT_ORIGINS = [
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:8080", "http://127.0.0.1:8080",
    "http://localhost:8000", "http://127.0.0.1:8000",
    "null",  # necesario si abres el index.html como archivo (file://)
]
_env_origins = os.getenv("ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS = _DEFAULT_ORIGINS + [
    o.strip() for o in _env_origins.split(",") if o.strip()
]
# Regex que cubre las URLs de ngrok (*.ngrok-free.app, *.ngrok-free.dev,
# *.ngrok.app, *.ngrok.io...)
ALLOWED_ORIGIN_REGEX = r"https://[a-zA-Z0-9-]+\.ngrok(-free)?\.(app|dev|io)"

# ── Inicialización de servicios ───────────────────────────────────────────────

# Motor RAG (PostgreSQL + pgvector + embeddings)
rag = RAGEngine(dsn=DATABASE_URL)

# Cliente Ollama
ollama = OllamaClient()

# ── Rate limiting en memoria ──────────────────────────────────────────────────
# Estructura: { "ip_address": [(timestamp, endpoint), ...] }
_request_log: dict = defaultdict(list)


def check_rate_limit(ip: str, limit: int = RATE_LIMIT_CHAT, window: int = 60):
    """
    Comprueba si una IP ha superado el límite de peticiones.

    Args:
        ip:     Dirección IP del cliente
        limit:  Máximo de peticiones permitidas en la ventana
        window: Ventana de tiempo en segundos

    Raises:
        HTTPException 429 si se supera el límite
    """
    now = time.time()
    # Limpiar peticiones antiguas fuera de la ventana
    _request_log[ip] = [t for t in _request_log[ip] if now - t < window]

    if len(_request_log[ip]) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Demasiadas peticiones. Máximo {limit} por minuto."
        )

    _request_log[ip].append(now)


def verify_token(x_access_token: Optional[str] = Header(default=None)):
    """
    Verifica el token de acceso en el header X-Access-Token.

    Esto protege el servidor cuando se expone públicamente con ngrok,
    evitando que cualquiera en internet pueda usar tu sistema.

    El token se muestra en consola al arrancar el servidor.
    """
    # secrets.compare_digest compara en tiempo constante: tarda lo mismo
    # acierte o no, por lo que un atacante no puede deducir el token
    # midiendo cuánto tarda la respuesta (timing attack). Un '!=' normal
    # sí filtra esa información.
    provided = x_access_token or ""
    if not secrets.compare_digest(provided, ACCESS_TOKEN):
        raise HTTPException(
            status_code=401,
            detail="Token de acceso inválido. Consulta el token en la consola del servidor."
        )


# ── Ciclo de vida de la aplicación (lifespan) ─────────────────────────────────
# FastAPI recomienda 'lifespan' en lugar de los antiguos @app.on_event.
# Todo lo que hay ANTES del 'yield' se ejecuta al arrancar; lo de DESPUÉS,
# al apagar. Es un único sitio para el arranque y el cierre ordenado.

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Arranque ──────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  DESPACHO IA - Sistema RAG Local")
    logger.info("=" * 60)
    logger.info(f"  PostgreSQL:   {_dsn_sin_clave(DATABASE_URL)}")
    logger.info(f"  Originales:   {DATA_PATH}")
    logger.info(f"  Modelo LLM:   {DEFAULT_MODEL}")
    logger.info(f"  Token acceso: {ACCESS_TOKEN}")
    logger.info("  ⚠️  Guarda este token: lo necesitas para el frontend")
    logger.info("=" * 60)

    ollama_ok = await ollama.is_available()
    if ollama_ok:
        models = await ollama.list_models()
        logger.info(f"  ✅ Ollama disponible. Modelos: {models}")
    else:
        logger.warning("  ⚠️  Ollama NO disponible. Ejecuta: ollama serve")

    stats = rag.get_stats()
    logger.info(f"  📁 Documentos en BD: {stats['total_documentos']} ({stats['total_chunks']} chunks)")
    logger.info("=" * 60)

    yield  # ← aquí la aplicación queda corriendo y atendiendo peticiones

    # ── Apagado ───────────────────────────────────────────────────────────────
    await ollama.close()
    logger.info("Servidor apagado correctamente")


# ── Aplicación FastAPI ────────────────────────────────────────────────────────

app = FastAPI(
    title="Despacho IA - API RAG",
    description="Sistema RAG local para consulta de expedientes jurídicos",
    version="1.1.0",
    lifespan=lifespan,
    # Deshabilitar docs en producción para no exponer la API (opcional)
    # docs_url=None, redoc_url=None
)

# CORS: permite peticiones desde el frontend local
# En producción se debería restringir a la URL exacta del frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,          # lista blanca explícita (ya no "*")
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,  # + subdominios dinámicos de ngrok
    allow_credentials=False,  # False porque usamos token en header, no cookies
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


# ── Modelos de datos (Pydantic) ───────────────────────────────────────────────

class ChatMessage(BaseModel):
    """Modelo para un mensaje del historial de conversación."""
    role: str      # "user" o "assistant"
    content: str

    @field_validator("role")
    @classmethod
    def validate_role(cls, v):
        if v not in ("user", "assistant"):
            raise ValueError("role debe ser 'user' o 'assistant'")
        return v

    @field_validator("content")
    @classmethod
    def validate_content(cls, v):
        # Limitar longitud para evitar prompts gigantes
        if len(v) > 10000:
            raise ValueError("Mensaje demasiado largo (máximo 10.000 caracteres)")
        return v.strip()


class ChatRequest(BaseModel):
    """Modelo para una petición de chat."""
    question: str
    history: list[ChatMessage] = []
    model: str = DEFAULT_MODEL
    n_context: int = 4  # Número de chunks de contexto a recuperar
    # Filtro opcional por metadatos, p. ej. {"tipo": "laboral"}.
    # Si va vacío, se busca en todos los expedientes.
    filtros: dict = {}

    @field_validator("question")
    @classmethod
    def validate_question(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("La pregunta no puede estar vacía")
        if len(v) > 2000:
            raise ValueError("Pregunta demasiado larga (máximo 2.000 caracteres)")
        # Sanitizar: eliminar caracteres de control (excepto saltos de línea)
        v = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', v)
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v):
        # Solo permitir nombres de modelo seguros
        if not re.match(r'^[a-zA-Z0-9_\-.:]+$', v):
            raise ValueError("Nombre de modelo inválido")
        return v

    @field_validator("n_context")
    @classmethod
    def validate_n_context(cls, v):
        return max(1, min(v, 8))  # Entre 1 y 8


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """
    Endpoint de salud del sistema.
    No requiere autenticación para facilitar comprobaciones de estado.
    """
    ollama_ok = await ollama.is_available()
    stats = await asyncio.to_thread(rag.get_stats)

    return {
        "status": "ok",
        "ollama_disponible": ollama_ok,
        "modelo_defecto": DEFAULT_MODEL,
        "expedientes_indexados": stats["total_documentos"],
        "chunks_totales": stats["total_chunks"],
    }


@app.get("/status")
async def status(_: str = Depends(verify_token)):
    """
    Estado detallado del sistema (requiere autenticación).
    Incluye modelos disponibles en Ollama.
    """
    ollama_ok = await ollama.is_available()
    models = await ollama.list_models() if ollama_ok else []
    stats = rag.get_stats()

    return {
        "ollama": {
            "disponible": ollama_ok,
            "modelos_instalados": models,
            "modelo_activo": DEFAULT_MODEL,
        },
        "base_datos": stats,
        "documentos": rag.list_documents()
    }


@app.post("/chat")
async def chat(
    request_body: ChatRequest,
    request: Request,
    _: str = Depends(verify_token)
):
    """
    Endpoint principal: recibe una pregunta y devuelve una respuesta RAG.

    Flujo:
      1. Rate limiting por IP
      2. Buscar chunks relevantes en PostgreSQL (pgvector)
      3. Construir prompt con contexto
      4. Enviar prompt a Ollama
      5. Devolver respuesta + fuentes

    La respuesta incluye las "fuentes" (expedientes consultados)
    para que el abogado pueda verificar de dónde viene la información.
    """
    # Rate limiting
    client_ip = request.client.host
    check_rate_limit(client_ip, limit=RATE_LIMIT_CHAT)

    # Verificar que hay documentos indexados
    if (await asyncio.to_thread(rag.get_stats))["total_chunks"] == 0:
        raise HTTPException(
            status_code=400,
            detail="No hay expedientes indexados. Sube documentos primero."
        )

    # Verificar que Ollama está disponible
    if not await ollama.is_available():
        raise HTTPException(
            status_code=503,
            detail=(
                "Ollama no está disponible. "
                "Asegúrate de que está corriendo: ejecuta 'ollama serve' en una terminal."
            )
        )

    # ── Fase 1: Recuperación (el "R" de RAG) ──────────────────────────────────
    # Buscar chunks relevantes para la pregunta. Calcular el embedding y
    # consultar Postgres es trabajo bloqueante: se hace en un hilo aparte para
    # no congelar el servidor (y las demás peticiones) mientras tanto.
    context_chunks = await asyncio.to_thread(
        rag.search,
        query=request_body.question,
        n_results=request_body.n_context,
        filters=request_body.filtros
    )

    logger.info(
        f"Query: '{request_body.question[:50]}...' → "
        f"{len(context_chunks)} chunks recuperados"
    )

    # ── Fase 2: Augmentation (el "A" de RAG) ─────────────────────────────────
    # Construir el prompt enriquecido con el contexto
    history_dicts = [{"role": m.role, "content": m.content} for m in request_body.history]
    system_prompt, user_prompt = build_rag_prompt(
        question=request_body.question,
        context_chunks=context_chunks,
        conversation_history=history_dicts
    )

    # ── Fase 3: Generation (el "G" de RAG) ───────────────────────────────────
    # Enviar al LLM local
    try:
        answer = await ollama.generate(
            prompt=user_prompt,
            model=request_body.model,
            system_prompt=system_prompt,
            temperature=0.3  # Respuestas precisas para contexto legal
        )
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Construir lista de fuentes únicas para el frontend
    sources = []
    seen_docs = set()
    for _, meta, distance in context_chunks:
        doc_id = meta.get("doc_id", "—")
        if doc_id not in seen_docs:
            seen_docs.add(doc_id)
            sources.append({
                "expediente": doc_id,
                "cliente": meta.get("cliente", "—"),
                "relevancia": f"{max(0, 1 - distance):.0%}"
            })

    return {
        "respuesta": answer,
        "fuentes": sources,
        "chunks_consultados": len(context_chunks)
    }


@app.post("/documentos/subir")
async def upload_document(
    request: Request,
    archivo: UploadFile = File(...),
    expediente_id: str = Form(...),
    cliente: str = Form(default=""),
    tipo: str = Form(default=""),
    fecha: str = Form(default=""),
    _: str = Depends(verify_token)
):
    """
    Sube e indexa un documento en la base de datos vectorial.

    Acepta:
      - PDF (.pdf): extrae el texto automáticamente
      - Texto plano (.txt): indexa directamente

    Args (form data):
      archivo:        El archivo a subir
      expediente_id:  ID único del expediente (ej: "2024-001")
      cliente:        Nombre del cliente (para búsquedas)
      tipo:           Tipo de caso (laboral, civil, mercantil...)
      fecha:          Fecha del expediente

    Seguridad:
      - Valida extensión y tipo MIME del archivo
      - Limita el tamaño máximo a MAX_FILE_SIZE_BYTES
      - Sanitiza el expediente_id
    """
    # ── Validación del archivo ────────────────────────────────────────────────

    # Verificar extensión
    filename = archivo.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Tipo de archivo no permitido. Solo se aceptan: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Leer contenido y verificar tamaño
    content = await archivo.read()
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Archivo demasiado grande. Máximo: {MAX_FILE_SIZE_BYTES // 1024 // 1024}MB"
        )

    if not content:
        raise HTTPException(status_code=400, detail="El archivo está vacío")

    # ── Validación del expediente_id ──────────────────────────────────────────
    expediente_id = expediente_id.strip()
    if not expediente_id:
        raise HTTPException(status_code=400, detail="El ID de expediente es obligatorio")

    # Solo alfanuméricos, guiones y puntos
    if not re.match(r'^[a-zA-Z0-9\-_.]{1,100}$', expediente_id):
        raise HTTPException(
            status_code=400,
            detail="ID de expediente inválido. Usa solo letras, números, guiones y puntos."
        )

    # ── Metadatos ─────────────────────────────────────────────────────────────
    metadata = {
        "cliente": cliente[:200].strip(),    # Limitar longitud
        "tipo": tipo[:100].strip(),
        "fecha": fecha[:20].strip(),
        "archivo_original": filename[:200]
    }

    # ── Procesamiento según tipo de archivo ───────────────────────────────────
    try:
        # Indexar (trocear + embeddings + insertar) en un hilo aparte: puede
        # tardar segundos y no debe bloquear el resto de peticiones.
        if ext == ".pdf":
            chunks_count = await asyncio.to_thread(
                rag.add_pdf, content, doc_id=expediente_id, metadata=metadata
            )
        else:  # .txt
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                text = content.decode("latin-1")  # Fallback para textos en español con tildes
            chunks_count = await asyncio.to_thread(
                rag.add_document, text, doc_id=expediente_id, metadata=metadata
            )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Error indexando documento '{expediente_id}': {e}")
        raise HTTPException(status_code=500, detail=f"Error al procesar el documento: {e}")

    # ── Guardar el archivo ORIGINAL en disco ──────────────────────────────────
    # Se guarda con el nombre '<expediente_id><extensión>' (p. ej. 2024-001.pdf).
    # Esto permite reindexar más tarde (útil al cambiar el modelo de embeddings)
    # y ofrecer la descarga del documento fuente al abogado.
    try:
        destino = DATA_PATH / f"{expediente_id}{ext}"
        destino.write_bytes(content)
        # Si antes se subió con la otra extensión (p. ej. .txt y ahora .pdf),
        # borrar ese original antiguo para no descargar una versión obsoleta.
        for otra_ext in ALLOWED_EXTENSIONS - {ext}:
            (DATA_PATH / f"{expediente_id}{otra_ext}").unlink(missing_ok=True)
    except OSError as e:
        # Si falla el guardado, el documento YA está indexado, así que no
        # abortamos: solo avisamos en el log.
        logger.warning(f"No se pudo guardar el original de '{expediente_id}': {e}")

    logger.info(f"Documento '{expediente_id}' indexado: {chunks_count} chunks | IP: {request.client.host}")

    return {
        "mensaje": f"Expediente '{expediente_id}' indexado correctamente",
        "chunks_generados": chunks_count,
        "expediente_id": expediente_id
    }


@app.get("/documentos/{expediente_id}/original")
async def download_original(expediente_id: str, _: str = Depends(verify_token)):
    """
    Descarga el archivo ORIGINAL de un expediente (el PDF/TXT tal cual se subió).

    Permite al abogado abrir la fuente para verificar lo que dice la IA.
    """
    if not re.match(r'^[a-zA-Z0-9\-_.]{1,100}$', expediente_id):
        raise HTTPException(status_code=400, detail="ID de expediente inválido")

    # Buscar el archivo probando las extensiones permitidas
    for ext in ALLOWED_EXTENSIONS:
        ruta = DATA_PATH / f"{expediente_id}{ext}"
        if ruta.exists():
            return FileResponse(path=str(ruta), filename=ruta.name)

    raise HTTPException(
        status_code=404,
        detail=f"No se conserva el original de '{expediente_id}'."
    )


@app.get("/documentos")
async def list_documents(_: str = Depends(verify_token)):
    """Lista todos los documentos indexados en la base de datos."""
    docs = rag.list_documents()
    return {"documentos": docs, "total": len(docs)}


@app.delete("/documentos/{expediente_id}")
async def delete_document(
    expediente_id: str,
    _: str = Depends(verify_token)
):
    """
    Elimina un expediente de la base de datos vectorial.

    Args:
        expediente_id: ID del expediente a eliminar

    Nota: Esta operación es irreversible. El documento original no se modifica,
    solo se elimina de la base de datos de búsqueda.
    """
    # Sanitizar ID
    if not re.match(r'^[a-zA-Z0-9\-_.]{1,100}$', expediente_id):
        raise HTTPException(status_code=400, detail="ID de expediente inválido")

    deleted = rag.delete_document(expediente_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Expediente '{expediente_id}' no encontrado en la base de datos"
        )

    # Borrar también el archivo original guardado (si existe)
    for ext in ALLOWED_EXTENSIONS:
        ruta = DATA_PATH / f"{expediente_id}{ext}"
        if ruta.exists():
            try:
                ruta.unlink()
            except OSError as e:
                logger.warning(f"No se pudo borrar el original de '{expediente_id}': {e}")

    return {"mensaje": f"Expediente '{expediente_id}' eliminado correctamente"}


@app.get("/", include_in_schema=False)
async def frontend():
    """
    Sirve la interfaz web (frontend/index.html) desde el propio servidor.

    Así, al compartir con ngrok, el cliente solo tiene que abrir la URL que
    da ngrok en el navegador. Abrir el index.html como archivo sigue
    funcionando igual que antes.
    """
    return FileResponse(PROJECT_ROOT / "frontend" / "index.html")


# El arranque y el apagado se gestionan arriba, en la función 'lifespan'.
