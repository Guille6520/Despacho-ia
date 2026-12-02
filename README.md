# ⚖️ Despacho IA — Sistema RAG Jurídico Local

[![CI](https://github.com/Guille6520/Despacho-ia/actions/workflows/ci.yml/badge.svg)](https://github.com/Guille6520/Despacho-ia/actions/workflows/ci.yml)

**Los expedientes, la base de datos y el modelo de IA se quedan en el equipo
del despacho.** Ninguna consulta se envía a un servicio de IA externo. Si
compartes el acceso con ngrok, el tráfico entre el cliente y tu equipo pasa
por los servidores de ngrok (cifrado con HTTPS). Esto ayuda a cumplir la
normativa de protección de datos, pero no la garantiza por sí solo.

![Demostración: configurar el token, subir un expediente, preguntar y ver la respuesta con su fuente](docs/demo.gif)

*Grabación de la aplicación real en un portátil sin GPU, con qwen3:8b y expedientes ficticios. La respuesta tardó unos 70 s y esa espera se ha recortado. Vídeo en [docs/demo.mp4](docs/demo.mp4).*

## Arquitectura
```
[Frontend HTML] → [FastAPI Backend] → [PostgreSQL + pgvector]  (búsqueda)
                          │
                          └────────→ [Ollama LLM local]         (respuesta)
      ↑
  [ngrok] ← enlace público temporal para el cliente
```
Los vectores viven en PostgreSQL (extensión pgvector), así que puedes
abrir e inspeccionar los datos con **TablePlus** como cualquier tabla SQL.

## Instalación (una sola vez)

### 1. Instalar Ollama + modelo
- Descarga Ollama: https://ollama.com
- En terminal: `ollama pull qwen3:8b` (~5 GB)
- Puedes usar otro modelo con `OLLAMA_MODEL` en el `.env` (p. ej.
  `qwen3.5:9b` si tienes 16 GB de RAM o más) o desde ⚙ CONFIG.
- Por defecto se desactiva el "razonamiento" de qwen3 (`OLLAMA_THINK=0`):
  responde más rápido y no se queda sin tokens a mitad de respuesta.

### 2. PostgreSQL + pgvector
- Instala PostgreSQL (https://www.postgresql.org) y la extensión pgvector.
- Crea la base de datos (desde TablePlus o psql): `CREATE DATABASE despacho_ia;`
- Activa la extensión: `CREATE EXTENSION IF NOT EXISTS vector;`
  (o ejecuta `schema.sql`, que además crea la tabla y los índices;
  el índice HNSW necesita pgvector 0.5 o superior)
- Copia `.env.example` a `.env` y pon tu `DATABASE_URL`.

### 3. Python 3.11+
- Descarga: https://python.org
- Instalar deps: `pip install -r requirements.txt`
- ⚠️ La **primera** vez que arranques, se descargará el modelo de embeddings
  E5 multilingüe (~1.1 GB, una sola vez). A partir de ahí funciona 100% offline.

### 4. ngrok (para compartir)
- Descarga: https://ngrok.com/download

---

## Arranque

**Mac/Linux:** `./arrancar.sh`
**Windows:** doble click en `arrancar.bat`

---

## Uso

1. Abre http://localhost:8000 en el navegador (o `frontend/index.html`)
2. Click en ⚙ CONFIG → comprueba la URL (`http://localhost:8000`) e introduce el token que aparece en consola
3. Sube expedientes (PDF o TXT) desde el panel lateral
4. Haz preguntas en lenguaje natural

---

## Compartir con cliente (ngrok)

Con el servidor corriendo, en otra terminal:
```bash
ngrok http 8000
# Te da algo como: https://abc123.ngrok-free.dev
```
El cliente entra a esa URL (ngrok gratuito muestra antes una página de
aviso: hay que pulsar "Visit Site") y pone el token en ⚙ CONFIG. El token
es el mismo del servidor. Recuerda que, mientras el túnel está abierto, las
preguntas, respuestas y documentos que se suban pasan por ngrok.

---

## Estructura
```
despacho-ia/
├── arrancar.sh / arrancar.bat
├── requirements.txt
├── requirements-dev.txt # pytest (tests)
├── .env.example         # Plantilla de configuración (cópiala a .env)
├── schema.sql           # Tabla + índices de Postgres (para TablePlus/psql)
├── backend/
│   ├── main.py          # API FastAPI + seguridad
│   ├── rag_engine.py    # PostgreSQL + pgvector + embeddings
│   ├── ollama_client.py # Cliente LLM local
│   ├── test_rag.py      # Tests del motor RAG (los de Postgres necesitan DATABASE_URL)
│   └── test_ollama_client.py # Tests del cliente Ollama (sin red)
├── frontend/
│   └── index.html       # UI completa (también se sirve en http://localhost:8000)
└── datos/expedientes/   # Archivos originales subidos (confidenciales)
```
Los vectores se guardan en tu PostgreSQL, no en un archivo del proyecto.

## Búsqueda semántica (embeddings reales)
La búsqueda usa un modelo neuronal multilingüe (`sentence-transformers`),
no coincidencia de palabras clave. Entiende sinónimos: preguntar por
"despido" encuentra expedientes que hablan de "extinción de contrato".
Puedes filtrar por metadatos (tipo, cliente) enviando `filtros` en `/chat`.

El modelo por defecto es `intfloat/multilingual-e5-base` (768 dimensiones).
Se puede cambiar con `EMBEDDING_MODEL`, `EMBEDDING_DIM` y los prefijos
`EMBEDDING_QUERY_PREFIX` / `EMBEDDING_PASSAGE_PREFIX` (ver `.env.example`).
**Si lo cambias hay que reindexar**: los vectores de un modelo no valen para
otro. Borra la tabla (`DROP TABLE chunks;`), arranca de nuevo y vuelve a subir
los expedientes desde `datos/expedientes/`. Si la dimensión no coincide, el
servidor avisa al arrancar.

## Archivos originales
Cada documento que subes se guarda en `datos/expedientes/`. Sirve para
reindexar si cambias de modelo y para descargar la fuente desde
`GET /documentos/{id}/original`. Esa carpeta es confidencial y está en
`.gitignore`: nunca se sube al repositorio.

## Tests
```bash
pip install -r requirements-dev.txt
pytest backend -v
```
Los tests de Postgres se saltan si no defines `DATABASE_URL` (usan la tabla
`chunks_test`). GitHub Actions ejecuta el resto en cada push.

## Seguridad implementada
- Token de acceso **estable** (se guarda en `.access_token` o vía `.env`)
- Comparación del token en tiempo constante (`compare_digest`)
- CORS restringido a localhost + subdominios de ngrok (ya no `*`)
- Con ngrok, todo va cifrado con HTTPS hasta los servidores de ngrok
- Rate limiting: 20 req/min por IP (con ngrok todas las peticiones llegan
  desde la IP local del túnel, así que el límite es conjunto)
- Validación estricta de archivos (solo PDF/TXT, máx 20MB)
- Sanitización de todos los inputs
- Sin logs de contenido de documentos

## Hardware mínimo
- RAM: 8GB (16GB recomendado)
- Disco: 10GB libres
- GPU: opcional (con GPU NVIDIA: 10x más rápido)
