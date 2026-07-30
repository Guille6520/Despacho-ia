# ⚖️ Despacho IA — Sistema RAG Jurídico Local

**100% local. Ningún dato sale de tu red. GDPR compliant.**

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
- Descarga Ollama: https://ollama.ai
- En terminal: `ollama pull qwen3:8b`

### 2. PostgreSQL + pgvector
- Instala PostgreSQL (https://www.postgresql.org) y la extensión pgvector.
- Crea la base de datos (desde TablePlus o psql): `CREATE DATABASE despacho_ia;`
- Activa la extensión: `CREATE EXTENSION IF NOT EXISTS vector;`
  (o ejecuta `schema.sql`, que además crea la tabla y los índices)
- Copia `.env.example` a `.env` y pon tu `DATABASE_URL`.

### 3. Python 3.10+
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

1. Abre `frontend/index.html` en el navegador
2. Click en ⚙ CONFIG → introduce URL (`http://localhost:8000`) y el token que aparece en consola
3. Sube expedientes (PDF o TXT) desde el panel lateral
4. Haz preguntas en lenguaje natural

---

## Compartir con cliente (ngrok)

Con el servidor corriendo, en otra terminal:
```bash
ngrok http 8000
# Te da: https://abc123.ngrok-free.app
```
El cliente entra a esa URL. El token es el mismo del servidor.

---

## Estructura
```
despacho-ia/
├── arrancar.sh / arrancar.bat
├── requirements.txt
├── schema.sql           # Tabla + índices de Postgres (para TablePlus/psql)
├── backend/
│   ├── main.py          # API FastAPI + seguridad
│   ├── rag_engine.py    # PostgreSQL + pgvector + embeddings
│   ├── ollama_client.py # Cliente LLM local
│   └── test_rag.py      # Tests
├── frontend/
│   └── index.html       # UI completa
└── datos/expedientes/   # Archivos originales subidos (confidenciales)
```
Los vectores se guardan en tu PostgreSQL, no en un archivo del proyecto.

## Búsqueda semántica (embeddings reales)
La búsqueda usa un modelo neuronal multilingüe (`sentence-transformers`),
no coincidencia de palabras clave. Entiende sinónimos: preguntar por
"despido" encuentra expedientes que hablan de "extinción de contrato".
Puedes filtrar por metadatos (tipo, cliente) enviando `filtros` en `/chat`.

## Archivos originales
Cada documento que subes se guarda en `datos/expedientes/`. Sirve para
reindexar si cambias de modelo y para descargar la fuente desde
`GET /documentos/{id}/original`. Esa carpeta es confidencial y está en
`.gitignore`: nunca se sube al repositorio.

## Seguridad implementada
- Token de acceso **estable** (se guarda en `.access_token` o vía `.env`)
- Comparación del token en tiempo constante (`compare_digest`)
- CORS restringido a localhost + subdominios de ngrok (ya no `*`)
- Rate limiting: 20 req/min por IP
- Validación estricta de archivos (solo PDF/TXT, máx 20MB)
- Sanitización de todos los inputs
- Sin logs de contenido de documentos

## Hardware mínimo
- RAM: 8GB (16GB recomendado)
- Disco: 10GB libres
- GPU: opcional (con GPU NVIDIA: 10x más rápido)
