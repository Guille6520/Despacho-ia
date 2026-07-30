-- schema.sql
-- ==========
-- Esquema de la base de datos para Despacho IA (PostgreSQL + pgvector).
--
-- Puedes ejecutarlo de dos maneras:
--   1. En TablePlus: abre tu base de datos → SQL Editor → pega esto → Run.
--   2. En terminal:   psql "postgresql://usuario:clave@localhost:5432/despacho_ia" -f schema.sql
--
-- Nota: el backend también crea la tabla y los índices automáticamente al
-- arrancar. Este archivo sirve si prefieres crearlos a mano o si el usuario
-- de la aplicación no tiene permisos para CREATE EXTENSION.

-- 1. Crear la base de datos (ejecútalo conectado a la BD 'postgres').
--    Si ya la creaste desde TablePlus, salta este paso.
-- CREATE DATABASE despacho_ia;

-- 2. Extensión pgvector: añade el tipo 'vector' y los operadores de distancia.
CREATE EXTENSION IF NOT EXISTS vector;

-- 3. Tabla de chunks. Cada fila es un fragmento de un expediente.
--    La dimensión vector(768) DEBE coincidir con el modelo de embeddings
--    (intfloat/multilingual-e5-base → 768).
CREATE TABLE IF NOT EXISTS chunks (
    id               TEXT PRIMARY KEY,       -- p. ej. "2024-001__chunk_3"
    doc_id           TEXT NOT NULL,          -- expediente al que pertenece
    chunk_index      INTEGER NOT NULL,       -- posición del fragmento (0,1,2...)
    total_chunks     INTEGER NOT NULL,       -- nº total de fragmentos del doc
    cliente          TEXT DEFAULT '',
    tipo             TEXT DEFAULT '',        -- laboral, civil, mercantil...
    fecha            TEXT DEFAULT '',
    archivo_original TEXT DEFAULT '',        -- nombre del PDF/TXT subido
    content          TEXT NOT NULL,          -- el texto del fragmento
    embedding        vector(768) NOT NULL,   -- el vector semántico
    created_at       TIMESTAMPTZ DEFAULT now()
);

-- 4. Índice por doc_id: acelera listar y borrar documentos completos.
CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks (doc_id);

-- 5. Índice vectorial HNSW: acelera muchísimo la búsqueda por similitud.
--    vector_cosine_ops = optimizado para el operador de distancia coseno (<=>).
--    Requiere pgvector >= 0.5. Si tu versión es anterior, comenta esta línea
--    (la búsqueda seguirá funcionando, solo que sin índice).
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- ── Consultas útiles para TablePlus ──────────────────────────────────────────
-- Ver documentos indexados y cuántos fragmentos tiene cada uno:
--   SELECT doc_id, MAX(cliente) cliente, MAX(tipo) tipo, COUNT(*) chunks
--   FROM chunks GROUP BY doc_id ORDER BY doc_id;
--
-- Ver los fragmentos de un expediente en orden:
--   SELECT chunk_index, content FROM chunks
--   WHERE doc_id = '2024-001' ORDER BY chunk_index;
