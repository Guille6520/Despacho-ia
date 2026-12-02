"""
rag_engine.py
=============
Motor RAG (Retrieval-Augmented Generation) del sistema.

Almacena y busca sobre PostgreSQL + pgvector (en vez de ChromaDB), para
poder inspeccionar y consultar los datos con TablePlus como cualquier otra
tabla SQL.

Responsabilidades:
  1. Convertir documentos de texto/PDF en "chunks" manejables
  2. Generar embeddings (vectores numéricos) de cada chunk
  3. Almacenar esos vectores en una tabla de Postgres (columna vector(768))
  4. Dada una pregunta, recuperar los chunks más relevantes por distancia
     coseno usando el operador <=> de pgvector

¿Qué es un embedding?
  Transforma texto en un vector de números. Textos con significado parecido
  producen vectores "cercanos". Ej: "despido" ≈ "extinción de contrato".

¿Por qué PostgreSQL + pgvector?
  Postgres es una base de datos estándar que puedes abrir en TablePlus,
  hacer backups, y consultar con SQL normal. pgvector añade el tipo 'vector'
  y la búsqueda por similitud, todo dentro del mismo Postgres y en local.
"""

import os
import re
import io
import logging
from typing import List, Tuple, Optional

import psycopg

# ── Configuración de logging ──────────────────────────────────────────────────
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  FUNCIÓN DE EMBEDDING
#     Modelo neuronal multilingüe (sentence-transformers) que corre 100% en
#     local: se descarga una vez y luego no toca la red. Entiende sinónimos.
# ─────────────────────────────────────────────────────────────────────────────

# Nombre del modelo. E5 multilingüe (~1.1GB), muy bueno recuperando en
# español. Requiere prefijos "query:" / "passage:" (ver más abajo).
# Se puede cambiar con EMBEDDING_MODEL en el .env, pero entonces hay que
# ajustar también EMBEDDING_DIM (y los prefijos si el modelo usa otros) y
# REINDEXAR: los vectores de un modelo no sirven para otro.
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-base"
)

# Dimensión que produce ese modelo (768). DEBE coincidir con la columna
# vector(768) de la tabla en Postgres (ver schema.sql).
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))

# Prefijos que el modelo espera delante de la pregunta y de cada fragmento.
# Los de E5 son "query: " y "passage: ". Otros modelos usan otros (o ninguno,
# como bge-m3: deja ambos vacíos).
QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX", "query: ")
PASSAGE_PREFIX = os.getenv("EMBEDDING_PASSAGE_PREFIX", "passage: ")

# Caché del modelo cargado (singleton): cargarlo tarda y ocupa RAM, así que
# se hace una sola vez.
_model = None


def _get_model():
    """
    Carga (perezosamente) el modelo de embeddings y lo cachea.

    "Perezosamente" (lazy) = no se carga al importar el módulo, sino la primera
    vez que se necesita de verdad. Así el servidor arranca rápido.
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Cargando modelo de embeddings '{EMBEDDING_MODEL_NAME}'...")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Modelo de embeddings cargado.")
    return _model


def _embed_batch(texts: List[str]) -> List[List[float]]:
    """
    (interno) Codifica una lista de textos TAL CUAL, sin prefijos, en una
    sola pasada (batch), mucho más rápido que uno a uno.

    Returns:
        Lista de vectores (uno por texto); cada vector es lista de floats.
    """
    model = _get_model()
    # normalize_embeddings=True → cada vector queda de longitud 1 (L2). Con
    # vectores normalizados, la distancia coseno queda bien acotada.
    embeddings = model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    return embeddings.tolist()


# Los modelos E5 se entrenan con prefijos y los NECESITAN para rendir bien:
#   - "passage: " delante de cada fragmento que se almacena
#   - "query: "   delante de la pregunta de búsqueda
# Sin estos prefijos la calidad de recuperación cae de forma notable.
# (Configurables con EMBEDDING_PASSAGE_PREFIX / EMBEDDING_QUERY_PREFIX.)

def _embed_passages(texts: List[str]) -> List[List[float]]:
    """Embeddings de los fragmentos a almacenar (prefijo 'passage: ')."""
    return _embed_batch([f"{PASSAGE_PREFIX}{t}" for t in texts])


def _embed_query(text: str) -> List[float]:
    """Embedding de la pregunta de búsqueda (prefijo 'query: ')."""
    return _embed_batch([f"{QUERY_PREFIX}{text}"])[0]


def _vec_literal(vec: List[float]) -> str:
    """
    Convierte un vector de Python en el literal de texto que entiende pgvector:
    [0.12,0.34,...]. Luego en el SQL lo casteamos con ::vector.

    Hacerlo así evita depender del paquete 'pgvector' de Python: solo
    necesitamos que la EXTENSIÓN pgvector esté instalada en Postgres.
    """
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DIVISIÓN DE DOCUMENTOS EN CHUNKS
# ─────────────────────────────────────────────────────────────────────────────

def _split_into_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150
) -> List[str]:
    """
    Divide un texto largo en fragmentos solapados.

    Args:
        text:       Texto completo a dividir
        chunk_size: Caracteres máximos por chunk
        overlap:    Caracteres de solapamiento entre chunks consecutivos
                    (evita cortar frases relevantes por la mitad)

    Returns:
        Lista de strings, cada uno un chunk del documento original.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # Si no es el final, intentar cortar en un punto natural (salto de
        # línea o espacio) para no partir palabras.
        if end < len(text):
            cut = text.rfind("\n", start, end)
            if cut == -1 or cut <= start:
                cut = text.rfind(" ", start, end)
            if cut > start:
                end = cut

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Avanzar con solapamiento
        start = end - overlap if end - overlap > start else end

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 3.  EXTRACTOR DE TEXTO DESDE PDF
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extrae el texto de un PDF dado en bytes.

    Returns:
        Texto extraído (vacío si el PDF es una imagen/escaneado sin OCR).

    Nota de seguridad: pypdf solo lee texto, no ejecuta macros ni scripts.
    """
    import pypdf
    text_parts = []

    try:
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                # Marcador de página para trazabilidad
                text_parts.append(f"[Página {page_num + 1}]\n{page_text}")
    except Exception as e:
        logger.error(f"Error leyendo PDF: {e}")
        raise ValueError(f"No se pudo leer el PDF: {e}")

    full_text = "\n\n".join(text_parts)

    if not full_text.strip():
        raise ValueError(
            "El PDF no contiene texto extraíble. "
            "Si es un PDF escaneado, necesitarías OCR (no incluido)."
        )

    return full_text


# ─────────────────────────────────────────────────────────────────────────────
# 4.  CLASE PRINCIPAL DEL MOTOR RAG (PostgreSQL + pgvector)
# ─────────────────────────────────────────────────────────────────────────────

# Nombre de la tabla donde viven los chunks. Configurable por si quieres
# separar entornos (dev/prod) en la misma base de datos.
TABLE_NAME = os.getenv("PG_TABLE", "chunks")

# Columnas de metadatos por las que se permite filtrar. Es una LISTA BLANCA:
# solo estos nombres pueden ir en el WHERE, así evitamos inyección SQL a
# través de las claves del filtro.
FILTERABLE_COLUMNS = {"doc_id", "cliente", "tipo", "fecha"}


class RAGEngine:
    """
    Motor RAG sobre PostgreSQL + pgvector.

    Uso:
        engine = RAGEngine(dsn="postgresql://user:pass@localhost:5432/despacho_ia")
        engine.add_document("Contenido...", doc_id="exp-001", metadata={...})
        resultados = engine.search("herencia", n_results=3)
    """

    def __init__(self, dsn: str):
        """
        Args:
            dsn: Cadena de conexión de Postgres, p. ej.
                 'postgresql://usuario:clave@localhost:5432/despacho_ia'
        """
        self.dsn = dsn
        # Comprobamos la conexión y creamos la tabla/índices si no existen.
        self._init_schema()
        logger.info("RAGEngine (PostgreSQL + pgvector) iniciado.")
        logger.info(f"Chunks en BD: {self.get_stats()['total_chunks']}")

    # ── Conexión ──────────────────────────────────────────────────────────────
    def _connect(self):
        """
        Abre una conexión nueva en modo autocommit.

        Abrimos una conexión por operación (en vez de mantener una fija): es
        lo más simple y robusto para un servidor de poco tráfico, y evita
        problemas de conexiones "caducadas" o compartidas entre hilos.
        """
        return psycopg.connect(self.dsn, autocommit=True)

    def _init_schema(self):
        """
        Crea la extensión, la tabla y los índices si no existen (idempotente).

        Si el usuario de la BD no tiene permiso para CREATE EXTENSION, se
        ignora el error: se asume que un administrador ya ejecutó schema.sql.
        """
        with self._connect() as conn, conn.cursor() as cur:
            # 1. Extensión pgvector (aporta el tipo 'vector' y el operador <=>)
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            except psycopg.Error as e:
                logger.warning(
                    f"No se pudo crear la extensión pgvector ({e}). "
                    "Asegúrate de haberla instalado (ver schema.sql)."
                )

            # 2. Tabla de chunks. Cada fila = un fragmento de un expediente.
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id            TEXT PRIMARY KEY,
                    doc_id        TEXT NOT NULL,
                    chunk_index   INTEGER NOT NULL,
                    total_chunks  INTEGER NOT NULL,
                    cliente       TEXT DEFAULT '',
                    tipo          TEXT DEFAULT '',
                    fecha         TEXT DEFAULT '',
                    archivo_original TEXT DEFAULT '',
                    content       TEXT NOT NULL,
                    embedding     vector({EMBEDDING_DIM}) NOT NULL,
                    created_at    TIMESTAMPTZ DEFAULT now()
                );
            """)

            # 2b. Si la tabla ya existía con OTRA dimensión (p. ej. se cambió
            #     el modelo de embeddings), avisar claramente en vez de fallar
            #     después con un error críptico al insertar o buscar.
            cur.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = to_regclass(%s) AND attname = 'embedding';",
                (TABLE_NAME,),
            )
            fila = cur.fetchone()
            if fila and fila[0] not in (None, -1) and fila[0] != EMBEDDING_DIM:
                raise RuntimeError(
                    f"La tabla '{TABLE_NAME}' guarda vectores de {fila[0]} "
                    f"dimensiones, pero el modelo configurado produce "
                    f"{EMBEDDING_DIM}. Si has cambiado de modelo de embeddings "
                    "hay que reindexar (ver README)."
                )

            # 3. Índice por doc_id (para listar/borrar rápido)
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {TABLE_NAME}_doc_id_idx "
                f"ON {TABLE_NAME} (doc_id);"
            )

            # 4. Índice vectorial HNSW para búsquedas por similitud rápidas.
            #    vector_cosine_ops = optimizado para distancia coseno (<=>).
            try:
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS {TABLE_NAME}_embedding_idx "
                    f"ON {TABLE_NAME} USING hnsw (embedding vector_cosine_ops);"
                )
            except psycopg.Error as e:
                # HNSW requiere pgvector >= 0.5; si no, se busca igual (sin índice)
                logger.warning(f"No se pudo crear el índice HNSW ({e}).")

    # ── Ingesta ───────────────────────────────────────────────────────────────
    def add_document(self, text: str, doc_id: str, metadata: dict = None) -> int:
        """
        Ingesta un documento: lo trocea, calcula embeddings e inserta en Postgres.

        Si el documento ya existía (mismo doc_id), primero borra sus chunks
        anteriores, de modo que re-subir un expediente lo reemplaza.

        Returns:
            Número de chunks almacenados.
        """
        # Sanitizar doc_id: solo alfanuméricos, guiones, guion bajo y puntos
        safe_id = re.sub(r'[^a-zA-Z0-9\-_.]', '_', doc_id)

        chunks = _split_into_chunks(text)
        if not chunks:
            logger.warning(f"Documento '{safe_id}' vacío, no se almacenó nada")
            # Aun así borramos posibles chunks previos para dejarlo consistente
            self.delete_document(safe_id)
            return 0

        meta = metadata or {}
        # Calcular TODOS los embeddings de una vez (batch = más rápido).
        # Los fragmentos van con prefijo 'passage:' (requisito de E5).
        embeddings = _embed_passages(chunks)

        # Preparar las filas a insertar
        rows = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            rows.append((
                f"{safe_id}__chunk_{i}",           # id
                safe_id,                            # doc_id
                i,                                  # chunk_index
                len(chunks),                        # total_chunks
                str(meta.get("cliente", ""))[:200],
                str(meta.get("tipo", ""))[:100],
                str(meta.get("fecha", ""))[:20],
                str(meta.get("archivo_original", ""))[:200],
                chunk,                              # content
                _vec_literal(emb),                  # embedding (literal ::vector)
            ))

        with self._connect() as conn, conn.cursor() as cur:
            # Borrar chunks previos de este documento (re-subida)
            cur.execute(f"DELETE FROM {TABLE_NAME} WHERE doc_id = %s;", (safe_id,))

            # Insertar en lote. El %s de embedding se castea a ::vector.
            cur.executemany(
                f"""INSERT INTO {TABLE_NAME}
                    (id, doc_id, chunk_index, total_chunks, cliente, tipo,
                     fecha, archivo_original, content, embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector);""",
                rows,
            )

        logger.info(f"Documento '{safe_id}' indexado: {len(chunks)} chunks")
        return len(chunks)

    def add_pdf(self, pdf_bytes: bytes, doc_id: str, metadata: dict = None) -> int:
        """Ingesta un PDF: extrae el texto y llama a add_document."""
        text = extract_text_from_pdf(pdf_bytes)
        return self.add_document(text, doc_id, metadata)

    # ── Búsqueda ──────────────────────────────────────────────────────────────
    def search(
        self,
        query: str,
        n_results: int = 4,
        filters: Optional[dict] = None
    ) -> List[Tuple[str, dict, float]]:
        """
        Busca los chunks más relevantes para una consulta por distancia coseno.

        Args:
            query:     Pregunta en lenguaje natural
            n_results: Máximo de chunks a devolver
            filters:   (Opcional) Filtro por metadatos, p. ej. {"tipo": "laboral"}.
                       Solo se aceptan las columnas de FILTERABLE_COLUMNS.

        Returns:
            Lista de (texto_chunk, metadatos, distancia), de más a menos
            relevante (distancia menor = más similar).
        """
        # La pregunta va con prefijo 'query:' (requisito de E5).
        query_vec = _vec_literal(_embed_query(query))

        # Construir el WHERE a partir de los filtros, usando SOLO columnas de
        # la lista blanca y valores parametrizados (%s) → sin inyección SQL.
        where_sql = ""
        params: list = [query_vec]
        if filters:
            clauses = []
            for key, value in filters.items():
                if key in FILTERABLE_COLUMNS and value not in (None, ""):
                    clauses.append(f"{key} = %s")
                    params.append(str(value))
            if clauses:
                where_sql = "WHERE " + " AND ".join(clauses)

        # El operador <=> devuelve la distancia coseno. Ordenamos ascendente
        # (menor distancia primero) y limitamos a n_results.
        params.append(n_results)
        sql = f"""
            SELECT content, doc_id, cliente, tipo, fecha,
                   chunk_index, total_chunks,
                   embedding <=> %s::vector AS distance
            FROM {TABLE_NAME}
            {where_sql}
            ORDER BY distance ASC
            LIMIT %s;
        """

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            filas = cur.fetchall()

        resultados = []
        for content, doc_id, cliente, tipo, fecha, c_idx, c_tot, distance in filas:
            meta = {
                "doc_id": doc_id,
                "cliente": cliente,
                "tipo": tipo,
                "fecha": fecha,
                "chunk_index": c_idx,
                "total_chunks": c_tot,
            }
            resultados.append((content, meta, float(distance)))
        return resultados

    # ── Listado / borrado / stats ─────────────────────────────────────────────
    def list_documents(self) -> List[dict]:
        """Lista los documentos únicos indexados (agrupando sus chunks)."""
        sql = f"""
            SELECT doc_id,
                   MAX(cliente)      AS cliente,
                   MAX(tipo)         AS tipo,
                   MAX(fecha)        AS fecha,
                   MAX(total_chunks) AS chunks
            FROM {TABLE_NAME}
            GROUP BY doc_id
            ORDER BY doc_id;
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql)
            filas = cur.fetchall()

        return [
            {
                "doc_id": doc_id,
                "cliente": cliente or "—",
                "tipo": tipo or "—",
                "fecha": fecha or "—",
                "chunks": int(chunks or 1),
            }
            for doc_id, cliente, tipo, fecha, chunks in filas
        ]

    def delete_document(self, doc_id: str) -> bool:
        """
        Borra todos los chunks de un documento.

        Returns:
            True si se borró algo, False si no existía.
        """
        safe_id = re.sub(r'[^a-zA-Z0-9\-_.]', '_', doc_id)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"DELETE FROM {TABLE_NAME} WHERE doc_id = %s;", (safe_id,))
            borrados = cur.rowcount
        if borrados:
            logger.info(f"Documento '{safe_id}' eliminado ({borrados} chunks)")
        return borrados > 0

    def get_stats(self) -> dict:
        """Devuelve nº total de chunks y de documentos únicos."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT doc_id) FROM {TABLE_NAME};"
            )
            total_chunks, total_docs = cur.fetchone()
        return {
            "total_chunks": int(total_chunks or 0),
            "total_documentos": int(total_docs or 0),
        }
