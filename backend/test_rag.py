"""
test_rag.py
===========
Tests básicos del motor RAG sobre PostgreSQL + pgvector.

Los de troceado no necesitan nada más que psycopg y numpy instalados. Los de
ingesta y búsqueda necesitan una base de datos Postgres accesible: se toma de
la variable de entorno DATABASE_URL; si no está o no se puede conectar, esos
tests se SALTAN (no fallan). Para no depender de descargar el modelo real de
embeddings (~1.1GB), se sustituye por uno falso pero determinista con la
misma dimensión (EMBEDDING_DIM, 768 por defecto).

Ejecutar:
    pip install -r requirements-dev.txt
    pytest backend -v
    DATABASE_URL=postgresql://postgres:postgres@localhost:5432/despacho_ia pytest backend -v

Consejo: usa una tabla de test (PG_TABLE=chunks_test) para no tocar tus datos:
    PG_TABLE=chunks_test DATABASE_URL=... pytest -v
"""

import os
import math

import pytest

# rag_engine importa psycopg; sin él (o sin numpy) se saltan estos tests.
pytest.importorskip("psycopg")
np = pytest.importorskip("numpy")

# Usar una tabla separada para los tests por defecto (no pisar datos reales)
os.environ.setdefault("PG_TABLE", "chunks_test")

import rag_engine
from rag_engine import RAGEngine, _split_into_chunks

DATABASE_URL = os.getenv("DATABASE_URL")


# ─────────────────────────────────────────────────────────────────────────────
# Modelo de embeddings FALSO de 384 dimensiones (determinista, sin red)
# ─────────────────────────────────────────────────────────────────────────────

class _FakeModel:
    DIM = rag_engine.EMBEDDING_DIM  # 768, para casar con la columna vector(768)

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        vectors = []
        for text in texts:
            vec = [0.0] * self.DIM
            for word in text.lower().split():
                vec[hash(word) % self.DIM] += 1.0
            if normalize_embeddings:
                norm = math.sqrt(sum(x * x for x in vec)) or 1.0
                vec = [x / norm for x in vec]
            vectors.append(vec)
        return np.array(vectors)


@pytest.fixture(autouse=True)
def _fake_embeddings(monkeypatch):
    monkeypatch.setattr(rag_engine, "_model", _FakeModel())
    yield


@pytest.fixture
def engine():
    """RAGEngine sobre la BD real; limpia la tabla de test antes de cada test."""
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL no definida; se omiten los tests de Postgres")
    try:
        eng = RAGEngine(dsn=DATABASE_URL)
    except Exception as e:  # p. ej. no hay servidor Postgres
        pytest.skip(f"No se pudo conectar a Postgres: {e}")

    # Vaciar la tabla para partir de cero
    import psycopg
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(f"TRUNCATE TABLE {rag_engine.TABLE_NAME};")
    return eng


# ─────────────────────────────────────────────────────────────────────────────
# Tests de troceado (chunking) — no necesitan base de datos
# ─────────────────────────────────────────────────────────────────────────────

def test_chunking_texto_corto_es_un_solo_chunk():
    assert len(_split_into_chunks("Texto breve de una sola línea.")) == 1


def test_chunking_texto_largo_se_divide():
    chunks = _split_into_chunks("palabra " * 500, chunk_size=800, overlap=150)
    assert len(chunks) > 1


def test_chunking_texto_vacio_devuelve_lista_vacia():
    assert _split_into_chunks("   ") == []


# ─────────────────────────────────────────────────────────────────────────────
# Tests de ingesta y búsqueda — necesitan Postgres + pgvector
# ─────────────────────────────────────────────────────────────────────────────

def test_ingesta_devuelve_numero_de_chunks(engine):
    n = engine.add_document("Contenido del expediente de prueba.", doc_id="exp-1")
    assert n >= 1
    assert engine.get_stats()["total_documentos"] == 1


def test_busqueda_recupera_el_documento_relevante(engine):
    engine.add_document("caso de despido improcedente en la empresa", doc_id="laboral-1",
                        metadata={"tipo": "laboral"})
    engine.add_document("contrato de compraventa de un inmueble", doc_id="civil-1",
                        metadata={"tipo": "civil"})

    resultados = engine.search("despido improcedente empresa", n_results=1)
    assert len(resultados) == 1
    _texto, meta, _distancia = resultados[0]
    assert meta["doc_id"] == "laboral-1"


def test_busqueda_con_filtro_de_metadatos(engine):
    engine.add_document("reclamación laboral", doc_id="lab", metadata={"tipo": "laboral"})
    engine.add_document("herencia y testamento", doc_id="civ", metadata={"tipo": "civil"})

    resultados = engine.search("reclamación", n_results=5, filters={"tipo": "civil"})
    ids = {meta["doc_id"] for _, meta, _ in resultados}
    assert "lab" not in ids  # el filtro excluye lo laboral


def test_resubir_documento_reemplaza_chunks(engine):
    engine.add_document("versión uno del documento", doc_id="dup")
    engine.add_document("versión dos del documento", doc_id="dup")
    assert engine.get_stats()["total_documentos"] == 1  # no se duplica


def test_borrado_elimina_el_documento(engine):
    engine.add_document("algo que borrar", doc_id="temp")
    assert engine.delete_document("temp") is True
    assert engine.get_stats()["total_documentos"] == 0
    assert engine.delete_document("no-existe") is False
