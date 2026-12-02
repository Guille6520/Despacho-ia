"""
test_ollama_client.py
=====================
Tests del cliente de Ollama y del constructor del prompt RAG.

No necesitan Ollama corriendo: las llamadas HTTP se simulan con
httpx.MockTransport.

Ejecutar:
    pytest backend -v
"""

import asyncio
import json

import httpx
import pytest

import ollama_client
from ollama_client import OllamaClient, build_rag_prompt, _quitar_razonamiento


def _cliente_simulado(handler) -> OllamaClient:
    """OllamaClient cuyo transporte HTTP es una función local (sin red)."""
    cliente = OllamaClient()
    cliente._client = httpx.AsyncClient(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    )
    return cliente


def _generar(cliente: OllamaClient, **kwargs) -> str:
    async def _run():
        try:
            return await cliente.generate(**kwargs)
        finally:
            await cliente.close()
    return asyncio.run(_run())


# ── Prompt RAG ────────────────────────────────────────────────────────────────

def test_prompt_incluye_contexto_expediente_y_pregunta():
    chunks = [("Despido improcedente de 2024.", {"doc_id": "2024-001", "cliente": "ACME"}, 0.2)]
    system, user = build_rag_prompt("¿Qué pasó con ACME?", chunks)
    assert "español" in system
    assert "2024-001" in user and "ACME" in user
    assert "Relevancia: 80%" in user
    assert user.rstrip().endswith("RESPUESTA:")
    assert "¿Qué pasó con ACME?" in user


def test_prompt_sin_contexto_lo_dice():
    _, user = build_rag_prompt("pregunta", [])
    assert "No se encontraron expedientes relevantes" in user


def test_prompt_historial_limitado_a_6_mensajes():
    historial = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i}"}
                 for i in range(10)]
    _, user = build_rag_prompt("pregunta", [], historial)
    assert "msg3" not in user
    assert "msg4" in user and "msg9" in user


# ── Respuesta del LLM ─────────────────────────────────────────────────────────

def test_quitar_razonamiento():
    assert _quitar_razonamiento("<think>\npienso...\n</think>\n\nRespuesta.") == "Respuesta."
    assert _quitar_razonamiento("  Sin razonamiento  ") == "Sin razonamiento"


def test_generate_envia_think_y_opciones_y_devuelve_texto():
    enviado = {}

    def handler(request: httpx.Request) -> httpx.Response:
        enviado.update(json.loads(request.content))
        assert request.url.path == "/api/generate"
        return httpx.Response(200, json={"response": "<think>x</think>Hola."})

    texto = _generar(_cliente_simulado(handler), prompt="p", model="qwen3:8b",
                     system_prompt="s")
    assert texto == "Hola."
    assert enviado["think"] is ollama_client.OLLAMA_THINK
    assert enviado["stream"] is False
    assert enviado["system"] == "s"
    assert enviado["options"]["num_ctx"] == ollama_client.OLLAMA_NUM_CTX


def test_generate_modelo_no_instalado():
    def handler(request):
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(RuntimeError, match="ollama pull"):
        _generar(_cliente_simulado(handler), prompt="p", model="no-existe")


def test_generate_error_de_ollama_con_mensaje():
    def handler(request):
        return httpx.Response(500, json={"error": "out of memory"})

    with pytest.raises(RuntimeError, match="out of memory"):
        _generar(_cliente_simulado(handler), prompt="p")


def test_generate_sin_conexion():
    def handler(request):
        raise httpx.ConnectError("sin conexión", request=request)

    with pytest.raises(ConnectionError):
        _generar(_cliente_simulado(handler), prompt="p")


def test_is_available():
    async def _run(handler):
        cliente = _cliente_simulado(handler)
        try:
            return await cliente.is_available()
        finally:
            await cliente.close()

    assert asyncio.run(_run(lambda r: httpx.Response(200, json={"models": []}))) is True

    def caido(request):
        raise httpx.ConnectError("caído", request=request)
    assert asyncio.run(_run(caido)) is False
