"""
ollama_client.py
================
Cliente para comunicarse con Ollama, el servidor de LLM local.

¿Qué es Ollama?
  Ollama corre modelos de lenguaje (LLaMA 3, Mistral, etc.) en tu propio PC,
  sin enviar datos a ningún servidor externo. Es completamente gratuito y local.

¿Por qué un cliente separado?
  Aísla la lógica de comunicación con el LLM del resto del sistema.
  Si en el futuro quieres cambiar de modelo o proveedor, solo cambias este archivo.

Instalación de Ollama (el usuario lo hace en su PC):
  1. Descargar desde https://ollama.com
  2. En terminal: ollama pull qwen3:8b  (o el modelo que prefieras)
  3. Ollama queda corriendo en http://localhost:11434
"""

import os
import re
import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

# URL base de Ollama (siempre local, nunca sale a internet).
# Se puede cambiar con la variable OLLAMA_URL si Ollama escucha en otro puerto.
OLLAMA_BASE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Ventana de contexto en tokens. 4096 basta para varios expedientes + pregunta;
# súbela (p. ej. 8192) con OLLAMA_NUM_CTX si tienes RAM/VRAM de sobra.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))

# Qwen3 (y otros modelos "con razonamiento") piensan antes de responder si no
# se les dice lo contrario. Ese razonamiento gasta tokens de num_predict y
# tiempo, así que por defecto lo desactivamos (think=false). Ponlo a 1 con
# OLLAMA_THINK=1 si prefieres respuestas más razonadas aunque más lentas.
OLLAMA_THINK = os.getenv("OLLAMA_THINK", "0").strip().lower() in ("1", "true", "si", "sí")

# Versiones antiguas de Ollama devuelven el razonamiento dentro del texto,
# entre etiquetas <think>...</think>. Lo quitamos para no mostrarlo al abogado.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _quitar_razonamiento(texto: str) -> str:
    """Elimina los bloques <think>...</think> de una respuesta del LLM."""
    return _THINK_RE.sub("", texto).strip()


# Timeout en segundos para respuestas del LLM
# Los modelos locales pueden tardar 5-30s según el hardware
OLLAMA_TIMEOUT = 120.0


class OllamaClient:
    """
    Cliente asíncrono para la API de Ollama.

    Métodos principales:
        generate()      → Genera una respuesta completa (blocking)
        is_available()  → Comprueba si Ollama está corriendo
        list_models()   → Lista los modelos instalados
    """

    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url
        # httpx.AsyncClient: cliente HTTP asíncrono, eficiente para FastAPI
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(OLLAMA_TIMEOUT)
        )

    async def is_available(self) -> bool:
        """
        Comprueba si Ollama está corriendo y accesible.

        Returns:
            True si Ollama responde, False si no está iniciado
        """
        try:
            response = await self._client.get("/api/tags", timeout=3.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list:
        """
        Lista los modelos de IA instalados en Ollama.

        Returns:
            Lista de nombres de modelos disponibles (ej: ['mistral', 'llama3'])
        """
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
            data = response.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.error(f"Error listando modelos Ollama: {e}")
            return []

    async def generate(
        self,
        prompt: str,
        model: str = "qwen3:8b",
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
    ) -> str:
        """
        Genera una respuesta del LLM para un prompt dado.

        Args:
            prompt:        La pregunta o instrucción del usuario
            model:         Modelo a usar (debe estar instalado con `ollama pull`)
            system_prompt: Instrucciones de comportamiento del asistente
            temperature:   Creatividad (0.0=determinista, 1.0=muy creativo)
                           Para consultas legales usamos 0.3: preciso pero fluido

        Returns:
            Texto de respuesta del LLM

        Raises:
            ConnectionError:  Si Ollama no está corriendo
            RuntimeError:     Si el modelo no está instalado o hay error interno
        """
        # Construir el payload para la API de Ollama
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,  # False = esperar respuesta completa (más simple)
            # think: activa/desactiva el razonamiento previo de los modelos
            # que lo tienen (qwen3...). En los que no lo tienen, false no hace nada.
            "think": OLLAMA_THINK,
            "options": {
                "temperature": temperature,
                # num_ctx: ventana de contexto en tokens (ver OLLAMA_NUM_CTX)
                "num_ctx": OLLAMA_NUM_CTX,
                # num_predict: máximo de tokens en la respuesta
                "num_predict": 1024,
            }
        }

        # Añadir system prompt si se proporcionó
        if system_prompt:
            payload["system"] = system_prompt

        try:
            logger.info(f"Enviando prompt a Ollama (modelo: {model}, chars: {len(prompt)})")

            response = await self._client.post("/api/generate", json=payload)

            # Si Ollama devuelve error HTTP, informar claramente
            if response.status_code == 404:
                raise RuntimeError(
                    f"Modelo '{model}' no encontrado. "
                    f"Instálalo con: ollama pull {model}"
                )
            if response.is_error:
                # Ollama explica el fallo en el campo "error" del JSON
                try:
                    detalle = response.json().get("error", "")
                except ValueError:
                    detalle = response.text[:200]
                raise RuntimeError(
                    f"Ollama devolvió un error ({response.status_code}): {detalle}"
                )

            data = response.json()
            answer = _quitar_razonamiento(data.get("response", ""))

            logger.info(f"Respuesta recibida: {len(answer)} caracteres")
            return answer

        except httpx.ConnectError:
            raise ConnectionError(
                "No se puede conectar con Ollama. "
                "¿Está iniciado? Ejecuta 'ollama serve' en una terminal."
            )
        except httpx.TimeoutException:
            raise TimeoutError(
                f"Ollama tardó más de {OLLAMA_TIMEOUT}s en responder. "
                "Puede que tu PC esté sobrecargado o el modelo sea muy grande."
            )

    async def close(self):
        """Cierra el cliente HTTP de forma limpia."""
        await self._client.aclose()


# ─────────────────────────────────────────────────────────────────────────────
# CONSTRUCTOR DEL PROMPT RAG
# ─────────────────────────────────────────────────────────────────────────────

def build_rag_prompt(
    question: str,
    context_chunks: list,
    conversation_history: list = None
) -> tuple[str, str]:
    """
    Construye el system prompt y el prompt de usuario para una consulta RAG.

    El prompt RAG incluye:
      1. Instrucciones de comportamiento (system prompt)
      2. Contexto recuperado de la BD vectorial (fragmentos de expedientes)
      3. Historial de conversación (para preguntas de seguimiento)
      4. La pregunta actual del usuario

    Args:
        question:             Pregunta actual del usuario
        context_chunks:       Lista de (texto, metadatos, distancia) del RAG
        conversation_history: Lista de {"role": "user"/"assistant", "content": "..."} previos

    Returns:
        Tupla (system_prompt, user_prompt)
    """

    # ── System Prompt ─────────────────────────────────────────────────────────
    # Define cómo se comporta el asistente
    system_prompt = """Eres un asistente jurídico especializado que ayuda a los abogados 
del despacho a consultar información de expedientes y casos.

REGLAS DE COMPORTAMIENTO:
1. Responde SOLO basándote en los expedientes proporcionados en el contexto
2. Si la información no está en el contexto, di claramente "No tengo información sobre eso en los expedientes disponibles"
3. Cuando cites un caso, menciona siempre el número de expediente
4. Sé preciso, conciso y profesional
5. Responde siempre en español
6. NO inventes datos, fechas, nombres o importes que no estén en el contexto
7. Si se pregunta por estadísticas, analiza TODOS los expedientes del contexto

FORMATO DE RESPUESTAS:
- Respuestas directas y estructuradas
- Usa el número de expediente al referenciar casos
- Para listas de casos, presenta cada uno en una línea separada"""

    # ── Construcción del contexto ─────────────────────────────────────────────
    if context_chunks:
        context_parts = ["EXPEDIENTES RELEVANTES ENCONTRADOS:\n" + "="*50]

        for i, (chunk_text, meta, distance) in enumerate(context_chunks, 1):
            # Calcular score de relevancia (1 - distancia coseno, entre 0 y 1)
            relevance = max(0, 1 - distance)
            doc_id = meta.get("doc_id", "desconocido")
            cliente = meta.get("cliente", "—")

            context_parts.append(
                f"\n[FRAGMENTO {i} | Expediente: {doc_id} | Cliente: {cliente} | "
                f"Relevancia: {relevance:.0%}]\n{chunk_text}\n{'—'*40}"
            )

        context_text = "\n".join(context_parts)
    else:
        context_text = "No se encontraron expedientes relevantes para esta consulta."

    # ── Historial de conversación ─────────────────────────────────────────────
    history_text = ""
    if conversation_history:
        history_parts = ["\nCONVERSACIÓN ANTERIOR:"]
        for msg in conversation_history[-6:]:  # Máximo 3 turnos previos
            role = "Abogado" if msg["role"] == "user" else "Asistente"
            history_parts.append(f"{role}: {msg['content']}")
        history_text = "\n".join(history_parts)

    # ── Prompt final del usuario ──────────────────────────────────────────────
    user_prompt = f"""{context_text}
{history_text}

CONSULTA DEL ABOGADO: {question}

RESPUESTA:"""

    return system_prompt, user_prompt
