# ============================================================
# CONFIGURACIÓN COMÚN
# El modelo se elige con OPEN_MODEL_ID / OPEN_MODEL_REVISION (.env).
# El resto de parámetros está fijado en config/experimento.json.
# ============================================================

import json
import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

EXPERIMENTO = json.loads((RAIZ / "config" / "experimento.json").read_text(encoding="utf-8"))
CHAT_TEMPLATE_KWARGS = EXPERIMENTO["modelo"]["chat_template_kwargs"]  # enable_thinking=False
GENERACION = {k: v for k, v in EXPERIMENTO["generacion"].items() if not k.startswith("_")}
LORA = EXPERIMENTO["lora"]
ENTRENAMIENTO = {k: v for k, v in EXPERIMENTO["entrenamiento"].items() if not k.startswith("_")}

CARPETA_DATOS = RAIZ / "datos"
CARPETA_RESULTADOS = RAIZ / "resultados"
CARPETA_MODELOS = RAIZ / "modelos"


def model_id():
    return os.getenv("OPEN_MODEL_ID") or "Qwen/Qwen3-0.6B"


def model_revision():
    """Commit exacto del Hub: fija pesos y tokenizer para todas las condiciones."""
    return os.getenv("OPEN_MODEL_REVISION") or None


def cargar_split(nombre):
    ruta = CARPETA_DATOS / f"{nombre}.jsonl"
    return [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines() if linea.strip()]
