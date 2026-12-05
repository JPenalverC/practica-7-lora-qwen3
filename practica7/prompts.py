# ============================================================
# MENSAJES PARA EL MODELO
#   - basico : instrucciones básicas + incidencia (modelo base y LoRA)
#   - fewshot: instrucciones básicas + ejemplos del TRAIN + incidencia
# ============================================================

import json

from practica7.config import RAIZ, cargar_split
from practica7.esquema import a_json

INSTRUCCIONES_BASICAS = (RAIZ / "prompts" / "basico.txt").read_text(encoding="utf-8").strip()


def mensajes_basicos(incidencia):
    return [
        {"role": "system", "content": INSTRUCCIONES_BASICAS},
        {"role": "user", "content": incidencia},
    ]


def respuesta_esperada(ejemplo):
    """JSON objetivo que aprende el modelo ajustado."""
    return a_json(ejemplo["categoria"], ejemplo["prioridad"], ejemplo["respuesta"])


def cargar_fewshot(version=None):
    """Ids de los ejemplos few-shot (todos del entrenamiento) de la versión indicada o la congelada."""
    config = json.loads((RAIZ / "prompts" / "fewshot.json").read_text(encoding="utf-8"))
    version = version or config["congelada"]
    ids = config["versiones"][version]["ids"]

    train = {e["id"]: e for e in cargar_split("train")}
    faltan = [i for i in ids if i not in train]
    if faltan:
        raise ValueError(f"Los ejemplos few-shot deben salir del entrenamiento: {faltan}")
    return version, [train[i] for i in ids]


def mensajes_fewshot(incidencia, ejemplos):
    mensajes = [{"role": "system", "content": INSTRUCCIONES_BASICAS}]
    for ejemplo in ejemplos:
        mensajes.append({"role": "user", "content": ejemplo["incidencia"]})
        mensajes.append({"role": "assistant", "content": respuesta_esperada(ejemplo)})
    mensajes.append({"role": "user", "content": incidencia})
    return mensajes
