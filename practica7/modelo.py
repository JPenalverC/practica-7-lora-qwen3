# ============================================================
# CARGA DEL MODELO Y GENERACIÓN
# Mismo chat template (enable_thinking=False) y mismos parámetros
# de generación para las tres condiciones.
# ============================================================

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from practica7.config import CHAT_TEMPLATE_KWARGS, GENERACION, model_id, model_revision


def dispositivo():
    return "cuda" if torch.cuda.is_available() else "cpu"


def cargar_tokenizer():
    return AutoTokenizer.from_pretrained(model_id(), revision=model_revision())


def cargar_modelo(adaptador=None):
    """Modelo base; si se indica un adaptador (carpeta local o repo del Hub), se añade LoRA."""
    tipo = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    modelo = AutoModelForCausalLM.from_pretrained(model_id(), revision=model_revision(), dtype=tipo)
    if adaptador:
        from peft import PeftModel
        modelo = PeftModel.from_pretrained(modelo, adaptador)
    return modelo.to(dispositivo()).eval()


def texto_prompt(tokenizer, mensajes):
    """Aplica el chat template de Qwen3 SIN modo de razonamiento."""
    return tokenizer.apply_chat_template(
        mensajes, tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS
    )


def configuracion_generacion(tokenizer):
    return GenerationConfig(
        **GENERACION,
        # Se anulan los valores de muestreo que trae el modelo: decodificación voraz.
        temperature=None, top_p=None, top_k=None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )


@torch.inference_mode()
def generar(modelo, tokenizer, mensajes):
    """Devuelve la salida ORIGINAL del modelo (sin reparar) y métricas de la llamada."""
    prompt = texto_prompt(tokenizer, mensajes)
    # El texto ya contiene los tokens especiales del template: no se añaden otra vez.
    entrada = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(modelo.device)

    inicio = time.perf_counter()
    salida = modelo.generate(**entrada, generation_config=configuracion_generacion(tokenizer))
    duracion = time.perf_counter() - inicio

    nuevos = salida[0, entrada["input_ids"].shape[1]:]
    return {
        "salida": tokenizer.decode(nuevos, skip_special_tokens=True),
        "tokens_entrada": int(entrada["input_ids"].shape[1]),
        "tokens_salida": int(nuevos.shape[0]),
        "limite_alcanzado": int(nuevos.shape[0]) >= GENERACION["max_new_tokens"],
        "duracion_s": round(duracion, 3),
    }
