# ============================================================
# ENTRENAMIENTO LoRA (TRL + PEFT) CON CONFIGURACIÓN FIJA
#
# - Formato conversacional prompt/completion de TRL: el prompt lleva las
#   MISMAS instrucciones básicas que la evaluación; la completion es el JSON.
# - chat_template_kwargs={"enable_thinking": False} en cada ejemplo, igual que
#   en la inferencia. Antes de entrenar se comprueba que el prompt tokenizado
#   coincide token a token con el de inferencia y que no hay tokens especiales
#   duplicados.
# - La pérdida solo se calcula sobre la respuesta (completion_only_loss).
#
# Salidas: modelos/lora-soporte/ (adaptador)
#          resultados/entrenamiento/ (métricas, historial y comprobaciones)
#          resultados/entorno.json (versiones y hardware)
#
# Ejecutar: python entrenar_lora.py
# ============================================================

import json
import math
import platform
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from practica7.config import (
    CARPETA_MODELOS, CARPETA_RESULTADOS, CHAT_TEMPLATE_KWARGS, ENTRENAMIENTO, LORA,
    cargar_split, model_id, model_revision,
)
from practica7.modelo import cargar_tokenizer, texto_prompt
from practica7.prompts import mensajes_basicos, respuesta_esperada

SALIDA_ADAPTADOR = CARPETA_MODELOS / "lora-soporte"
CARPETA_INFORME = CARPETA_RESULTADOS / "entrenamiento"


def a_dataset(ejemplos):
    return Dataset.from_list([{
        "prompt": mensajes_basicos(e["incidencia"]),
        "completion": [{"role": "assistant", "content": respuesta_esperada(e)}],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
    } for e in ejemplos])


def comprobar_plantilla(trainer, tokenizer, ejemplo):
    """Comprueba que el ejemplo tokenizado por TRL usa el mismo template que la inferencia."""
    fila = trainer.train_dataset[0]
    # TRL guarda en "labels" un -100 en cada token del prompt (no cuenta en la pérdida).
    ids, etiquetas = fila["input_ids"], fila["labels"]
    n_prompt = next(i for i, e in enumerate(etiquetas) if e != -100)
    assert all(e != -100 for e in etiquetas[n_prompt:]), "La pérdida debe cubrir toda la respuesta"

    prompt_inferencia = tokenizer(texto_prompt(tokenizer, mensajes_basicos(ejemplo["incidencia"])),
                                  add_special_tokens=False)["input_ids"]
    completion = tokenizer.decode(ids[n_prompt:])
    especiales = {t: tokenizer.decode(ids).count(t) for t in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")}

    comprobacion = {
        "prompt_identico_a_inferencia": ids[:n_prompt] == prompt_inferencia,
        "tokens_prompt": n_prompt,
        "tokens_completion": len(ids) - n_prompt,
        "completion_decodificada": completion,
        "recuento_tokens_especiales": especiales,
        "esperado": {"<|im_start|>": 3, "<|im_end|>": 3, "<think>": 1, "</think>": 1},
    }
    comprobacion["sin_duplicados"] = especiales == comprobacion["esperado"]
    if not (comprobacion["prompt_identico_a_inferencia"] and comprobacion["sin_duplicados"]):
        raise SystemExit(f"El chat template no coincide con la inferencia: {comprobacion}")
    return comprobacion


def registrar_entorno():
    import datasets, peft, transformers, trl  # noqa: E401
    entorno = {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
        "modelo": model_id(),
        "revision_modelo": model_revision(),
    }
    (CARPETA_RESULTADOS / "entorno.json").write_text(json.dumps(entorno, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
    return entorno


def main():
    CARPETA_INFORME.mkdir(parents=True, exist_ok=True)
    entorno = registrar_entorno()
    print(f"Modelo {entorno['modelo']}@{entorno['revision_modelo'][:8]} · {entorno['gpu']} · torch {entorno['torch']}")

    train, validacion = cargar_split("train"), cargar_split("validacion")
    tokenizer = cargar_tokenizer()

    pasos_por_epoca = math.ceil(len(train) / (ENTRENAMIENTO["per_device_train_batch_size"]
                                              * ENTRENAMIENTO["gradient_accumulation_steps"]))
    pasos_totales = pasos_por_epoca * ENTRENAMIENTO["num_train_epochs"]

    argumentos = SFTConfig(
        output_dir=str(CARPETA_MODELOS / "checkpoints"),
        num_train_epochs=ENTRENAMIENTO["num_train_epochs"],
        learning_rate=ENTRENAMIENTO["learning_rate"],
        lr_scheduler_type=ENTRENAMIENTO["lr_scheduler_type"],
        warmup_steps=round(ENTRENAMIENTO["warmup_ratio"] * pasos_totales),
        per_device_train_batch_size=ENTRENAMIENTO["per_device_train_batch_size"],
        per_device_eval_batch_size=ENTRENAMIENTO["per_device_eval_batch_size"],
        gradient_accumulation_steps=ENTRENAMIENTO["gradient_accumulation_steps"],
        max_length=ENTRENAMIENTO["max_length"],
        bf16=ENTRENAMIENTO["bf16"] and torch.cuda.is_available(),
        seed=ENTRENAMIENTO["seed"],
        completion_only_loss=True,
        eval_strategy="epoch",
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        model_init_kwargs={"revision": model_revision(),
                           "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32},
    )

    trainer = SFTTrainer(
        model=model_id(),
        args=argumentos,
        train_dataset=a_dataset(train),
        eval_dataset=a_dataset(validacion),
        processing_class=tokenizer,
        peft_config=LoraConfig(**LORA),
    )

    comprobacion = comprobar_plantilla(trainer, tokenizer, train[0])
    (CARPETA_INFORME / "comprobacion_plantilla.json").write_text(
        json.dumps(comprobacion, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Chat template idéntico a la inferencia y sin tokens duplicados: {comprobacion['recuento_tokens_especiales']}")
    trainer.model.print_trainable_parameters()

    inicio = time.perf_counter()
    resultado = trainer.train()
    duracion = time.perf_counter() - inicio

    trainer.save_model(str(SALIDA_ADAPTADOR))
    tokenizer.save_pretrained(str(SALIDA_ADAPTADOR))

    historial = trainer.state.log_history
    evaluaciones = [h for h in historial if "eval_loss" in h]
    entrenables = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    totales = sum(p.numel() for p in trainer.model.parameters())
    metricas = {
        "ejemplos_train": len(train),
        "ejemplos_validacion": len(validacion),
        "pasos": resultado.global_step,
        "epocas": ENTRENAMIENTO["num_train_epochs"],
        "loss_entrenamiento_final": round(resultado.training_loss, 4),
        "eval_loss_por_epoca": [round(h["eval_loss"], 4) for h in evaluaciones],
        "duracion_s": round(duracion, 1),
        "parametros_entrenables": entrenables,
        "parametros_totales": totales,
        "porcentaje_entrenable": round(100 * entrenables / totales, 3),
        "hardware": entorno["gpu"],
        "configuracion_lora": LORA,
        "configuracion_entrenamiento": ENTRENAMIENTO,
    }
    (CARPETA_INFORME / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    (CARPETA_INFORME / "historial.json").write_text(json.dumps(historial, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: metricas[k] for k in ("pasos", "loss_entrenamiento_final", "eval_loss_por_epoca",
                                               "duracion_s", "porcentaje_entrenable")}, ensure_ascii=False))
    print(f"Adaptador guardado en {SALIDA_ADAPTADOR.relative_to(CARPETA_MODELOS.parent)}")


if __name__ == "__main__":
    main()
