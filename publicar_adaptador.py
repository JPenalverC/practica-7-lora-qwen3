# ============================================================
# PUBLICACIÓN DEL ADAPTADOR EN HUGGING FACE HUB
#
# Crea el repositorio (privado), genera la model card con modelo base,
# datos, configuración, resultados, licencia y limitaciones, y sube
# el adaptador LoRA. Necesita HF_TOKEN (con permiso de escritura) en .env.
#
# Ejecutar: python publicar_adaptador.py --repo USUARIO/qwen3-0.6b-lora-soporte-acme
# ============================================================

import argparse
import json
import os

from huggingface_hub import HfApi

from practica7.config import CARPETA_MODELOS, CARPETA_RESULTADOS, ENTRENAMIENTO, GENERACION, LORA, RAIZ, model_id, model_revision

ADAPTADOR = CARPETA_MODELOS / "lora-soporte"


def fila(resumen, nombre):
    return (f"| {nombre} | {resumen['json_valido_pct']} % | {resumen['categoria_pct']} % | "
            f"{resumen['prioridad_pct']} % | {resumen['ambas_pct']} % |")


def model_card(repo):
    test = {c: json.loads((CARPETA_RESULTADOS / "test" / f"{c}.resumen.json").read_text(encoding="utf-8"))
            for c in ("basico", "fewshot", "lora")}
    metricas = json.loads((CARPETA_RESULTADOS / "entrenamiento" / "metricas.json").read_text(encoding="utf-8"))
    entorno = json.loads((CARPETA_RESULTADOS / "entorno.json").read_text(encoding="utf-8"))
    instrucciones = (RAIZ / "prompts" / "basico.txt").read_text(encoding="utf-8").strip()

    return f"""---
base_model: {model_id()}
library_name: peft
license: apache-2.0
language:
- es
pipeline_tag: text-generation
tags:
- lora
- peft
- trl
- sft
- text-classification
- synthetic-data
---

# Qwen3-0.6B · LoRA para clasificar incidencias de soporte (datos sintéticos)

Adaptador LoRA que clasifica incidencias **ficticias** de soporte técnico de *Acme Cloud* (empresa inventada)
y responde **solo** con un JSON:

```json
{{"categoria": "red", "prioridad": "alta", "respuesta": "Texto breve para el usuario."}}
```

- **Categorías:** acceso, facturacion, red, correo, hardware, software
- **Prioridades:** baja, media, alta, critica
- Trabajo académico (Máster AI Engineer, sesión 7). **No apto para producción.**

## Modelo base

- `{model_id()}`, revisión `{model_revision()}` (licencia Apache-2.0)
- Chat template de Qwen3 con `enable_thinking=False`, igual en entrenamiento e inferencia.

## Datos

- 100 % sintéticos, generados con plantillas y semilla fija. Sin datos personales ni claves.
- **240** ejemplos de entrenamiento, **30** de validación y **30** de test, sin duplicados.
- Separación **por tipo de problema**: ninguna incidencia de validación o test es una paráfrasis de un problema
  visto en el entrenamiento.

## Configuración (fija, sin búsqueda de hiperparámetros)

| LoRA | Valor | Entrenamiento | Valor |
|---|---|---|---|
| r | {LORA['r']} | épocas | {ENTRENAMIENTO['num_train_epochs']} |
| alpha | {LORA['lora_alpha']} | learning rate | {ENTRENAMIENTO['learning_rate']} ({ENTRENAMIENTO['lr_scheduler_type']}) |
| dropout | {LORA['lora_dropout']} | batch | {ENTRENAMIENTO['per_device_train_batch_size']} |
| módulos | {', '.join(LORA['target_modules'])} | precisión | bf16 |
| parámetros entrenables | {metricas['porcentaje_entrenable']} % | semilla | {ENTRENAMIENTO['seed']} |

Pérdida solo sobre la respuesta (`completion_only_loss`). Entrenado en {metricas['hardware']} en {metricas['duracion_s']} s
({metricas['pasos']} pasos). Loss de entrenamiento final {metricas['loss_entrenamiento_final']};
eval loss por época {metricas['eval_loss_por_epoca']}.

Versiones: torch {entorno['torch']}, transformers {entorno['transformers']}, trl {entorno['trl']},
peft {entorno['peft']}, datasets {entorno['datasets']}.

## Resultados en el test (30 incidencias)

Mismas instrucciones básicas para el modelo base y el ajustado, decodificación voraz y
`max_new_tokens={GENERACION['max_new_tokens']}` en las tres condiciones. JSON pedido solo por el prompt, sin
JSON mode ni reparación. Una salida no válida cuenta como error.

| Condición | JSON válido | Categoría | Prioridad | Ambas |
|---|---:|---:|---:|---:|
{fila(test['basico'], 'Base + instrucciones básicas')}
{fila(test['fewshot'], 'Base + few-shot (12 ejemplos del train)')}
{fila(test['lora'], '**Este adaptador** + instrucciones básicas')}

## Uso

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{model_id()}", revision="{model_revision()}")
base = AutoModelForCausalLM.from_pretrained("{model_id()}", revision="{model_revision()}")
modelo = PeftModel.from_pretrained(base, "{repo}")

mensajes = [{{"role": "system", "content": INSTRUCCIONES_BASICAS}},
            {{"role": "user", "content": "La VPN no conecta y no puedo trabajar."}}]
prompt = tokenizer.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
```

<details><summary>Instrucciones básicas usadas en entrenamiento e inferencia</summary>

```text
{instrucciones}
```
</details>

## Limitaciones

- Datos sintéticos de plantilla: el lenguaje es mucho más regular que el de incidencias reales.
- El test tiene solo 30 casos: cada caso equivale a 3,3 puntos porcentuales.
- En el test el adaptador **no acierta ninguna incidencia de la categoría software** (las confunde con red,
  facturación o acceso): generaliza peor a tipos de problema que no ha visto.
- La eval loss sube en cada época (memoriza las respuestas del entrenamiento); con la configuración fija no se
  ha ajustado el número de épocas.
- Solo español. La respuesta es una plantilla breve, no una solución técnica verificada.

## Licencia

Apache-2.0, igual que el modelo base.
"""


def main():
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument("--repo", default=os.getenv("HF_REPO_ADAPTADOR"), help="usuario/nombre del repositorio")
    argumentos.add_argument("--publico", action="store_true", help="Publicar como repositorio público")
    opciones = argumentos.parse_args()
    if not opciones.repo:
        raise SystemExit("Indica --repo usuario/nombre o HF_REPO_ADAPTADOR en .env")
    if not os.getenv("HF_TOKEN"):
        raise SystemExit("Falta HF_TOKEN en .env")
    if not (ADAPTADOR / "adapter_model.safetensors").exists():
        raise SystemExit("No hay adaptador entrenado. Ejecuta antes: python entrenar_lora.py")

    (ADAPTADOR / "README.md").write_text(model_card(opciones.repo), encoding="utf-8")

    api = HfApi()
    api.create_repo(opciones.repo, private=not opciones.publico, exist_ok=True, repo_type="model")
    commit = api.upload_folder(
        repo_id=opciones.repo,
        folder_path=str(ADAPTADOR),
        commit_message="Adaptador LoRA de la práctica 7 y model card",
        ignore_patterns=["checkpoint-*", "*.pt", "training_args.bin"],
    )
    info = api.model_info(opciones.repo)
    publicado = {"repo": opciones.repo, "url": f"https://huggingface.co/{opciones.repo}",
                 "privado": info.private, "commit": info.sha, "commit_url": str(commit)}
    (CARPETA_RESULTADOS / "publicacion.json").write_text(json.dumps(publicado, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(publicado, indent=2))


if __name__ == "__main__":
    main()
