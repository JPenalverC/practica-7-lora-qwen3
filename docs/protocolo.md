# Protocolo de evaluación (se conserva para la sesión 8)

Este protocolo y los datos **no deben cambiar** para que las condiciones de la sesión 8 (Gemini base y ajustado,
Claude) sean comparables con las de esta práctica.

| Elemento | Valor | Dónde |
|---|---|---|
| Tarea, campos, categorías y prioridades | Definidos antes de generar los datos | `docs/esquema.md` |
| Datos | 240 train / 30 validación / 30 test, semilla 2026, separación por tipo de problema | `datos/*.jsonl`, `datos/manifiesto.json` (con SHA-256) |
| Modelo abierto | `Qwen/Qwen3-0.6B`, revisión `c1899de289a04d12100db370d81485cdf75e47ca` | `.env` (`OPEN_MODEL_ID`, `OPEN_MODEL_REVISION`) |
| Chat template | Plantilla de Qwen3 con `enable_thinking=False` en entrenamiento e inferencia | `config/experimento.json` |
| Generación | Voraz (`do_sample=False`) y `max_new_tokens=160` en todas las condiciones | `config/experimento.json` |
| Instrucciones básicas | Idénticas para el modelo base y el ajustado | `prompts/basico.txt` |
| Few-shot | Versión v2 congelada: 12 ejemplos del train, elegida solo con validación | `prompts/fewshot.json` |
| LoRA | Configuración fija, sin búsqueda de hiperparámetros | `config/experimento.json` |
| Formato | JSON pedido solo en el prompt: sin JSON mode, herramientas de formato, reparación ni reintentos | `evaluar.py` |
| Validador único | `json.loads` sobre la salida original (solo sin espacios extremos), campos exactos y valores permitidos | `practica7/esquema.py` |
| Métricas | % JSON válido, % categoría, % prioridad y % ambas sobre los 30 casos del test; una salida no válida es un error | `evaluar.py`, `resumir.py` |
| Respuestas originales | Guardadas sin modificar | `resultados/test/*.jsonl` |

Para la sesión 8: reutilizar `datos/train.jsonl` y `datos/validacion.jsonl` para el ajuste, y evaluar con los mismos
30 casos de `datos/test.jsonl`, las mismas instrucciones básicas y el mismo validador.
