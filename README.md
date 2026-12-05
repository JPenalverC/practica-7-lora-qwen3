# Práctica 7 - Modelos open source: fine-tuning de Qwen3-0.6B con LoRA

## 1. Objetivo

Ajustar un modelo abierto para clasificar incidencias **ficticias** de soporte técnico y devolver un JSON con
categoría, prioridad y una respuesta breve, y comparar tres condiciones con un protocolo justo:

1. **Básico:** modelo base con instrucciones básicas.
2. **Few-shot:** modelo base con las instrucciones básicas y ejemplos del entrenamiento en el prompt.
3. **LoRA:** modelo ajustado con LoRA y las **mismas** instrucciones básicas.

La empresa del ejemplo, *Acme Cloud*, y todos los datos son sintéticos. No contienen datos personales ni claves.

## 2. Entorno

| Componente | Versión |
|---|---|
| Modelo | `Qwen/Qwen3-0.6B`, revisión `c1899de289a04d12100db370d81485cdf75e47ca` (`OPEN_MODEL_ID`, `OPEN_MODEL_REVISION`) |
| Hardware | NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), Windows 11 |
| Python / PyTorch | 3.13 / torch 2.14.1+cu130 (CUDA 13.0, bf16) |
| Librerías | transformers 5.19.0 · datasets 5.1.0 · trl 1.14.0 · peft 0.21.2 · accelerate 1.15.0 · huggingface-hub 1.33.0 |

Las versiones exactas, incluidas las dependencias, están fijadas en `requirements.lock`. Las del entrenamiento
quedan registradas en `resultados/entorno.json`.

## 3. Estructura

```text
practica-7-lora-qwen3/
├── docs/
│   ├── esquema.md            # Categorías, prioridades, campos JSON y validador (definidos antes de los datos)
│   ├── protocolo.md          # Protocolo que se conserva para la sesión 8
│   └── analisis_errores.md   # Ampliación opcional: tres errores analizados
├── config/experimento.json   # Configuración fija: generación, LoRA y entrenamiento
├── prompts/
│   ├── basico.txt            # Instrucciones básicas (básico y LoRA)
│   └── fewshot.json          # Versiones few-shot con su resultado en validación; v2 congelada
├── datos/                    # train (240) · validacion (30) · test (30) · manifiesto con SHA-256
├── practica7/                # esquema/validador, configuración, prompts y modelo
├── resultados/
│   ├── validacion/           # Respuestas originales usadas para elegir el few-shot
│   ├── test/                 # Respuestas originales y métricas de las tres condiciones
│   ├── entrenamiento/        # Métricas, historial y comprobación del chat template
│   └── comparacion.md / .csv # Tabla comparativa y matrices de confusión
├── tests/                    # 12 pruebas
├── generar_datos.py · evaluar.py · entrenar_lora.py · resumir.py
├── publicar_adaptador.py · recargar_desde_hub.py · probar.py
└── requirements.in · requirements.lock · .env.example
```

## 4. Tarea y esquema

Definidos **antes** de generar los datos ([docs/esquema.md](docs/esquema.md)):

- **Salida:** un único objeto JSON `{"categoria", "prioridad", "respuesta"}`.
- **Categorías:** `acceso`, `facturacion`, `red`, `correo`, `hardware`, `software`.
- **Prioridades:** `critica` (muchas personas o seguridad), `alta` (una persona bloqueada), `media` (fallo con
  alternativa) y `baja` (consulta sin impacto).
- **Respuesta:** texto en español, no vacío y de máximo 200 caracteres.

## 5. Datos

- **Generación reproducible** (`generar_datos.py`, semilla 2026): 72 tipos de problema (12 por categoría) con
  varias redacciones, combinados con frases de impacto que determinan la prioridad, saludos, contexto y despedidas.
- **Grupos:** 240 de entrenamiento, 30 de validación y 30 de prueba. Hay 40 por categoría en entrenamiento y 5 por
  categoría en validación y en prueba.
- **Sin duplicados y sin fuga:** cada **tipo de problema** pertenece a un solo grupo, así que el test no contiene
  paráfrasis de problemas vistos en el entrenamiento. Lo comprueban el propio generador y las pruebas. El manifiesto
  guarda la huella SHA-256 de cada archivo.
- **Corrección documentada:** en la primera versión, algunos problemas de seguridad tenían prioridad `alta`, lo
  que contradice el esquema (un posible problema de seguridad es `critica`). Se corrigió antes de evaluar el test;
  solo afectó a validación y test.

| Grupo | baja | media | alta | critica |
|---|---:|---:|---:|---:|
| train | 72 | 93 | 56 | 19 |
| validación | 12 | 6 | 4 | 8 |
| test | 9 | 9 | 6 | 6 |

## 6. Protocolo común a las tres condiciones

- **Mismo chat template:** el de Qwen3 con `enable_thinking=False`, en entrenamiento e inferencia. Antes de entrenar
  se comprueba que el prompt de cada ejemplo, tal como lo tokeniza TRL, es **idéntico token a token** al de la
  inferencia, y que los tokens especiales no se duplican (3 `<|im_start|>`, 3 `<|im_end|>`, un bloque `<think>`
  vacío). El resultado está en `resultados/entrenamiento/comprobacion_plantilla.json`.
- **Misma generación:** decodificación voraz (`do_sample=False`) y `max_new_tokens=160`. Ninguna salida llegó al límite.
- **JSON pedido solo en el prompt:** sin JSON mode, herramientas que impongan el formato, reparación ni reintentos.
- **Validador único** (`practica7/esquema.py`): `json.loads` sobre la salida original (solo sin los espacios del
  principio y del final), con exactamente los tres campos y valores permitidos. Una salida no válida cuenta como
  error en categoría y prioridad.

## 7. Few-shot: mejora solo con validación

Los ejemplos salen **del entrenamiento**. Se compararon tres versiones **en validación** y se congeló la mejor
**antes** de evaluar el test (`prompts/fewshot.json`):

| Versión | Ejemplos | JSON válido | Categoría | Prioridad |
|---|---|---:|---:|---:|
| v1 | 6 (uno por categoría) | 96,7 % | 76,7 % | 66,7 % |
| **v2 (congelada)** | 12 (dos por categoría, 3 de cada prioridad) | **100 %** | **80,0 %** | **70,0 %** |
| v3 | 17 (v2 + más casos "alta" y de hardware) | 100 % | 80,0 % | 63,3 % |

## 8. Entrenamiento LoRA

Configuración **fija**, elegida antes de entrenar y sin búsqueda de hiperparámetros (`config/experimento.json`):

| LoRA | | Entrenamiento | |
|---|---|---|---|
| r / alpha / dropout | 16 / 32 / 0,05 | épocas | 3 |
| módulos | q, k, v, o, gate, up, down | learning rate | 2e-4, coseno, 5 % de calentamiento |
| parámetros entrenables | 10,1 M de 606,1 M (1,67 %) | batch / precisión / semilla | 8 / bf16 / 42 |

- Se usa el formato conversacional *prompt/completion* de TRL y la pérdida solo cuenta la respuesta.
- **Duración:** 92 s (90 pasos) en la RTX 5060.
- **Loss de entrenamiento:** baja de 1,32 a 0,06 (media 0,43).
- **Eval loss por época:** 0,94 → 1,07 → 1,16. Sube porque el modelo memoriza los consejos de las respuestas,
  que no se pueden predecir en problemas nuevos. Con la configuración fija no se ha tocado.

Detalle completo en `resultados/entrenamiento/`.

## 9. Resultados en el test (30 incidencias)

| Condición | JSON válido | Categoría | Prioridad | Ambas | Duración media | Tokens de entrada |
|---|---:|---:|---:|---:|---:|---:|
| Base + instrucciones básicas | 100 % | 40,0 % | 20,0 % | 6,7 % | 1,20 s | 346 |
| Base + few-shot (v2) | 100 % | 76,7 % | 43,3 % | 33,3 % | 1,15 s | 1.457 |
| **LoRA + instrucciones básicas** | **100 %** | **80,0 %** | **90,0 %** | **73,3 %** | 2,15 s | 346 |

Respuestas originales en `resultados/test/*.jsonl`; tabla y matrices de confusión en
[resultados/comparacion.md](resultados/comparacion.md).

**Interpretación**

- **Formato:** las tres condiciones producen JSON válido en el 100 % del test. El modelo pequeño sigue bien el
  formato pedido; la diferencia está en el contenido.
- **Categoría:** el few-shot (76,7 %) se acerca casi al LoRA (80 %) solo con ejemplos. El LoRA **no acierta ninguna
  incidencia de software** del test (Teams y el programa de nóminas): las confunde con red, facturación o acceso
  porque ese vocabulario no aparece en el entrenamiento ([docs/analisis_errores.md](docs/analisis_errores.md)).
- **Prioridad:** es donde más ayuda el ajuste: 90 % frente al 43,3 % del few-shot. El modelo base tiende a marcar
  casi todo como `alta`.
- **Coste de inferencia:** el few-shot multiplica por 4 los tokens de entrada (1.457 frente a 346). El LoRA usa el
  mismo prompt corto que el básico, pero en esta implementación es más lento (2,15 s) porque el adaptador se aplica
  sin fusionar con el modelo base.
- **Validación frente a test:** el mismo adaptador acierta el 100 % en validación y el 73,3 % en test. Con solo 2
  tipos de problema por categoría en cada grupo, el resultado depende mucho de qué problemas caen en cada uno: los
  30 casos del test dan una estimación con mucha varianza.

## 10. Publicación en Hugging Face Hub

- **Adaptador:** https://huggingface.co/JPenalver/qwen3-0.6b-lora-soporte-acme (repositorio **público**; commit
  `f9e68612`). Incluye `adapter_model.safetensors` (40 MB), la configuración de LoRA, el tokenizer con su chat
  template y la *model card* con modelo base, datos, configuración, resultados, licencia (Apache-2.0) y
  limitaciones. Hay una copia de la *model card* en [docs/model_card.md](docs/model_card.md).
- `publicar_adaptador.py` crea el repositorio (privado por defecto, `--publico` para hacerlo público), genera la
  *model card* y sube el adaptador. Se publicó como privado y después se hizo público para facilitar la corrección:
  solo contiene datos sintéticos.
- `recargar_desde_hub.py` descarga el adaptador desde el Hub en una carpeta limpia (sin la copia local), lo monta
  sobre el modelo base y clasifica una incidencia del test (`resultados/recarga_hub.json`):

  | Incidencia te-012 | Esperado | Salida original desde el Hub |
  |---|---|---|
  | "Soy del equipo de marketing. La pantalla externa no da imagen. Tengo que entregar un informe hoy y no puedo." | `hardware` / `alta` | `{"categoria": "hardware", "prioridad": "alta", "respuesta": "Revisa los permisos de pantalla externa; enviaremos a un técnico a revisar laatura. ..."}` · JSON válido · categoría y prioridad correctas |

  La respuesta contiene una errata generada por el modelo ("laatura"); se conserva porque es la salida original.
## 11. Probar el modelo con tus propias incidencias

`probar.py` descarga el adaptador desde Hugging Face Hub y clasifica lo que escribas, mostrando a la vez el
modelo base (sin entrenar) y el ajustado:

```bash
python probar.py                                   # modo interactivo ('salir' para terminar)
python probar.py --texto "La VPN no conecta y no puedo trabajar"
python probar.py --adaptador modelos/lora-soporte  # usando la copia local
```

Ejemplos reales, con incidencias nuevas que no están en ningún grupo de datos:

| Incidencia | Modelo base | LoRA |
|---|---|---|
| La VPN no conecta y no puedo trabajar | red / alta ✔ | red / alta ✔ |
| Necesito una copia de la factura de marzo, no hay prisa | red / alta ✘ | facturacion / baja ✔ |
| La impresora va lenta pero al final imprime | red / media ✘ | hardware / media ✔ |
| ¿Cómo pongo una respuesta automática de vacaciones? | red / alta ✘ | correo / baja ✔ |

El modelo base responde `red` casi siempre. El ajustado clasifica bien estos casos, pero el texto de la respuesta
puede inventar pasos (por ejemplo, "Cuenta > Facturación" para la respuesta automática del correo): aprende el
estilo de las respuestas, no un conocimiento verificado. Las respuestas completas están en
[resultados/pruebas_propias.md](resultados/pruebas_propias.md).

## 12. Cómo repetir el experimento

```bash
uv venv --python 3.13 .venv
uv pip sync requirements.lock --index-strategy unsafe-best-match
copy .env.example .env            # y añadir HF_TOKEN para publicar

python generar_datos.py                                        # datos idénticos (semilla fija, mismo SHA-256)
python evaluar.py --condicion basico  --split validacion
python evaluar.py --condicion fewshot --split validacion --fewshot-version v2
python entrenar_lora.py                                        # ~1,5 min en una RTX 5060
python evaluar.py --condicion basico  --split test
python evaluar.py --condicion fewshot --split test             # usa la versión congelada (v2)
python evaluar.py --condicion lora    --split test --adaptador modelos/lora-soporte
python resumir.py
python publicar_adaptador.py --repo USUARIO/qwen3-0.6b-lora-soporte-acme
python recargar_desde_hub.py --repo USUARIO/qwen3-0.6b-lora-soporte-acme
python -m unittest -v
```

## 13. Limitaciones

- Los datos son de plantilla: su lenguaje es mucho más regular que el de las incidencias reales.
- 30 casos de test: cada uno vale 3,3 puntos porcentuales, así que las diferencias pequeñas no son significativas.
- El LoRA memoriza las respuestas del entrenamiento y a veces copia el consejo de otro problema; la respuesta
  breve no se evalúa automáticamente.
- El entrenamiento con GPU en bf16 no es determinista bit a bit: al repetirlo, los resultados pueden variar ligeramente.

## 14. Cumplimiento de requisitos

- [x] Qwen3-0.6B con Transformers, Datasets, TRL y PEFT; `OPEN_MODEL_ID` configurado y versiones registradas.
- [x] 240 / 30 / 30 ejemplos sin duplicados entre grupos; categorías, prioridades y JSON definidos antes de empezar.
- [x] Tres condiciones: básico, few-shot y LoRA con configuración fija.
- [x] Base y ajustado con las mismas instrucciones; few-shot con ejemplos del train, mejorado con validación y
      congelado antes del test.
- [x] Mismo chat template en entrenamiento e inferencia, con `enable_thinking=False` y sin tokens duplicados
      (comprobado).
- [x] Mismos parámetros de generación y el mismo límite de salida.
- [x] JSON pedido por el prompt, sin JSON mode ni reparación; validador único; métricas sobre los 30 casos.
- [x] Protocolo y datos conservados para la sesión 8 ([docs/protocolo.md](docs/protocolo.md)).
- [x] Adaptador publicado en el Hub (público) con *model card*, recargado desde el Hub y con una predicción.
- [x] Ampliación opcional: tres errores analizados con mejoras propuestas, sin reajustar con el test.
