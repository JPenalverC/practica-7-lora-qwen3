---
base_model: Qwen/Qwen3-0.6B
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
{"categoria": "red", "prioridad": "alta", "respuesta": "Texto breve para el usuario."}
```

- **Categorías:** acceso, facturacion, red, correo, hardware, software
- **Prioridades:** baja, media, alta, critica
- Trabajo académico (Máster AI Engineer, sesión 7). **No apto para producción.**

## Modelo base

- `Qwen/Qwen3-0.6B`, revisión `c1899de289a04d12100db370d81485cdf75e47ca` (licencia Apache-2.0)
- Chat template de Qwen3 con `enable_thinking=False`, igual en entrenamiento e inferencia.

## Datos

- 100 % sintéticos, generados con plantillas y semilla fija. Sin datos personales ni claves.
- **240** ejemplos de entrenamiento, **30** de validación y **30** de test, sin duplicados.
- Separación **por tipo de problema**: ninguna incidencia de validación o test es una paráfrasis de un problema
  visto en el entrenamiento.

## Configuración (fija, sin búsqueda de hiperparámetros)

| LoRA | Valor | Entrenamiento | Valor |
|---|---|---|---|
| r | 16 | épocas | 3 |
| alpha | 32 | learning rate | 0.0002 (cosine) |
| dropout | 0.05 | batch | 8 |
| módulos | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj | precisión | bf16 |
| parámetros entrenables | 1.665 % | semilla | 42 |

Pérdida solo sobre la respuesta (`completion_only_loss`). Entrenado en NVIDIA GeForce RTX 5060 Laptop GPU en 91.9 s
(90 pasos). Loss de entrenamiento final 0.4334;
eval loss por época [0.9356, 1.0652, 1.1577].

Versiones: torch 2.14.1+cu130, transformers 5.19.0, trl 1.14.0,
peft 0.21.2, datasets 5.1.0.

## Resultados en el test (30 incidencias)

Mismas instrucciones básicas para el modelo base y el ajustado, decodificación voraz y
`max_new_tokens=160` en las tres condiciones. JSON pedido solo por el prompt, sin
JSON mode ni reparación. Una salida no válida cuenta como error.

| Condición | JSON válido | Categoría | Prioridad | Ambas |
|---|---:|---:|---:|---:|
| Base + instrucciones básicas | 100.0 % | 40.0 % | 20.0 % | 6.7 % |
| Base + few-shot (12 ejemplos del train) | 100.0 % | 76.7 % | 43.3 % | 33.3 % |
| **Este adaptador** + instrucciones básicas | 100.0 % | 80.0 % | 90.0 % | 73.3 % |

## Uso

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
modelo = PeftModel.from_pretrained(base, "JPenalver/qwen3-0.6b-lora-soporte-acme")

mensajes = [{"role": "system", "content": INSTRUCCIONES_BASICAS},
            {"role": "user", "content": "La VPN no conecta y no puedo trabajar."}]
prompt = tokenizer.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
```

<details><summary>Instrucciones básicas usadas en entrenamiento e inferencia</summary>

```text
Eres un clasificador de incidencias de soporte técnico de Acme Cloud.
Lee la incidencia del usuario y responde SOLO con un objeto JSON, sin texto adicional y sin bloques de código, con exactamente estos campos:
{"categoria": "...", "prioridad": "...", "respuesta": "..."}

categoria (uno de estos valores):
- acceso: contraseñas, cuentas bloqueadas, permisos, doble factor, inicio de sesión
- facturacion: facturas, cobros, pagos, recibos, datos fiscales
- red: wifi, VPN, cable, conexión a Internet, carpetas de red
- correo: correo electrónico, calendario, listas de distribución, adjuntos
- hardware: portátiles, pantallas, impresoras, teclados, ratones, proyectores
- software: aplicaciones, instalaciones, actualizaciones, licencias, errores de programas

prioridad (uno de estos valores):
- critica: afecta a muchas personas o a todo un servicio, o hay un posible problema de seguridad
- alta: una persona no puede trabajar o está bloqueada en una tarea urgente
- media: funciona con fallos o hay una alternativa temporal
- baja: consulta, petición o mejora sin impacto en el trabajo

respuesta: mensaje breve en español para el usuario (máximo 200 caracteres).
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
