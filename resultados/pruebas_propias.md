# Pruebas con incidencias propias (`probar.py`)

Incidencias nuevas escritas a mano, que no están en ningún grupo de datos. El adaptador se descargó desde
Hugging Face Hub (`JPenalver/qwen3-0.6b-lora-soporte-acme`). Mismas instrucciones básicas y la misma
generación para los dos modelos. Salidas copiadas tal cual de la terminal.

## 1. "La VPN no conecta y no puedo trabajar"

Esperado: `red` / `alta`

| Modelo | Categoría | Prioridad | Respuesta | Tiempo |
|---|---|---|---|---:|
| Base, sin entrenar | red ✔ | alta ✔ | La VPN no conecta. Por favor, contacte a su soporte técnico para resolver la situación. | 1,8 s |
| LoRA | red ✔ | alta ✔ | Estamos revisando el filtro de la VPN; enviaremos a un técnico a revisar el punto de entrada. Le damos prioridad alta y te contactaremos en breve. | 4,4 s |

## 2. "Necesito una copia de la factura de marzo, no hay prisa"

Esperado: `facturacion` / `baja`

| Modelo | Categoría | Prioridad | Respuesta | Tiempo |
|---|---|---|---|---:|
| Base, sin entrenar | red ✘ | alta ✘ | La copia de la factura de marzo está disponible para consulta. | 1,2 s |
| LoRA | facturacion ✔ | baja ✔ | Hemos enviado la copia de la factura por correo. Lo atenderemos en cuanto sea posible. | 2,4 s |

## 3. "La impresora va lenta pero al final imprime"

Esperado: `hardware` / `media`

| Modelo | Categoría | Prioridad | Respuesta | Tiempo |
|---|---|---|---|---:|
| Base, sin entrenar | red ✘ | media ✔ | La impresora está lenta, pero al final se ha realizado el proceso de impresión. | 1,4 s |
| LoRA | hardware ✔ | media ✔ | Prueba con otra papelera; enviaremos a un técnico a revisar la tuya. Lo revisaremos con prioridad media. | 2,9 s |

## 4. "¿Cómo pongo una respuesta automática de vacaciones?"

Esperado: `correo` / `baja`

| Modelo | Categoría | Prioridad | Respuesta | Tiempo |
|---|---|---|---|---:|
| Base, sin entrenar | red ✘ | alta ✘ | Puedes configurar tu respuesta automática de vacaciones en tu cuenta de Acme Cloud mediante la opción de 'Configuración de respuesta automática de vacaciones'. | 1,8 s |
| LoRA | correo ✔ | baja ✔ | Puedes configurarla en Cuenta > Facturación > Automático de correo. Lo atenderemos en cuanto sea posible. | 2,7 s |

## Resumen

| | Categoría | Prioridad | Ambas |
|---|---:|---:|---:|
| Base, sin entrenar | 1/4 | 2/4 | 1/4 |
| LoRA | 4/4 | 4/4 | 4/4 |

**Observaciones**

- El modelo base clasifica casi todo como `red` y suele poner `alta`, igual que en el test.
- El modelo ajustado acierta los cuatro casos y responde con el estilo aprendido (consejo + frase según la prioridad).
- Las respuestas del ajustado **inventan pasos**: "prueba con otra papelera" o "Cuenta > Facturación" para
  configurar el correo. El modelo aprende el formato y el estilo de las respuestas, no información verificada.
  Por eso la evaluación mide categoría y prioridad, y no el texto de la respuesta.
- El modelo ajustado es más lento (2,4–4,4 s frente a 1,2–1,8 s) porque el adaptador LoRA se aplica sin
  fusionarlo con el modelo base.
