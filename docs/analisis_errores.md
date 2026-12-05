# Análisis de tres errores del modelo ajustado (ampliación opcional)

Errores tomados de `resultados/test/lora.jsonl`. Las mejoras propuestas **no** se han aplicado: volver a
entrenar o cambiar el prompt mirando estos casos sería ajustar el sistema al test.

## Error 1 · te-014: nóminas clasificado como facturación

| | |
|---|---|
| Incidencia | "Hola. El programa de nóminas da un error al generar los recibos. Tengo un cliente esperando." |
| Esperado | `software` / `alta` |
| Salida original | `{"categoria": "facturacion", "prioridad": "alta", "respuesta": "Revisa la carpeta de recibos en la aplicación y no te preocupes; estamos revisando el proceso de cobro. ..."}` |

**Causa probable:** atajo léxico. En el entrenamiento la palabra *recibos* solo aparece en incidencias de
facturación ("la cuenta donde se cargan los recibos") y *nóminas* no aparece nunca. El modelo asocia la palabra
con la categoría en lugar de entender que se trata de un programa que falla. La prioridad, en cambio, es correcta:
la frase de impacto ("Tengo un cliente esperando") sí la ha aprendido.

**Mejora propuesta:** más diversidad dentro de cada categoría en el entrenamiento (programas de negocio con
vocabulario financiero, como ERP o nóminas, etiquetados como software) y validación con nuevos tipos de problema
que no estén en el test.

## Error 2 · te-017: Teams clasificado como acceso, con una respuesta de otra categoría

| | |
|---|---|
| Incidencia | "Hola. Teams no deja compartir la pantalla. Estoy totalmente bloqueado." |
| Esperado | `software` / `alta` |
| Salida original | `{"categoria": "acceso", "prioridad": "alta", "respuesta": "Inicia Outlook de modo seguro; si no abre, repararemos el perfil. ..."}` |

**Causa probable:** *Teams* y *compartir* no aparecen en el entrenamiento, y *pantalla* solo en hardware. Las
otras dos incidencias del mismo problema acaban en `red` (en el entrenamiento, las videollamadas son de red). Además,
la respuesta copia casi literalmente el consejo de otro problema del entrenamiento ("Inicia Outlook en modo
seguro…"): el modelo ha **memorizado** las respuestas, lo que coincide con la eval loss creciente durante el
entrenamiento.

**Mejora propuesta:** respuestas menos ligadas a un problema concreto (por ejemplo, una respuesta genérica por
categoría y prioridad) para que el ajuste se concentre en clasificar, y elegir el número de épocas con la
validación en un nuevo experimento.

## Error 3 · te-020: prioridad media en lugar de baja

| | |
|---|---|
| Incidencia | "Hola. Escribo desde el almacén. Tengo que identificarme otra vez en cada programa, el acceso único ya no va. No me impide trabajar. Un saludo." |
| Esperado | `acceso` / `baja` |
| Salida original | `{"categoria": "acceso", "prioridad": "media", "respuesta": "Asegúrate de que la contraseña estática no exceda el límite ..."}` |

**Causa probable:** la frase de impacto dice explícitamente "No me impide trabajar" (baja), pero la descripción
("ya no va") suena a un fallo con alternativa, que en el entrenamiento suele ser media. El modelo da más peso a la
descripción que a la frase de impacto. La respuesta vuelve a ser una mezcla de consejos memorizados.

**Mejora propuesta:** más ejemplos con el mismo problema en varias prioridades (en el entrenamiento hay problemas
que solo aparecen con una o dos prioridades) para que el modelo aprenda que la prioridad depende del impacto
descrito y no del tipo de problema.

## Conclusión

Los errores del LoRA vienen de la **cobertura de los datos** más que del formato: el JSON es válido en el 100 %
de los casos y la prioridad se acierta en el 90 %. Con solo 2 tipos de problema por categoría en cada grupo, el
resultado depende mucho de qué problemas caen en el test: en validación el mismo adaptador acierta el 100 %.
