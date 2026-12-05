# ============================================================
# ESQUEMA DE LA SALIDA Y VALIDADOR ÚNICO
# Definido antes de generar los datos (ver docs/esquema.md).
# El mismo validador se aplica a las tres condiciones.
# ============================================================

import json

CATEGORIAS = ["acceso", "facturacion", "red", "correo", "hardware", "software"]
PRIORIDADES = ["baja", "media", "alta", "critica"]
CAMPOS = ["categoria", "prioridad", "respuesta"]
LONGITUD_MAXIMA_RESPUESTA = 200


def validar(salida):
    """Valida la salida ORIGINAL del modelo, sin reparaciones.

    Devuelve (es_valida, objeto_o_None, motivo).
    """
    texto = salida.strip()  # solo espacios al principio y al final

    try:
        objeto = json.loads(texto)
    except json.JSONDecodeError as error:
        return False, None, f"no es JSON: {error.msg}"

    if not isinstance(objeto, dict):
        return False, None, "no es un objeto JSON"

    if sorted(objeto) != sorted(CAMPOS):
        return False, None, f"campos incorrectos: {sorted(objeto)}"

    if objeto["categoria"] not in CATEGORIAS:
        return False, None, f"categoría no permitida: {objeto['categoria']!r}"

    if objeto["prioridad"] not in PRIORIDADES:
        return False, None, f"prioridad no permitida: {objeto['prioridad']!r}"

    respuesta = objeto["respuesta"]
    if not isinstance(respuesta, str) or not respuesta.strip():
        return False, None, "respuesta vacía o no es texto"

    if len(respuesta) > LONGITUD_MAXIMA_RESPUESTA:
        return False, None, f"respuesta de {len(respuesta)} caracteres (máximo {LONGITUD_MAXIMA_RESPUESTA})"

    return True, objeto, "ok"


def a_json(categoria, prioridad, respuesta):
    """Serialización canónica de la respuesta esperada (la que aprende el modelo)."""
    return json.dumps(
        {"categoria": categoria, "prioridad": prioridad, "respuesta": respuesta},
        ensure_ascii=False,
    )
