# ============================================================
# EVALUACIÓN DE UNA CONDICIÓN
#
#   basico  : modelo base + instrucciones básicas
#   fewshot : modelo base + instrucciones básicas + ejemplos del train
#   lora    : modelo ajustado + las MISMAS instrucciones básicas
#
# Guarda las respuestas ORIGINALES y las métricas con el validador único.
#
# Ejemplos:
#   python evaluar.py --condicion basico  --split validacion
#   python evaluar.py --condicion fewshot --split validacion --fewshot-version v2
#   python evaluar.py --condicion lora    --split test --adaptador modelos/lora-soporte
# ============================================================

import argparse
import json
from datetime import datetime, timezone

from practica7.config import CARPETA_RESULTADOS, GENERACION, cargar_split, model_id, model_revision
from practica7.esquema import validar
from practica7.modelo import cargar_modelo, cargar_tokenizer, generar
from practica7.prompts import cargar_fewshot, mensajes_basicos, mensajes_fewshot


def metricas(filas):
    n = len(filas)
    return {
        "casos": n,
        "json_valido_pct": round(100 * sum(f["json_valido"] for f in filas) / n, 1),
        "categoria_pct": round(100 * sum(f["categoria_ok"] for f in filas) / n, 1),
        "prioridad_pct": round(100 * sum(f["prioridad_ok"] for f in filas) / n, 1),
        "ambas_pct": round(100 * sum(f["categoria_ok"] and f["prioridad_ok"] for f in filas) / n, 1),
        "limite_tokens_alcanzado": sum(f["limite_alcanzado"] for f in filas),
        "duracion_media_s": round(sum(f["duracion_s"] for f in filas) / n, 3),
        "tokens_entrada_medios": round(sum(f["tokens_entrada"] for f in filas) / n, 1),
        "tokens_salida_medios": round(sum(f["tokens_salida"] for f in filas) / n, 1),
    }


def main():
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument("--condicion", choices=["basico", "fewshot", "lora"], required=True)
    argumentos.add_argument("--split", choices=["validacion", "test"], required=True)
    argumentos.add_argument("--adaptador", help="Carpeta local o repositorio del Hub (solo para lora)")
    argumentos.add_argument("--fewshot-version", help="Versión del prompt few-shot (por defecto, la congelada)")
    opciones = argumentos.parse_args()

    if opciones.condicion == "lora" and not opciones.adaptador:
        raise SystemExit("La condición lora necesita --adaptador")

    ejemplos_fs, version_fs = None, None
    if opciones.condicion == "fewshot":
        version_fs, ejemplos_fs = cargar_fewshot(opciones.fewshot_version)

    tokenizer = cargar_tokenizer()
    modelo = cargar_modelo(opciones.adaptador if opciones.condicion == "lora" else None)
    casos = cargar_split(opciones.split)

    filas = []
    for caso in casos:
        if opciones.condicion == "fewshot":
            mensajes = mensajes_fewshot(caso["incidencia"], ejemplos_fs)
        else:
            mensajes = mensajes_basicos(caso["incidencia"])  # mismas instrucciones para base y LoRA

        r = generar(modelo, tokenizer, mensajes)
        valida, objeto, motivo = validar(r["salida"])
        fila = {
            "id": caso["id"],
            "incidencia": caso["incidencia"],
            "esperado": {"categoria": caso["categoria"], "prioridad": caso["prioridad"]},
            "salida_original": r["salida"],
            "json_valido": valida,
            "motivo_validador": motivo,
            "categoria": objeto["categoria"] if valida else None,
            "prioridad": objeto["prioridad"] if valida else None,
            "categoria_ok": valida and objeto["categoria"] == caso["categoria"],
            "prioridad_ok": valida and objeto["prioridad"] == caso["prioridad"],
            **{k: r[k] for k in ("tokens_entrada", "tokens_salida", "limite_alcanzado", "duracion_s")},
        }
        filas.append(fila)
        marca = "OK " if fila["categoria_ok"] and fila["prioridad_ok"] else "JSON" if not valida else "ERR"
        print(f"  [{marca}] {caso['id']} esperado {caso['categoria']}/{caso['prioridad']} -> "
              f"{fila['categoria']}/{fila['prioridad']} ({motivo})")

    nombre = opciones.condicion + (f"-{version_fs}" if opciones.split == "validacion" and version_fs else "")
    carpeta = CARPETA_RESULTADOS / opciones.split
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / f"{nombre}.jsonl").write_text(
        "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in filas), encoding="utf-8")

    resumen = {
        "condicion": opciones.condicion,
        "split": opciones.split,
        "modelo": model_id(),
        "revision": model_revision(),
        "adaptador": opciones.adaptador if opciones.condicion == "lora" else None,
        "fewshot_version": version_fs,
        "fewshot_ids": [e["id"] for e in ejemplos_fs] if ejemplos_fs else None,
        "generacion": GENERACION,
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **metricas(filas),
    }
    (carpeta / f"{nombre}.resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    print(json.dumps({k: resumen[k] for k in ("condicion", "split", "json_valido_pct", "categoria_pct",
                                               "prioridad_pct", "ambas_pct", "limite_tokens_alcanzado",
                                               "duracion_media_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
