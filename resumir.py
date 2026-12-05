# ============================================================
# TABLA COMPARATIVA DE LAS TRES CONDICIONES (TEST)
#
# Lee los resúmenes de resultados/test/ y genera:
#   resultados/comparacion.md   (tabla y matrices de confusión)
#   resultados/comparacion.csv
#
# Ejecutar: python resumir.py
# ============================================================

import csv
import json
from collections import Counter

from practica7.config import CARPETA_RESULTADOS
from practica7.esquema import CATEGORIAS, PRIORIDADES

CONDICIONES = [
    ("basico", "Base + instrucciones básicas"),
    ("fewshot", "Base + few-shot (v2 congelada)"),
    ("lora", "LoRA + instrucciones básicas"),
]
COLUMNAS = ["json_valido_pct", "categoria_pct", "prioridad_pct", "ambas_pct",
            "duracion_media_s", "tokens_entrada_medios", "tokens_salida_medios", "limite_tokens_alcanzado"]


def leer(condicion):
    carpeta = CARPETA_RESULTADOS / "test"
    resumen = json.loads((carpeta / f"{condicion}.resumen.json").read_text(encoding="utf-8"))
    filas = [json.loads(l) for l in (carpeta / f"{condicion}.jsonl").read_text(encoding="utf-8").splitlines()]
    return resumen, filas


def matriz(filas, campo, valores):
    cuenta = Counter((f["esperado"][campo], f[campo] or "inválido") for f in filas)
    cabecera = "| esperado \\ predicho | " + " | ".join(valores + ["inválido"]) + " |"
    lineas = [cabecera, "|---" * (len(valores) + 2) + "|"]
    for esperado in valores:
        lineas.append(f"| **{esperado}** | " + " | ".join(str(cuenta.get((esperado, p), 0) or "·")
                                                    for p in valores + ["inválido"]) + " |")
    return lineas


def main():
    datos = {c: leer(c) for c, _ in CONDICIONES}

    md = ["# Comparación en el test (30 incidencias)", "",
          "Mismo modelo (`Qwen/Qwen3-0.6B`, revisión fija), mismo chat template (`enable_thinking=False`), "
          "decodificación voraz y `max_new_tokens=160` en las tres condiciones. Validador único: "
          "`practica7/esquema.py`. Una salida no válida cuenta como error en categoría y prioridad.", "",
          "| Condición | JSON válido | Categoría | Prioridad | Ambas | Duración media | Tokens entrada | Tokens salida |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c, nombre in CONDICIONES:
        r = datos[c][0]
        md.append(f"| {nombre} | {r['json_valido_pct']} % | {r['categoria_pct']} % | {r['prioridad_pct']} % | "
                  f"{r['ambas_pct']} % | {r['duracion_media_s']} s | {r['tokens_entrada_medios']} | "
                  f"{r['tokens_salida_medios']} |")

    for c, nombre in CONDICIONES:
        filas = datos[c][1]
        md += ["", f"## {nombre}", "", "**Categoría**", ""] + matriz(filas, "categoria", CATEGORIAS)
        md += ["", "**Prioridad**", ""] + matriz(filas, "prioridad", PRIORIDADES)

    (CARPETA_RESULTADOS / "comparacion.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    with open(CARPETA_RESULTADOS / "comparacion.csv", "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.writer(f, delimiter=";")
        escritor.writerow(["condicion"] + COLUMNAS)
        for c, _ in CONDICIONES:
            escritor.writerow([c] + [datos[c][0][k] for k in COLUMNAS])

    print("\n".join(md[:9]))
    print("\nGuardado en resultados/comparacion.md y resultados/comparacion.csv")


if __name__ == "__main__":
    main()
