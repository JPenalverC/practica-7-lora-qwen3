# ============================================================
# RECARGA DEL ADAPTADOR DESDE HUGGING FACE HUB Y PREDICCIÓN
#
# Descarga el adaptador del Hub en una carpeta limpia (no usa la copia
# local de modelos/), lo monta sobre el modelo base y clasifica una
# incidencia del test con las mismas instrucciones y el mismo validador.
#
# Ejecutar: python recargar_desde_hub.py --repo USUARIO/qwen3-0.6b-lora-soporte-acme
# ============================================================

import argparse
import json
import os
import tempfile

from huggingface_hub import snapshot_download

from practica7.config import CARPETA_RESULTADOS, cargar_split
from practica7.esquema import validar
from practica7.modelo import cargar_modelo, cargar_tokenizer, generar
from practica7.prompts import mensajes_basicos


def main():
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument("--repo", default=os.getenv("HF_REPO_ADAPTADOR"))
    argumentos.add_argument("--id", default="te-012", help="Incidencia del test que se clasifica")
    opciones = argumentos.parse_args()
    if not opciones.repo:
        raise SystemExit("Indica --repo usuario/nombre o HF_REPO_ADAPTADOR en .env")

    with tempfile.TemporaryDirectory() as carpeta:
        # Descarga nueva desde el Hub, sin reutilizar la caché ni la carpeta local.
        ruta = snapshot_download(opciones.repo, local_dir=carpeta, force_download=True)
        archivos = sorted(os.listdir(ruta))
        print(f"Descargado desde el Hub: {opciones.repo} -> {archivos}")

        tokenizer = cargar_tokenizer()
        modelo = cargar_modelo(adaptador=ruta)

        caso = next(c for c in cargar_split("test") if c["id"] == opciones.id)
        r = generar(modelo, tokenizer, mensajes_basicos(caso["incidencia"]))

    valida, objeto, motivo = validar(r["salida"])
    resultado = {
        "repo": opciones.repo,
        "archivos_descargados": archivos,
        "incidencia": caso["incidencia"],
        "esperado": {"categoria": caso["categoria"], "prioridad": caso["prioridad"]},
        "salida_original": r["salida"],
        "json_valido": valida,
        "motivo_validador": motivo,
        "acierta_categoria": valida and objeto["categoria"] == caso["categoria"],
        "acierta_prioridad": valida and objeto["prioridad"] == caso["prioridad"],
    }
    (CARPETA_RESULTADOS / "recarga_hub.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + "\n",
                                                         encoding="utf-8")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
