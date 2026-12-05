# ============================================================
# PROBAR EL MODELO CON TUS PROPIAS INCIDENCIAS
#
# Carga Qwen3-0.6B y el adaptador LoRA (por defecto, desde Hugging Face Hub)
# y clasifica lo que escribas. Muestra también la respuesta del modelo base
# sin entrenar, para comparar.
#
# Ejecutar:
#   python probar.py
#   python probar.py --texto "La VPN no conecta y no puedo trabajar"
#   python probar.py --adaptador modelos/lora-soporte     (copia local)
# ============================================================

import argparse
import os

from practica7.esquema import validar
from practica7.modelo import cargar_modelo, cargar_tokenizer, generar
from practica7.prompts import mensajes_basicos

ADAPTADOR_HUB = "JPenalver/qwen3-0.6b-lora-soporte-acme"


def mostrar(nombre, modelo, tokenizer, incidencia, desactivar_lora=False):
    mensajes = mensajes_basicos(incidencia)
    if desactivar_lora:
        with modelo.disable_adapter():  # mismo modelo, sin la capa LoRA
            r = generar(modelo, tokenizer, mensajes)
    else:
        r = generar(modelo, tokenizer, mensajes)

    valida, objeto, motivo = validar(r["salida"])
    print(f"\n  [{nombre}] ({r['duracion_s']} s)")
    if valida:
        print(f"    Categoría: {objeto['categoria']}")
        print(f"    Prioridad: {objeto['prioridad']}")
        print(f"    Respuesta: {objeto['respuesta']}")
    else:
        print(f"    JSON NO VÁLIDO ({motivo})")
        print(f"    Salida original: {r['salida']}")


def main():
    argumentos = argparse.ArgumentParser(description="Prueba el clasificador de incidencias.")
    argumentos.add_argument("--adaptador", default=os.getenv("HF_REPO_ADAPTADOR") or ADAPTADOR_HUB,
                            help="Repositorio del Hub o carpeta local del adaptador")
    argumentos.add_argument("--texto", help="Una incidencia; sin este argumento se abre un modo interactivo")
    argumentos.add_argument("--solo-lora", action="store_true", help="No mostrar el modelo base")
    opciones = argumentos.parse_args()

    print(f"Cargando Qwen3-0.6B + adaptador {opciones.adaptador} ...")
    tokenizer = cargar_tokenizer()
    modelo = cargar_modelo(adaptador=opciones.adaptador)

    def clasificar(incidencia):
        print(f"\nIncidencia: {incidencia}")
        if not opciones.solo_lora:
            mostrar("Modelo base, sin entrenar", modelo, tokenizer, incidencia, desactivar_lora=True)
        mostrar("Modelo entrenado con LoRA", modelo, tokenizer, incidencia)

    if opciones.texto:
        clasificar(opciones.texto)
        return

    print("\nEscribe una incidencia de soporte (o 'salir' para terminar).")
    while True:
        try:
            incidencia = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if incidencia.lower() in {"salir", "exit", "quit"}:
            break
        if incidencia:
            clasificar(incidencia)


if __name__ == "__main__":
    main()
