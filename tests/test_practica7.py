# ============================================================
# PRUEBAS: validador, separación de datos, prompts y chat template
# Ejecutar: python -m unittest -v
# ============================================================

import hashlib
import json
import unittest

from practica7.config import CARPETA_DATOS, cargar_split
from practica7.esquema import CATEGORIAS, PRIORIDADES, a_json, validar
from practica7.prompts import INSTRUCCIONES_BASICAS, cargar_fewshot, mensajes_basicos, mensajes_fewshot


class TestValidador(unittest.TestCase):

    def test_json_correcto(self):
        ok, objeto, _ = validar(a_json("red", "alta", "Reinicia el router."))
        self.assertTrue(ok)
        self.assertEqual(objeto["categoria"], "red")

    def test_admite_solo_espacios_extremos(self):
        self.assertTrue(validar('  \n{"categoria": "red", "prioridad": "alta", "respuesta": "x"}\n ')[0])

    def test_no_repara_nada(self):
        casos = [
            '```json\n{"categoria": "red", "prioridad": "alta", "respuesta": "x"}\n```',  # bloque de código
            'Aquí tienes: {"categoria": "red", "prioridad": "alta", "respuesta": "x"}',    # texto adicional
            "{'categoria': 'red', 'prioridad': 'alta', 'respuesta': 'x'}",                # comillas simples
            '{"categoria": "red", "prioridad": "alta", "respuesta": "x"',                 # cortado
            '<think>\n</think>{"categoria": "red", "prioridad": "alta", "respuesta": "x"}',
        ]
        for salida in casos:
            with self.subTest(salida=salida):
                self.assertFalse(validar(salida)[0])

    def test_campos_y_valores(self):
        casos = [
            '{"categoria": "red", "prioridad": "alta"}',                                        # falta campo
            '{"categoria": "red", "prioridad": "alta", "respuesta": "x", "extra": 1}',          # campo de más
            '{"categoria": "redes", "prioridad": "alta", "respuesta": "x"}',                    # categoría inválida
            '{"categoria": "red", "prioridad": "urgente", "respuesta": "x"}',                   # prioridad inválida
            '{"categoria": "red", "prioridad": "alta", "respuesta": ""}',                       # respuesta vacía
            json.dumps({"categoria": "red", "prioridad": "alta", "respuesta": "x" * 201}),       # demasiado larga
            '["red", "alta", "x"]',                                                             # no es objeto
        ]
        for salida in casos:
            with self.subTest(salida=salida):
                self.assertFalse(validar(salida)[0])


class TestDatos(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.grupos = {g: cargar_split(g) for g in ("train", "validacion", "test")}
        cls.manifiesto = json.loads((CARPETA_DATOS / "manifiesto.json").read_text(encoding="utf-8"))

    def test_tamanos(self):
        self.assertTrue(150 <= len(self.grupos["train"]) <= 300)
        self.assertEqual(len(self.grupos["validacion"]), 30)
        self.assertEqual(len(self.grupos["test"]), 30)

    def test_sin_duplicados_entre_grupos(self):
        textos = {g: {" ".join(e["incidencia"].lower().split()) for e in filas} for g, filas in self.grupos.items()}
        ids = {g: {e["id"] for e in filas} for g, filas in self.grupos.items()}
        for g1, g2 in [("train", "validacion"), ("train", "test"), ("validacion", "test")]:
            self.assertFalse(textos[g1] & textos[g2], f"{g1}/{g2}")
            self.assertFalse(ids[g1] & ids[g2], f"{g1}/{g2}")
        total = sum(len(f) for f in self.grupos.values())
        self.assertEqual(len(set().union(*textos.values())), total, "Hay textos repetidos")

    def test_tipos_de_problema_separados(self):
        problemas = {g: {e["problema_id"] for e in filas} for g, filas in self.grupos.items()}
        self.assertFalse(problemas["train"] & problemas["test"])
        self.assertFalse(problemas["train"] & problemas["validacion"])
        self.assertFalse(problemas["validacion"] & problemas["test"])

    def test_etiquetas_validas_y_respuesta_valida(self):
        for filas in self.grupos.values():
            for e in filas:
                self.assertIn(e["categoria"], CATEGORIAS)
                self.assertIn(e["prioridad"], PRIORIDADES)
                self.assertTrue(validar(a_json(e["categoria"], e["prioridad"], e["respuesta"]))[0])

    def test_archivos_coinciden_con_el_manifiesto(self):
        for grupo, info in self.manifiesto["grupos"].items():
            contenido = (CARPETA_DATOS / info["archivo"]).read_bytes()
            self.assertEqual(hashlib.sha256(contenido).hexdigest(), info["sha256"], grupo)


class TestPrompts(unittest.TestCase):

    def test_base_y_lora_usan_las_mismas_instrucciones(self):
        mensajes = mensajes_basicos("La VPN no conecta.")
        self.assertEqual(mensajes[0], {"role": "system", "content": INSTRUCCIONES_BASICAS})
        self.assertEqual(len(mensajes), 2)

    def test_fewshot_congelado_y_solo_con_ejemplos_del_train(self):
        version, ejemplos = cargar_fewshot()
        self.assertEqual(version, "v2")
        ids_train = {e["id"] for e in cargar_split("train")}
        self.assertTrue(all(e["id"] in ids_train for e in ejemplos))
        mensajes = mensajes_fewshot("Prueba", ejemplos)
        self.assertEqual(mensajes[0]["content"], INSTRUCCIONES_BASICAS)
        self.assertEqual(len(mensajes), 2 + 2 * len(ejemplos))


class TestChatTemplate(unittest.TestCase):
    """Usa el tokenizer de Qwen3 (descargado en la caché de Hugging Face)."""

    @classmethod
    def setUpClass(cls):
        from practica7.modelo import cargar_tokenizer, texto_prompt
        cls.tokenizer = cargar_tokenizer()
        cls.texto_prompt = staticmethod(texto_prompt)

    def test_sin_razonamiento_y_sin_tokens_duplicados(self):
        prompt = self.texto_prompt(self.tokenizer, mensajes_basicos("La VPN no conecta."))
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertEqual(prompt.count("<|im_start|>"), 3)
        self.assertEqual(prompt.count("<|im_end|>"), 2)
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        self.assertEqual(self.tokenizer.decode(ids), prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
