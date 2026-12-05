# Comparación en el test (30 incidencias)

Mismo modelo (`Qwen/Qwen3-0.6B`, revisión fija), mismo chat template (`enable_thinking=False`), decodificación voraz y `max_new_tokens=160` en las tres condiciones. Validador único: `practica7/esquema.py`. Una salida no válida cuenta como error en categoría y prioridad.

| Condición | JSON válido | Categoría | Prioridad | Ambas | Duración media | Tokens entrada | Tokens salida |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base + instrucciones básicas | 100.0 % | 40.0 % | 20.0 % | 6.7 % | 1.196 s | 346.3 | 51.8 |
| Base + few-shot (v2 congelada) | 100.0 % | 76.7 % | 43.3 % | 33.3 % | 1.148 s | 1457.3 | 47.3 |
| LoRA + instrucciones básicas | 100.0 % | 80.0 % | 90.0 % | 73.3 % | 2.146 s | 346.3 | 48.5 |

## Base + instrucciones básicas

**Categoría**

| esperado \ predicho | acceso | facturacion | red | correo | hardware | software | inválido |
|---|---|---|---|---|---|---|---|
| **acceso** | 3 | · | 2 | · | · | · | · |
| **facturacion** | · | · | 5 | · | · | · | · |
| **red** | · | · | 5 | · | · | · | · |
| **correo** | · | · | 2 | 3 | · | · | · |
| **hardware** | · | · | 5 | · | · | · | · |
| **software** | · | · | 4 | · | · | 1 | · |

**Prioridad**

| esperado \ predicho | baja | media | alta | critica | inválido |
|---|---|---|---|---|---|
| **baja** | · | 2 | 7 | · | · |
| **media** | · | · | 9 | · | · |
| **alta** | · | · | 6 | · | · |
| **critica** | · | · | 6 | · | · |

## Base + few-shot (v2 congelada)

**Categoría**

| esperado \ predicho | acceso | facturacion | red | correo | hardware | software | inválido |
|---|---|---|---|---|---|---|---|
| **acceso** | 5 | · | · | · | · | · | · |
| **facturacion** | · | 4 | · | · | · | 1 | · |
| **red** | · | · | 5 | · | · | · | · |
| **correo** | · | · | · | 5 | · | · | · |
| **hardware** | · | · | 3 | · | 2 | · | · |
| **software** | · | · | 3 | · | · | 2 | · |

**Prioridad**

| esperado \ predicho | baja | media | alta | critica | inválido |
|---|---|---|---|---|---|
| **baja** | 5 | 1 | 2 | 1 | · |
| **media** | 3 | 2 | 3 | 1 | · |
| **alta** | · | · | 1 | 5 | · |
| **critica** | · | 1 | · | 5 | · |

## LoRA + instrucciones básicas

**Categoría**

| esperado \ predicho | acceso | facturacion | red | correo | hardware | software | inválido |
|---|---|---|---|---|---|---|---|
| **acceso** | 5 | · | · | · | · | · | · |
| **facturacion** | · | 5 | · | · | · | · | · |
| **red** | · | · | 5 | · | · | · | · |
| **correo** | · | · | · | 5 | · | · | · |
| **hardware** | · | · | 1 | · | 4 | · | · |
| **software** | 1 | 2 | 2 | · | · | · | · |

**Prioridad**

| esperado \ predicho | baja | media | alta | critica | inválido |
|---|---|---|---|---|---|
| **baja** | 7 | 2 | · | · | · |
| **media** | · | 8 | 1 | · | · |
| **alta** | · | · | 6 | · | · |
| **critica** | · | · | · | 6 | · |
