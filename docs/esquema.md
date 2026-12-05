# Esquema de la tarea (definido antes de generar los datos)

Clasificar incidencias **ficticias** de soporte técnico de *Acme Cloud* (empresa inventada)
y devolver un JSON con categoría, prioridad y una respuesta breve.

## Campos del JSON

La salida del modelo debe ser **únicamente** un objeto JSON con exactamente estos tres campos:

```json
{"categoria": "red", "prioridad": "alta", "respuesta": "Texto breve para el usuario."}
```

| Campo | Tipo | Valores |
|---|---|---|
| `categoria` | texto | Uno de los 6 valores de la tabla de categorías |
| `prioridad` | texto | Uno de los 4 valores de la tabla de prioridades |
| `respuesta` | texto | Respuesta en español, no vacía, de máximo 200 caracteres |

## Categorías

| Valor | Incluye |
|---|---|
| `acceso` | Contraseñas, cuentas bloqueadas, permisos, doble factor, inicio de sesión |
| `facturacion` | Facturas, cobros, pagos, recibos, datos fiscales |
| `red` | Wifi, VPN, cable, conexión a Internet, carpetas de red |
| `correo` | Correo electrónico, calendario, listas de distribución, adjuntos |
| `hardware` | Portátiles, pantallas, impresoras, teclados, ratones, proyectores |
| `software` | Aplicaciones, instalaciones, actualizaciones, licencias, errores de programas |

## Prioridades

| Valor | Criterio |
|---|---|
| `critica` | Afecta a muchas personas o a todo un servicio, o hay un posible incidente de seguridad |
| `alta` | Una persona no puede trabajar o está bloqueada en una tarea urgente |
| `media` | Funciona con fallos o existe una alternativa temporal |
| `baja` | Consulta, petición o mejora sin impacto en el trabajo |

## Validador único

`practica7/esquema.py · validar(salida)` es el **único** validador para las tres condiciones:

1. La salida original del modelo, solo con los espacios del principio y del final eliminados,
   se interpreta con `json.loads`. **No** se eliminan bloques de código, texto adicional ni se
   repara nada.
2. Debe ser un objeto con **exactamente** los campos `categoria`, `prioridad` y `respuesta`.
3. `categoria` y `prioridad` deben ser valores permitidos; `respuesta` debe ser texto no vacío de
   máximo 200 caracteres.

Si falla cualquier paso, la salida es **JSON no válido** y cuenta como error en categoría y prioridad.
