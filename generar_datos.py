# ============================================================
# GENERACIÓN DE DATOS SINTÉTICOS (reproducible, semilla fija)
#
# Incidencias ficticias de soporte de Acme Cloud (empresa inventada).
# Sin datos personales: no hay nombres, correos, teléfonos ni claves.
#
# Separación SIN fuga entre grupos: cada "problema" (tipo de incidencia)
# pertenece a un único grupo (train, validación o test). Así el test no
# contiene paráfrasis de problemas vistos en el entrenamiento.
#
# Salida: datos/train.jsonl (240), datos/validacion.jsonl (30),
#         datos/test.jsonl (30) y datos/manifiesto.json
#
# Ejecutar: python generar_datos.py
# ============================================================

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from practica7.esquema import CATEGORIAS, LONGITUD_MAXIMA_RESPUESTA, PRIORIDADES, a_json

SEMILLA = 2026
CARPETA = Path(__file__).resolve().parent / "datos"
TAMANOS = {"train": 240, "validacion": 30, "test": 30}

B, M, A, C = "baja", "media", "alta", "critica"

# ------------------------------------------------------------
# PROBLEMAS POR CATEGORÍA
# (id, [redacciones], consejo para la respuesta, prioridades posibles)
# Las prioridades posibles siguen docs/esquema.md: los posibles problemas de seguridad
# y los que afectan a muchas personas por su propia redacción son siempre 'critica'.
# ------------------------------------------------------------
PROBLEMAS = {
    "acceso": [
        ("a01", ["No puedo iniciar sesión en el portal, dice que la contraseña es incorrecta",
                 "El portal rechaza mi contraseña aunque estoy seguro de que es la correcta"],
         "Usa la opción '¿Has olvidado tu contraseña?' del portal para restablecerla.", [M, A, C]),
        ("a02", ["Mi cuenta se ha bloqueado después de varios intentos fallidos",
                 "Al entrar me aparece el aviso de cuenta bloqueada"],
         "Hemos pedido el desbloqueo de la cuenta; espera unos minutos y vuelve a intentarlo.", [M, A]),
        ("a03", ["No me llega el código del doble factor al móvil",
                 "La aplicación de autenticación no acepta los códigos de verificación"],
         "Comprueba que la hora del móvil es automática y solicita un código nuevo.", [M, A, C]),
        ("a04", ["Necesito permisos de lectura en la carpeta compartida de marketing",
                 "Pido acceso a la carpeta de proyectos del equipo de diseño"],
         "Hemos enviado la solicitud de permisos al responsable de la carpeta.", [B, M]),
        ("a05", ["Alguien ha cambiado mi contraseña sin que yo lo pidiera",
                 "Me llegan avisos de inicios de sesión en mi cuenta desde otro país"],
         "Hemos bloqueado la cuenta de forma preventiva y el equipo de seguridad la revisará.", [C]),
        ("a06", ["¿Cada cuánto tiempo hay que cambiar la contraseña?",
                 "¿Qué requisitos tiene que cumplir una contraseña nueva?"],
         "Puedes consultar la política de contraseñas en la intranet, apartado Seguridad.", [B]),
        ("a07", ["Un compañero nuevo todavía no tiene usuario para entrar al sistema",
                 "Falta dar de alta la cuenta de la persona que se incorpora el lunes"],
         "Hemos iniciado el alta del usuario; recibirá las credenciales en su correo.", [B, M, A]),
        ("a08", ["Me sale 'acceso denegado' al abrir la aplicación de recursos humanos",
                 "La intranet dice que no tengo permisos desde ayer"],
         "Estamos revisando los permisos asignados a tu usuario.", [M, A, C]),
        ("a09", ["El inicio de sesión único no funciona y me pide la contraseña en cada aplicación",
                 "Tengo que identificarme otra vez en cada programa, el acceso único ya no va"],
         "Cierra sesión en todas las aplicaciones y vuelve a entrar desde el portal.", [B, M, A]),
        ("a10", ["He olvidado la respuesta de la pregunta de seguridad",
                 "Quiero cambiar el móvil asociado a mi cuenta para recuperar el acceso"],
         "Puedes actualizar tus datos de recuperación en el portal, sección Mi cuenta.", [B, M]),
        ("a11", ["Mi contraseña ha caducado y no me deja crear una nueva",
                 "Al renovar la contraseña aparece un error y no se guarda"],
         "Asegúrate de que la nueva contraseña cumple la política y no repite las anteriores.", [M, A]),
        ("a12", ["La sesión de la herramienta de tickets se cierra sola a los pocos minutos",
                 "No consigo mantener la sesión abierta en la herramienta de tickets"],
         "Borra las cookies del navegador y vuelve a iniciar sesión.", [M, A, C]),
    ],
    "facturacion": [
        ("f01", ["No encuentro la factura de este mes en el portal",
                 "La factura de noviembre no aparece en el historial"],
         "Las facturas se publican el día 5; si ya ha pasado, te la reenviaremos por correo.", [B, M]),
        ("f02", ["Nos han cobrado dos veces la misma factura",
                 "Aparece un cargo duplicado en la tarjeta de la empresa"],
         "Hemos abierto una revisión del cobro duplicado con el departamento financiero.", [M, A, C]),
        ("f03", ["El importe de la factura no coincide con el plan contratado",
                 "La última factura es más alta de lo que debería según nuestro plan"],
         "Revisaremos las líneas de la factura y te confirmaremos el importe correcto.", [B, M, A]),
        ("f04", ["Quiero cambiar los datos fiscales de la empresa en las facturas",
                 "Necesito que las facturas salgan con la nueva dirección fiscal"],
         "Puedes actualizarlos en Cuenta > Facturación > Datos de empresa.", [B, M]),
        ("f05", ["El pago con tarjeta se rechaza al renovar la suscripción",
                 "No se puede completar el pago de la renovación anual"],
         "Comprueba la caducidad de la tarjeta o usa otro método de pago desde el portal.", [M, A, C]),
        ("f06", ["¿Se puede pagar por transferencia en lugar de con tarjeta?",
                 "¿Qué formas de pago aceptáis para las facturas?"],
         "Puedes elegir domiciliación, transferencia o tarjeta en Cuenta > Facturación.", [B]),
        ("f07", ["Necesito un duplicado de una factura del año pasado",
                 "Me piden una copia de una factura antigua para una auditoría"],
         "Puedes descargar las facturas antiguas desde el historial del portal.", [B, M]),
        ("f08", ["Hemos recibido un aviso de impago aunque la factura está pagada",
                 "Nos avisan de que suspenderán el servicio por una factura que ya pagamos"],
         "Hemos pedido a administración que verifique el pago y detenga el aviso.", [M, A, C]),
        ("f09", ["El portal de facturación da error al descargar el PDF",
                 "La factura se descarga en blanco"],
         "Prueba con otro navegador; mientras tanto te enviaremos la factura por correo.", [B, M, A]),
        ("f10", ["Queremos cambiar la cuenta bancaria de la domiciliación",
                 "Hay que actualizar la cuenta donde se cargan los recibos"],
         "Puedes cambiarla en Cuenta > Facturación > Método de pago.", [B, M]),
        ("f11", ["Nos facturan licencias de usuarios que ya no están en la empresa",
                 "Seguimos pagando cuentas de personas dadas de baja"],
         "Revisaremos las licencias activas y aplicaremos el abono que corresponda.", [B, M]),
        ("f12", ["La factura rectificativa que pedimos no ha llegado",
                 "Seguimos esperando la factura corregida que solicitamos"],
         "Hemos reclamado la factura rectificativa a administración.", [B, M, A]),
    ],
    "red": [
        ("r01", ["La wifi de la oficina se desconecta cada pocos minutos",
                 "La conexión inalámbrica se cae continuamente"],
         "Olvida la red wifi y vuelve a conectarte; revisaremos el punto de acceso.", [M, A, C]),
        ("r02", ["La VPN no conecta desde casa",
                 "Al conectar la VPN aparece un error de tiempo de espera"],
         "Reinicia el cliente de VPN y comprueba que tu conexión a Internet funciona.", [M, A, C]),
        ("r03", ["No hay Internet en la sala de reuniones",
                 "En la sala grande no funciona la conexión a Internet"],
         "Comprueba que el cable de red está conectado; enviaremos a un técnico.", [M, A, C]),
        ("r04", ["Abrir archivos de la carpeta compartida va lentísimo",
                 "Copiar documentos desde el servidor de archivos tarda muchísimo"],
         "Estamos revisando el rendimiento del servidor de archivos.", [M, A, C]),
        ("r05", ["No veo la unidad de red del departamento",
                 "Ha desaparecido la unidad de red Z: del explorador"],
         "Vuelve a conectar la unidad de red desde el Explorador de archivos o reinicia sesión.", [M, A]),
        ("r06", ["¿Cómo se puede conectar a la wifi un visitante?",
                 "¿Cómo le damos Internet a un proveedor que viene mañana a la oficina?"],
         "Los visitantes pueden usar la red de invitados; recepción les facilita el acceso.", [B]),
        ("r07", ["El cable de red de mi puesto no da conexión",
                 "La toma de red de la mesa no funciona"],
         "Prueba con otra toma de red; enviaremos a un técnico a revisar la tuya.", [M, A]),
        ("r08", ["Las videollamadas se cortan por la conexión",
                 "En las videollamadas la imagen se congela constantemente"],
         "Conéctate por cable si es posible; revisaremos la calidad de la red.", [B, M, A]),
        ("r09", ["La VPN conecta pero no llego a los servidores internos",
                 "Con la VPN activa no carga ninguna aplicación interna"],
         "Desconecta y vuelve a conectar la VPN; estamos revisando las rutas de red.", [M, A, C]),
        ("r10", ["La señal wifi no llega bien al almacén",
                 "Queremos ampliar la cobertura wifi en la planta baja"],
         "Valoraremos instalar un punto de acceso adicional en esa zona.", [B, M]),
        ("r11", ["Algunas páginas web no cargan desde la red de la oficina",
                 "Ciertas webs dan error solo cuando estoy conectado en la oficina"],
         "Vacía la caché del navegador; revisaremos el filtro web.", [B, M, A]),
        ("r12", ["No hay conexión a Internet en la sede de Sevilla",
                 "Se ha caído Internet en toda la oficina de Bilbao"],
         "Hemos avisado al proveedor de la línea y un técnico está revisando el router.", [C]),
    ],
    "correo": [
        ("c01", ["No me llegan los correos de clientes externos",
                 "Los mensajes de fuera de la empresa no entran en el buzón"],
         "Revisa la carpeta de correo no deseado; estamos comprobando los filtros.", [M, A, C]),
        ("c02", ["No puedo enviar correos con adjuntos grandes",
                 "Me rebota un correo por el tamaño del archivo adjunto"],
         "El límite es de 25 MB; comparte los archivos grandes mediante un enlace.", [B, M]),
        ("c03", ["El buzón está lleno y no recibo mensajes nuevos",
                 "Me avisa de que he superado el espacio del buzón"],
         "Vacía la papelera y archiva correos antiguos para liberar espacio.", [M, A]),
        ("c04", ["Quiero crear una lista de distribución para mi equipo",
                 "Necesitamos una dirección de correo común para el departamento"],
         "Hemos registrado la petición; te avisaremos cuando esté creada.", [B]),
        ("c05", ["Las reuniones del calendario no se sincronizan con el móvil",
                 "El calendario del móvil no muestra las citas nuevas"],
         "Elimina y vuelve a añadir la cuenta de correo en el móvil.", [B, M, A]),
        ("c06", ["He recibido un correo sospechoso que pide mi contraseña",
                 "Un compañero ha abierto el enlace de un correo de phishing"],
         "No abras enlaces ni respondas; el equipo de seguridad analizará el mensaje.", [C]),
        ("c07", ["Outlook se queda cargando y no abre",
                 "El programa de correo se cuelga al arrancar"],
         "Inicia Outlook en modo seguro; si no abre, repararemos el perfil.", [M, A, C]),
        ("c08", ["Necesito activar una respuesta automática para mis vacaciones",
                 "¿Cómo configuro el mensaje de fuera de la oficina?"],
         "Puedes activarla en Configuración > Respuestas automáticas.", [B]),
        ("c09", ["Los correos salen con una firma antigua",
                 "Quiero actualizar la firma de mis correos"],
         "Actualiza la firma en Configuración > Firma de correo.", [B]),
        ("c10", ["No puedo abrir el buzón compartido de soporte",
                 "El buzón compartido del equipo ha desaparecido de mi correo"],
         "Comprobaremos los permisos del buzón compartido.", [M, A, C]),
        ("c11", ["Los correos tardan horas en llegar",
                 "Los mensajes llegan con mucho retraso"],
         "Estamos revisando la cola de mensajes del servidor de correo.", [M, A, C]),
        ("c12", ["Quiero recuperar un correo que borré por error",
                 "He eliminado sin querer una carpeta del correo"],
         "Revisa Elementos eliminados; podemos restaurar mensajes de hasta 30 días.", [B, M, A]),
    ],
    "hardware": [
        ("h01", ["El portátil no enciende",
                 "Mi portátil no arranca aunque está cargado"],
         "Mantén pulsado el botón de encendido 15 segundos con el cargador conectado.", [M, A]),
        ("h02", ["La impresora de la segunda planta no imprime",
                 "La impresora deja los trabajos en cola y no saca nada"],
         "Comprueba papel y tóner; enviaremos a un técnico si sigue sin imprimir.", [B, M, A, C]),
        ("h03", ["La pantalla externa no da imagen",
                 "El monitor se queda en negro al conectar el portátil"],
         "Revisa el cable y pulsa Windows + P para elegir la pantalla.", [B, M, A]),
        ("h04", ["Varias teclas del teclado no responden",
                 "El teclado escribe letras repetidas"],
         "Prueba otro puerto USB; si continúa, te cambiaremos el teclado.", [B, M]),
        ("h05", ["El proyector de la sala de reuniones no funciona",
                 "El proyector no detecta el portátil"],
         "Comprueba que el proyector está en la entrada HDMI correcta; enviaremos a un técnico.", [M, A]),
        ("h06", ["Necesito un ratón nuevo",
                 "Me gustaría pedir unos auriculares con micrófono"],
         "Hemos registrado la petición de material; te avisaremos cuando esté disponible.", [B]),
        ("h07", ["El portátil se calienta mucho y se apaga solo",
                 "El ventilador hace mucho ruido y el equipo se reinicia"],
         "Úsalo sobre una superficie dura y guarda tu trabajo; revisaremos el equipo.", [M, A]),
        ("h08", ["La batería del portátil dura menos de una hora",
                 "El portátil se descarga enseguida"],
         "Trabaja con el cargador conectado; valoraremos cambiar la batería.", [B, M]),
        ("h09", ["Se ha roto la pantalla del portátil",
                 "La pantalla del portátil tiene una raya y no se ve bien"],
         "Conecta una pantalla externa de momento; tramitaremos la reparación.", [M, A]),
        ("h10", ["Los ordenadores de recepción no se encienden tras el corte de luz",
                 "Ningún equipo de la planta arranca después del apagón"],
         "Comprueba que la regleta y el SAI están encendidos; enviaremos a un técnico.", [C]),
        ("h11", ["La webcam no funciona en las videollamadas",
                 "La cámara del portátil sale en negro"],
         "Revisa los permisos de cámara de la aplicación y que no esté tapada.", [B, M, A]),
        ("h12", ["El escáner no guarda los documentos en la carpeta",
                 "Escaneo documentos pero no aparecen en ningún sitio"],
         "Revisa la carpeta de destino configurada en el escáner.", [B, M, A]),
    ],
    "software": [
        ("s01", ["La aplicación de contabilidad se cierra sola",
                 "El programa de contabilidad se bloquea al guardar"],
         "Actualiza la aplicación a la última versión y reinicia el equipo.", [M, A, C]),
        ("s02", ["Necesito instalar un programa para editar PDF",
                 "¿Me podéis instalar un editor de PDF?"],
         "Puedes instalarlo desde el Centro de software de la empresa.", [B]),
        ("s03", ["Excel da error al abrir archivos grandes",
                 "Las hojas de cálculo grandes no abren en Excel"],
         "Guarda una copia y ábrela con Excel de 64 bits; revisaremos la instalación.", [B, M, A]),
        ("s04", ["La licencia de Office ha caducado",
                 "Office dice que el producto no está activado"],
         "Cierra sesión en Office y vuelve a entrar con tu cuenta corporativa.", [M, A, C]),
        ("s05", ["Una actualización de Windows no termina de instalarse",
                 "El equipo se queda reiniciando por una actualización"],
         "Reinicia el equipo conectado a la corriente y deja que termine la actualización.", [B, M, A]),
        ("s06", ["El antivirus ha detectado una amenaza en mi equipo",
                 "Me sale un aviso de virus y el ordenador va raro"],
         "Desconecta el equipo de la red; el equipo de seguridad lo revisará.", [C]),
        ("s07", ["El CRM va muy lento",
                 "La herramienta de clientes tarda mucho en guardar los cambios"],
         "Estamos revisando el rendimiento del CRM.", [M, A, C]),
        ("s08", ["¿Hay alguna formación sobre la nueva versión del ERP?",
                 "¿Dónde puedo aprender a usar el nuevo ERP?"],
         "Puedes consultar el calendario de formaciones en la intranet.", [B]),
        ("s09", ["Teams no deja compartir la pantalla",
                 "Al compartir pantalla en Teams los demás la ven en negro"],
         "Comprueba los permisos de grabación de pantalla y reinicia Teams.", [B, M, A]),
        ("s10", ["El programa de nóminas da un error al generar los recibos",
                 "La aplicación de nóminas falla al cerrar el mes"],
         "Anota el mensaje de error; el equipo de aplicaciones lo revisará.", [M, A, C]),
        ("s11", ["Quiero que se instale Firefox en mi equipo",
                 "¿Se puede instalar otro navegador en mi ordenador?"],
         "Puedes instalarlo desde el Centro de software de la empresa.", [B]),
        ("s12", ["La aplicación de gastos no sincroniza los justificantes",
                 "Los gastos que subo desde el móvil no aparecen en la aplicación"],
         "Cierra sesión en la aplicación y vuelve a entrar para forzar la sincronización.", [B, M, A]),
    ],
}

# Asignación de problemas a validación y test, fijada antes de generar los datos.
# El resto de problemas de cada categoría va a entrenamiento.
VALIDACION = {"a03", "a06", "f05", "f07", "r02", "r06", "c06", "c08", "h05", "h06", "s02", "s06"}
TEST = {"a05", "a09", "f08", "f06", "r09", "r10", "c11", "c02", "h10", "h03", "s10", "s09"}

# ------------------------------------------------------------
# FRASES QUE INDICAN EL IMPACTO (determinan la prioridad)
# ------------------------------------------------------------
IMPACTO = {
    C: ["Le pasa a toda la oficina.",
        "Afecta a todo el departamento, unas 30 personas.",
        "Está pasando en todas las sedes desde esta mañana.",
        "Nadie del equipo puede trabajar.",
        "Los clientes también se están viendo afectados.",
        "Es general: lo tienen todos los compañeros de la planta.",
        "Llevamos una hora toda la empresa así.",
        "Afecta a todo el equipo de atención al cliente."],
    A: ["No puedo trabajar hasta que se solucione.",
        "Estoy totalmente bloqueado.",
        "Tengo que entregar un informe hoy y no puedo.",
        "Tengo un cliente esperando.",
        "Me impide hacer cualquier tarea.",
        "Es urgente: tengo una reunión con un cliente en una hora.",
        "Estoy parado desde primera hora.",
        "Hoy es el cierre de mes y lo necesito ya."],
    M: ["Puedo seguir trabajando, aunque es incómodo.",
        "De momento uso el equipo de un compañero.",
        "Funciona a ratos.",
        "Va lento, pero al final funciona.",
        "He encontrado una forma de salir del paso.",
        "Me está retrasando un poco.",
        "Mientras tanto lo hago desde el móvil.",
        "No es grave, pero se repite varias veces al día."],
    B: ["No es urgente.",
        "Cuando podáis, sin prisa.",
        "Es solo una consulta.",
        "No me impide trabajar.",
        "Lo comento por si se puede mejorar.",
        "Lo necesito para la semana que viene.",
        "Cuando tengáis un momento.",
        "Simplemente quería saberlo."],
}

SALUDOS = ["", "", "Hola.", "Buenos días.", "Buenas tardes.", "Hola, equipo de soporte."]
CONTEXTOS = ["", "", "", "Trabajo en contabilidad.", "Soy del equipo de ventas.", "Escribo desde el almacén.",
             "Estoy teletrabajando.", "Soy de recursos humanos.", "Escribo desde la oficina de Madrid.",
             "Soy del equipo de marketing.", "Trabajo en logística."]
DESPEDIDAS = ["", "", "Gracias.", "Gracias de antemano.", "¿Podéis revisarlo?", "Un saludo.", "Quedo atento."]

CIERRE_RESPUESTA = {
    C: "Lo tratamos como incidencia crítica y ya estamos trabajando en ello.",
    A: "Le damos prioridad alta y te contactaremos en breve.",
    M: "Lo revisaremos con prioridad media.",
    B: "Lo atenderemos en cuanto sea posible.",
}


def redactar(azar, problema, prioridad):
    texto = azar.choice(problema)
    if not texto.endswith("?"):
        texto += "."
    partes = [azar.choice(SALUDOS), azar.choice(CONTEXTOS), texto,
              azar.choice(IMPACTO[prioridad]), azar.choice(DESPEDIDAS)]
    return " ".join(p for p in partes if p)


def normalizar(texto):
    return " ".join(texto.lower().split())


def generar():
    azar = random.Random(SEMILLA)
    grupos = {"train": [], "validacion": [], "test": []}
    for categoria, problemas in PROBLEMAS.items():
        for pid, _, _, _ in problemas:
            grupo = "validacion" if pid in VALIDACION else "test" if pid in TEST else "train"
            grupos[grupo].append((categoria, pid))

    vistos = set()
    datos = {}
    for grupo, problemas_grupo in grupos.items():
        # Reparto equilibrado: el mismo número de ejemplos por categoría y,
        # dentro de cada categoría, entre sus problemas.
        por_categoria = TAMANOS[grupo] // len(CATEGORIAS)
        cuotas = []
        for categoria in CATEGORIAS:
            propios = [p for c, p in problemas_grupo if c == categoria]
            base, resto = divmod(por_categoria, len(propios))
            cuotas += [base + (1 if i < resto else 0) for i in range(len(propios))]

        filas = []
        for (categoria, pid), cuota in zip(problemas_grupo, cuotas):
            _, redacciones, consejo, prioridades = next(p for p in PROBLEMAS[categoria] if p[0] == pid)
            for k in range(cuota):
                prioridad = prioridades[k % len(prioridades)]  # reparto equilibrado de prioridades
                for _ in range(200):
                    texto = redactar(azar, redacciones, prioridad)
                    if normalizar(texto) not in vistos:
                        break
                else:
                    raise RuntimeError(f"No se pudo generar un texto único para {pid}")
                vistos.add(normalizar(texto))
                respuesta = f"{consejo} {CIERRE_RESPUESTA[prioridad]}"
                assert len(respuesta) <= LONGITUD_MAXIMA_RESPUESTA, (pid, len(respuesta))
                filas.append({"problema_id": pid, "incidencia": texto, "categoria": categoria,
                              "prioridad": prioridad, "respuesta": respuesta})

        azar.shuffle(filas)
        prefijo = {"train": "tr", "validacion": "va", "test": "te"}[grupo]
        for i, fila in enumerate(filas, 1):
            fila["id"] = f"{prefijo}-{i:03d}"
        datos[grupo] = [{"id": f["id"], **{k: v for k, v in f.items() if k != "id"}} for f in filas]
    return datos


def main():
    datos = generar()
    CARPETA.mkdir(exist_ok=True)
    manifiesto = {"semilla": SEMILLA, "categorias": CATEGORIAS, "prioridades": PRIORIDADES, "grupos": {}}

    for grupo, filas in datos.items():
        ruta = CARPETA / f"{grupo}.jsonl"
        contenido = "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in filas)
        ruta.write_text(contenido, encoding="utf-8", newline="\n")  # mismos bytes en cualquier sistema
        manifiesto["grupos"][grupo] = {
            "archivo": ruta.name,
            "ejemplos": len(filas),
            "sha256": hashlib.sha256(contenido.encode("utf-8")).hexdigest(),
            "problemas": sorted({f["problema_id"] for f in filas}),
            "categorias": dict(Counter(f["categoria"] for f in filas)),
            "prioridades": dict(Counter(f["prioridad"] for f in filas)),
        }
        print(f"{grupo:11} {len(filas):4} ejemplos · prioridades {dict(Counter(f['prioridad'] for f in filas))}")

    # Comprobación de la ausencia de duplicados entre grupos.
    textos = {g: {normalizar(f["incidencia"]) for f in filas} for g, filas in datos.items()}
    problemas = {g: set(m["problemas"]) for g, m in manifiesto["grupos"].items()}
    for g1, g2 in [("train", "validacion"), ("train", "test"), ("validacion", "test")]:
        assert not textos[g1] & textos[g2], f"Textos duplicados entre {g1} y {g2}"
        assert not problemas[g1] & problemas[g2], f"Problemas compartidos entre {g1} y {g2}"
    manifiesto["comprobaciones"] = "sin textos duplicados ni problemas compartidos entre grupos"

    (CARPETA / "manifiesto.json").write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    print("Sin duplicados entre grupos. Manifiesto: datos/manifiesto.json")


if __name__ == "__main__":
    main()
