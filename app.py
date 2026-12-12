# app.py
# App sencilla en Streamlit para predecir riesgo de deserción estudiantil
# usando modelo_rf.joblib y defaults.json (ver Contrato de Inferencia).
#
# Para correrla:  streamlit run app.py
# Los archivos modelo_rf.joblib y defaults.json deben estar en la misma carpeta.

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).parent

st.set_page_config(page_title="Riesgo de deserción", page_icon="🎓", layout="wide")


# ----------------------------------------------------------------------
# 1. DICCIONARIOS: etiqueta en español -> código numérico del dataset UCI
# ----------------------------------------------------------------------
SI_NO = {"No": 0, "Sí": 1}
GENERO = {"Mujer": 0, "Hombre": 1}
TURNO = {"Nocturno": 0, "Diurno": 1}

ESTADO_CIVIL = {
    "Soltero/a": 1,
    "Casado/a": 2,
    "Viudo/a": 3,
    "Divorciado/a": 4,
    "Unión de hecho": 5,
    "Separado/a legalmente": 6,
}

MODO_ADMISION = {
    "1.ª fase - contingente general": 1,
    "Ordenanza n.º 612/93": 2,
    "1.ª fase - contingente especial (Azores)": 5,
    "Titulares de otros cursos superiores": 7,
    "Ordenanza n.º 854-B/99": 10,
    "Estudiante internacional (licenciatura)": 15,
    "1.ª fase - contingente especial (Madeira)": 16,
    "2.ª fase - contingente general": 17,
    "3.ª fase - contingente general": 18,
    "Ordenanza n.º 533-A/99 b2) (plan diferente)": 26,
    "Ordenanza n.º 533-A/99 b3) (otra institución)": 27,
    "Mayores de 23 años": 39,
    "Transferencia": 42,
    "Cambio de curso": 43,
    "Titulares de diploma de especialización tecnológica": 44,
    "Cambio de institución/curso": 51,
    "Titulares de diploma de ciclo corto": 53,
    "Cambio de institución/curso (internacional)": 57,
}

CARRERA = {
    "Tecnologías de Producción de Biocombustibles": 33,
    "Diseño de Animación y Multimedia": 171,
    "Servicio Social (nocturno)": 8014,
    "Agronomía": 9003,
    "Diseño de Comunicación": 9070,
    "Enfermería Veterinaria": 9085,
    "Ingeniería Informática": 9119,
    "Equinocultura": 9130,
    "Gestión": 9147,
    "Servicio Social": 9238,
    "Turismo": 9254,
    "Enfermería": 9500,
    "Higiene Oral": 9556,
    "Gestión de Publicidad y Marketing": 9670,
    "Periodismo y Comunicación": 9773,
    "Educación Básica": 9853,
    "Gestión (nocturno)": 9991,
}

NIVEL_ESTUDIOS = {
    "Educación secundaria": 1,
    "Educación superior - licenciatura": 2,
    "Educación superior - grado": 3,
    "Educación superior - maestría": 4,
    "Educación superior - doctorado": 5,
    "Cursando educación superior": 6,
    "12.º año incompleto": 9,
    "11.º año incompleto": 10,
    "Otro - 11.º año": 12,
    "10.º año": 14,
    "10.º año incompleto": 15,
    "Educación básica 3.er ciclo (9.º/10.º/11.º) o equivalente": 19,
    "Educación básica 2.º ciclo (6.º/7.º/8.º) o equivalente": 38,
    "Curso de especialización tecnológica": 39,
    "Educación superior - grado (1.er ciclo)": 40,
    "Curso técnico superior profesional": 42,
    "Educación superior - maestría (2.º ciclo)": 43,
}

# Para la madre y el padre se usan además estos códigos:
NIVEL_ESTUDIOS_PADRES = {
    **NIVEL_ESTUDIOS,
    "Curso de comercio general": 18,
    "Curso técnico-profesional": 22,
    "7.º año de escolaridad": 26,
    "8.º año de escolaridad": 30,
    "Desconocido": 34,
    "No sabe leer ni escribir": 35,
    "Sabe leer sin haber completado 4.º año": 36,
    "Educación básica 1.er ciclo (4.º/5.º año)": 37,
    "Educación superior - doctorado (3.er ciclo)": 44,
}

# Grupos principales de ocupación (el dataset tiene más subcódigos; aquí van los grupos)
OCUPACION = {
    "Estudiante": 0,
    "Directivos / poder legislativo y ejecutivo": 1,
    "Especialistas en actividades intelectuales y científicas": 2,
    "Técnicos de nivel intermedio": 3,
    "Personal administrativo": 4,
    "Servicios personales, seguridad y vendedores": 5,
    "Agricultores y trabajadores agropecuarios": 6,
    "Obreros calificados (industria y construcción)": 7,
    "Operadores de máquinas e instalaciones": 8,
    "Trabajadores no calificados": 9,
    "Fuerzas armadas": 10,
    "Otra situación": 90,
    "(en blanco)": 99,
}

NACIONALIDAD = {
    "Portuguesa": 1,
    "Alemana": 2,
    "Española": 6,
    "Italiana": 11,
    "Neerlandesa": 13,
    "Inglesa": 14,
    "Lituana": 17,
    "Angoleña": 21,
    "Caboverdiana": 22,
    "Guineana": 24,
    "Mozambiqueña": 25,
    "Santotomense": 26,
    "Turca": 32,
    "Brasileña": 41,
    "Rumana": 62,
    "Moldava": 100,
    "Mexicana": 101,
    "Ucraniana": 103,
    "Rusa": 105,
    "Cubana": 108,
    "Colombiana": 109,
}


# ----------------------------------------------------------------------
# 2. CARGA DE ARTEFACTOS (una sola vez gracias a cache_resource)
# ----------------------------------------------------------------------
@st.cache_resource
def cargar_artefactos():
    artefacto = joblib.load(CARPETA / "modelo_rf.joblib")
    with open(CARPETA / "defaults.json", encoding="utf-8") as f:
        defaults = json.load(f)

    modelo = artefacto["modelo"]
    columnas = list(artefacto["columnas"])
    umbral = float(artefacto["umbral"])

    # Validaciones del contrato
    if len(columnas) != 36:
        raise ValueError(f"Se esperaban 36 columnas y hay {len(columnas)}.")
    if columnas != list(modelo.feature_names_in_):
        raise ValueError("Las columnas no coinciden (en orden) con modelo.feature_names_in_.")
    if set(defaults.keys()) != set(columnas):
        raise ValueError("defaults.json no cubre exactamente las 36 columnas.")

    return modelo, columnas, umbral, defaults


try:
    modelo, columnas, umbral, defaults = cargar_artefactos()
except FileNotFoundError as e:
    st.error(f"No encontré un archivo: {e}. Deja app.py junto a modelo_rf.joblib y defaults.json.")
    st.stop()
except Exception as e:
    st.error(f"Error al cargar los artefactos: {e}")
    st.stop()


# ----------------------------------------------------------------------
# 3. FUNCIONES AUXILIARES para crear los campos del formulario
#    (todas empiezan con el valor por defecto de defaults.json)
# ----------------------------------------------------------------------
def campo_lista(etiqueta, columna, diccionario):
    """Lista desplegable: muestra texto y devuelve el código numérico."""
    codigos = list(diccionario.values())
    codigo_defecto = int(defaults[columna])
    indice = codigos.index(codigo_defecto) if codigo_defecto in codigos else 0
    texto = st.selectbox(etiqueta, list(diccionario.keys()), index=indice, key=columna)
    return diccionario[texto]


def campo_entero(etiqueta, columna, minimo, maximo):
    """Número entero con rango."""
    return st.number_input(etiqueta, min_value=int(minimo), max_value=int(maximo),
                           value=int(defaults[columna]), step=1, key=columna)


def campo_decimal(etiqueta, columna, minimo, maximo, paso=0.1):
    """Número decimal con rango."""
    return st.number_input(etiqueta, min_value=float(minimo), max_value=float(maximo),
                           value=float(defaults[columna]), step=float(paso), key=columna)


def cambio_el_valor(columna, valor):
    """True si el usuario puso algo distinto al valor por defecto."""
    return abs(float(valor) - float(defaults[columna])) > 0.01


# ----------------------------------------------------------------------
# 4. INTERFAZ
# ----------------------------------------------------------------------
st.title("Predicción de riesgo de deserción")
st.write("Captura los datos del estudiante. Lo que no captures se completa con valores por defecto.")

entrada = {}    # aquí guardamos SOLO lo capturado por el usuario
errores = []    # mensajes de validación

# ----- Rendimiento académico (campos más influyentes) -----
st.subheader("Rendimiento académico")
col_sem1, col_sem2 = st.columns(2)

for columna_ui, prefijo, titulo in [(col_sem1, "1st", "1.er semestre"),
                                    (col_sem2, "2nd", "2.º semestre")]:
    with columna_ui:
        st.markdown(f"**{titulo}**")
        c_enr = f"Curricular units {prefijo} sem (enrolled)"
        c_eva = f"Curricular units {prefijo} sem (evaluations)"
        c_apr = f"Curricular units {prefijo} sem (approved)"
        c_gra = f"Curricular units {prefijo} sem (grade)"

        inscritas = campo_entero("Unidades inscritas", c_enr, 0, 30)
        evaluadas = campo_entero("Unidades evaluadas", c_eva, 0, 45)
        aprobadas = campo_entero("Unidades aprobadas", c_apr, 0, 30)
        promedio = campo_decimal("Promedio de calificaciones (0 a 20)", c_gra, 0, 20)

        # Validación de coherencia: aprobadas <= inscritas
        if aprobadas > inscritas:
            errores.append(f"{titulo}: las unidades aprobadas ({aprobadas}) "
                           f"no pueden superar las inscritas ({inscritas}).")
            st.error("Las aprobadas no pueden superar a las inscritas.")

        entrada[c_enr] = inscritas
        entrada[c_eva] = evaluadas
        entrada[c_apr] = aprobadas
        entrada[c_gra] = promedio

# ----- Datos del estudiante -----
st.subheader("Datos del estudiante")
a, b, c = st.columns(3)
with a:
    entrada["Tuition fees up to date"] = campo_lista("Pagos al corriente", "Tuition fees up to date", SI_NO)
    entrada["Age at enrollment"] = campo_entero("Edad al inscribirse", "Age at enrollment", 16, 80)
    entrada["Admission grade"] = campo_decimal("Calificación de admisión (0 a 200)", "Admission grade", 0, 200)
with b:
    entrada["Scholarship holder"] = campo_lista("Becado", "Scholarship holder", SI_NO)
    entrada["Gender"] = campo_lista("Género", "Gender", GENERO)
    entrada["Marital status"] = campo_lista("Estado civil", "Marital status", ESTADO_CIVIL)
with c:
    entrada["Course"] = campo_lista("Carrera", "Course", CARRERA)
    entrada["Application mode"] = campo_lista("Modo de admisión", "Application mode", MODO_ADMISION)

# ----- Campos secundarios (opcionales) -----
# Solo se agregan a 'entrada' si el usuario cambió el valor por defecto.
with st.expander("Más datos (opcional)"):
    st.caption("Si no los modificas, se usan los valores por defecto.")
    opcionales = {}

    e1, e2, e3 = st.columns(3)
    with e1:
        opcionales["Application order"] = campo_entero("Orden de preferencia de la solicitud (0 a 9)", "Application order", 0, 9)
        opcionales["Daytime/evening attendance"] = campo_lista("Turno", "Daytime/evening attendance", TURNO)
        opcionales["Previous qualification"] = campo_lista("Estudios previos", "Previous qualification", NIVEL_ESTUDIOS)
        opcionales["Previous qualification (grade)"] = campo_decimal("Calificación de estudios previos (0 a 200)", "Previous qualification (grade)", 0, 200)
        opcionales["Nacionality"] = campo_lista("Nacionalidad", "Nacionality", NACIONALIDAD)
        opcionales["International"] = campo_lista("Estudiante internacional", "International", SI_NO)
    with e2:
        opcionales["Mother's qualification"] = campo_lista("Estudios de la madre", "Mother's qualification", NIVEL_ESTUDIOS_PADRES)
        opcionales["Father's qualification"] = campo_lista("Estudios del padre", "Father's qualification", NIVEL_ESTUDIOS_PADRES)
        opcionales["Mother's occupation"] = campo_lista("Ocupación de la madre", "Mother's occupation", OCUPACION)
        opcionales["Father's occupation"] = campo_lista("Ocupación del padre", "Father's occupation", OCUPACION)
        opcionales["Displaced"] = campo_lista("Desplazado de su hogar", "Displaced", SI_NO)
        opcionales["Educational special needs"] = campo_lista("Necesidades educativas especiales", "Educational special needs", SI_NO)
        opcionales["Debtor"] = campo_lista("Deudor", "Debtor", SI_NO)
    with e3:
        opcionales["Curricular units 1st sem (credited)"] = campo_entero("1.er sem: unidades convalidadas", "Curricular units 1st sem (credited)", 0, 30)
        opcionales["Curricular units 1st sem (without evaluations)"] = campo_entero("1.er sem: unidades sin evaluaciones", "Curricular units 1st sem (without evaluations)", 0, 15)
        opcionales["Curricular units 2nd sem (credited)"] = campo_entero("2.º sem: unidades convalidadas", "Curricular units 2nd sem (credited)", 0, 30)
        opcionales["Curricular units 2nd sem (without evaluations)"] = campo_entero("2.º sem: unidades sin evaluaciones", "Curricular units 2nd sem (without evaluations)", 0, 15)
        opcionales["Unemployment rate"] = campo_decimal("Tasa de desempleo (%)", "Unemployment rate", 0, 30)
        opcionales["Inflation rate"] = campo_decimal("Tasa de inflación (%)", "Inflation rate", -5, 15)
        opcionales["GDP"] = campo_decimal("PIB (variación %)", "GDP", -10, 10, 0.01)

    # Solo pasan a 'entrada' los que el usuario realmente modificó
    for columna, valor in opcionales.items():
        if cambio_el_valor(columna, valor):
            entrada[columna] = valor


# ----------------------------------------------------------------------
# 5. PREDICCIÓN
# ----------------------------------------------------------------------
st.divider()

# Validación: no deben existir claves desconocidas
desconocidas = [k for k in entrada if k not in columnas]
if desconocidas:
    errores.append(f"Claves desconocidas: {desconocidas}")

if errores:
    st.warning("Corrige los errores marcados arriba para poder predecir.")

if st.button("Predecir riesgo", type="primary", disabled=len(errores) > 0):
    # Fusionar: la entrada del usuario pisa a los valores por defecto
    registro = {**defaults, **entrada}

    # Ordenar las columnas exactamente como las espera el modelo
    X = pd.DataFrame([registro])[list(modelo.feature_names_in_)]

    probabilidad = modelo.predict_proba(X)[0, 1]   # P(Dropout)
    hay_riesgo = probabilidad >= umbral            # umbral = 0.50

    st.subheader("Resultado")
    if hay_riesgo:
        st.error("⚠️ Riesgo de Deserción")
    else:
        st.success("✅ Sin Riesgo / Permanencia")

    st.metric("Probabilidad estimada de deserción", f"{probabilidad * 100:.1f} %")
    st.progress(float(probabilidad))

    # Resumen de campos manuales vs. por defecto
    n_manual = len(entrada)
    n_defecto = len(columnas) - n_manual
    st.info(f"Campos ingresados manualmente: **{n_manual}** · "
            f"Completados con valores por defecto: **{n_defecto}** (de {len(columnas)})")

    st.caption("Resultado de un modelo estadístico con fines académicos; "
               "no sustituye la valoración de una persona.")
