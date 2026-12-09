"""Prototipo para clasificar requisitos de software.

Ejecutar desde la carpeta raíz del repositorio:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Carpeta raíz del repositorio, para poder importar src/ y abrir models/
RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ))

from src.preprocesamiento import preparar  # noqa: E402

RUTA_MODELO = RAIZ / "models" / "modelo_final.joblib"

DESCRIPCIONES = {
    "Funcional": "Describe qué hace el sistema.",
    "Seguridad": "Describe cómo el sistema protege la información y controla el acceso.",
    "Rendimiento": "Describe qué tan rápido o eficiente debe ser el sistema.",
    "Usabilidad": "Describe qué tan fácil de usar debe ser el sistema.",
}

EJEMPLOS = [
    "Only authorized users shall have access to the patient records.",
    "The system shall respond to any query within 2 seconds.",
    "The interface shall be easy to learn for new users.",
    "The system shall allow the user to print a report of all orders.",
]


@st.cache_resource
def cargar_modelo():
    """Carga el modelo una sola vez (no en cada clic)."""
    return joblib.load(RUTA_MODELO)


st.set_page_config(page_title="Clasificador de requisitos", page_icon="📋")
st.title("📋 Clasificador de requisitos de software")
st.write(
    "Escribe un requisito **en inglés** y el modelo lo clasifica en una de cuatro "
    "categorías: Funcional, Seguridad, Rendimiento o Usabilidad."
)

if not RUTA_MODELO.exists():
    st.error(f"No se encontró el modelo en `{RUTA_MODELO}`. Revisa el README.")
    st.stop()

datos = cargar_modelo()
modelo = datos["modelo"]
columna = datos["columna"]

ejemplo = st.selectbox("Puedes elegir un ejemplo o escribir el tuyo:", ["(escribir el mío)"] + EJEMPLOS)
texto_inicial = "" if ejemplo == "(escribir el mío)" else ejemplo
requisito = st.text_area("Requisito", value=texto_inicial, height=100,
                         placeholder="The system shall ...")

if st.button("Clasificar", type="primary"):
    if not requisito.strip():
        st.warning("Escribe un requisito primero.")
    else:
        texto = preparar(requisito, columna)
        categoria = modelo.predict([texto])[0]
        probabilidades = pd.Series(modelo.predict_proba([texto])[0], index=modelo.classes_)
        probabilidades = probabilidades.sort_values(ascending=False)

        st.success(f"**Categoría predicha: {categoria}** ({probabilidades[categoria]:.1%} de probabilidad)")
        st.caption(DESCRIPCIONES.get(categoria, ""))

        st.subheader("Probabilidad por categoría")
        st.bar_chart(probabilidades.rename("Probabilidad"), horizontal=True)
        st.dataframe(probabilidades.map("{:.1%}".format).rename("Probabilidad"))

        if probabilidades.iloc[0] < 0.7:
            st.info("El modelo no está muy seguro: la probabilidad más alta es menor a 70 %. "
                    "Puede que el requisito use palabras poco comunes en los datos de entrenamiento.")

with st.expander("Acerca del modelo"):
    st.write(
        f"Modelo: **{type(modelo.named_steps['clf']).__name__}** con representación "
        f"Bag of Words, entrenado con el Software Requirements Dataset (Kaggle). "
        f"Preprocesamiento usado: `{columna}`. "
        "Los detalles de los experimentos están en `notebooks/modelos.ipynb`."
    )
