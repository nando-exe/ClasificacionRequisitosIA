"""Funciones de preprocesamiento de texto.

Son las mismas que se usan en notebooks/modelos.ipynb, para que la interfaz
prepare los requisitos nuevos exactamente igual que los datos de entrenamiento.
"""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_lematizador = None


def _obtener_lematizador():
    """Carga el lematizador de NLTK solo cuando se necesita."""
    global _lematizador
    if _lematizador is None:
        import nltk
        from nltk.stem import WordNetLemmatizer

        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        _lematizador = WordNetLemmatizer()
    return _lematizador


def limpiar(texto, quitar_stopwords=True, lematizar=True):
    """Minúsculas, sin signos ni números, sin stop words y lematizado (opcional)."""
    texto = texto.lower()
    texto = re.sub(r"[^a-z\s]", " ", texto)
    tokens = texto.split()
    if quitar_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    if lematizar:
        lematizador = _obtener_lematizador()
        tokens = [lematizador.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def preparar(texto, columna):
    """Prepara un texto según la versión con la que se entrenó el modelo.

    columna puede ser:
      - "texto":          texto original, sin limpieza
      - "texto_sin_stop": sin stop words
      - "texto_limpio":   sin stop words y lematizado
    """
    if columna == "texto":
        return texto
    return limpiar(texto, quitar_stopwords=True, lematizar=(columna == "texto_limpio"))
