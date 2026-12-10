# Clasificación automática de requisitos de software

Proyecto final de la experiencia educativa de Inteligencia Artificial.

Se clasifican requisitos de software escritos en inglés en cuatro categorías
(**Funcional, Seguridad, Rendimiento y Usabilidad**) con representación Bag of Words,
y se comparan dos clasificadores supervisados: **Naive Bayes** y **Random Forest**.

## Integrantes

- Benitez Aguilar Andre Fernando — nando-exe
- Torres Hernández Rodrigo — 404RoiNotFound

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| `data/raw/` | Archivos originales del dataset (no se incluyen, ver abajo) |
| `notebooks/` | Notebooks de Google Colab: análisis de datos y experimentos |
| `src/` | Funciones de preprocesamiento de texto |
| `app/` | Prototipo de clasificación con Streamlit |
| `models/` | Modelo final entrenado |
| `results/` | Tabla de experimentos (`experimentos.csv`) y gráficas (`figures/`) |
| `docs/` | Artículo académico y presentación |

## Conjunto de datos

Se usa el [Software Requirements Dataset](https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset) de Kaggle.
Su licencia aparece como desconocida, por eso **no se incluye en el repositorio**.

Para obtenerlo:

1. Descargar el dataset desde Kaggle (requiere iniciar sesión).
2. Descomprimir `archive.zip`.
3. Copiar `nfr.txt` y `test.txt` a la carpeta `data/raw/`.

Cada línea tiene el formato `CATEGORIA:texto del requisito`. En este proyecto se usan
las categorías `F` (Funcional), `SE` (Seguridad), `PE` (Rendimiento) y `US` (Usabilidad).

Después de juntar ambos archivos, conservar las 4 categorías y eliminar un duplicado y un
requisito con etiquetas contradictorias, quedan **439 requisitos**:

| Categoría | Requisitos | % |
|---|---|---|
| Funcional | 253 | 57.6 |
| Usabilidad | 67 | 15.3 |
| Seguridad | 65 | 14.8 |
| Rendimiento | 54 | 12.3 |

## Instalación

Requiere Python 3.11 o superior.

```
git clone https://github.com/nando-exe/ClasificacionRequisitosIA.git
cd ClasificacionRequisitosIA
pip install -r requirements.txt
```

`scikit-learn` está fijado en la versión 1.6.1 porque es la versión con la que se entrenó
el modelo guardado en `models/`. Con otra versión el modelo puede no cargar.

## Ejecución

### Notebooks

Abrir en Google Colab (cada notebook tiene un botón "Open in Colab"), subir `nfr.txt` y
`test.txt` al panel de archivos y ejecutar todas las celdas en orden:

1. `notebooks/analisisDatos.ipynb`: carga, limpieza y análisis exploratorio.
2. `notebooks/modelos.ipynb`: preprocesamiento, experimentos, evaluación final y
   generación de `modelo_final.joblib`.

### Prototipo

Desde la carpeta raíz del repositorio:

```
streamlit run app/app.py
```

Se abre en el navegador. Escribir un requisito en inglés (o elegir un ejemplo) y presionar
**Clasificar**. Se muestra la categoría predicha y la probabilidad de cada categoría.

## Metodología

- **Preprocesamiento:** minúsculas, eliminación de signos y números, stop words y
  lematización. Se compararon tres versiones: texto original, sin stop words, y sin stop
  words con lematización.
- **Representación:** Bag of Words (`CountVectorizer`).
- **Partición:** 80 % entrenamiento (351) y 20 % prueba (88), estratificada.
- **Selección de configuración:** validación cruzada estratificada de 5 particiones sobre
  el conjunto de entrenamiento, con las mismas particiones para todos los experimentos.
  Bag of Words y el clasificador van en un `Pipeline` para evitar fuga de información.
- **Métrica principal:** F1 macro, por el desbalance de clases.
- **Semilla aleatoria:** 42 en todos los pasos.

## Resultados

### Experimentos (validación cruzada, F1 macro)

| Exp. | Modelo | Configuración | F1 macro |
|---|---|---|---|
| E1–E4 | Naive Bayes | alpha = 0.1 / 0.5 / 1.0 / 2.0 | 0.768 / **0.770** / 0.754 / 0.720 |
| E5–E7 | Random Forest | 50 / 100 / 200 árboles, sin límite de profundidad | 0.723 / 0.726 / **0.737** |
| E8 | Random Forest | 200 árboles, profundidad 10 | 0.496 |
| E9–E14 | Ambos | Comparación de las tres versiones del preprocesamiento | 0.730 – 0.772 |

La tabla completa está en `results/experimentos.csv`.

### Evaluación final (conjunto de prueba)

| Modelo | Accuracy | F1 macro |
|---|---|---|
| **Naive Bayes** (alpha = 0.5, texto original) | **0.830** | **0.782** |
| Random Forest (200 árboles, sin stop words) | 0.761 | 0.631 |

El modelo final es Naive Bayes. La categoría más difícil para ambos modelos fue Usabilidad.
Las matrices de confusión están en `results/figures/`.
