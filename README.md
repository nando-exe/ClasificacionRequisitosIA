# ClasificacionRequisitosIA
Proyecto de la materia de Inteligencia Artifical

## Conjunto de datos

Se usa el [Software Requirements Dataset](https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset) de Kaggle.
Su licencia aparece como desconocida, por eso **no se incluye en el repositorio**.

Para obtenerlo:

1. Descargar el dataset desde Kaggle (requiere iniciar sesión).
2. Descomprimir `archive.zip`.
3. Copiar `nfr.txt` y `test.txt` a la carpeta `data/raw/`.

Cada línea tiene el formato `CATEGORIA:texto del requisito`. En este proyecto se usan
las categorías `F` (Funcional), `SE` (Seguridad), `PE` (Rendimiento) y `US` (Usabilidad).
