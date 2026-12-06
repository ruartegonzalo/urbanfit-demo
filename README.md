# UrbanFit · Predicción de abandono de socios

Trabajo práctico integrador de **Implementación de modelos de aprendizaje automático**.

UrbanFit es una cadena ficticia de gimnasios. El modelo predice si un socio
podría abandonar el gimnasio para ayudar al equipo de Retención a priorizar
sus contactos.

## Aplicación Streamlit

La app carga desde `model/` el pipeline completo de preparación de datos
y clasificación con **XGBoost**, empaquetado con MLflow.

- **Un caso:** completá el formulario y presioná **Predecir** para obtener
  la clase predicha.
- **Lote (CSV):** cargá un archivo con los predictores en el formato de la
  plantilla de la app para generar y descargar las predicciones del lote.

## Ficha del modelo de la app

| Campo | Valor |
|---|---|
| Algoritmo | XGBoost |
| Versión del paquete de la app | 1.0.0 |
| Exactitud en evaluación offline | 0.702 |
| F1 macro en evaluación offline | 0.696 |
| Python | 3.12.13 |

La ficha muestra el F1 macro. Para la selección del modelo y el monitoreo
del trabajo se usó el F1 de la clase abandono.

## Ejecutar la app en una computadora

Con Python 3.12, desde la carpeta que contiene `app.py`:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Aplicación publicada

La aplicación del grupo está disponible en
[UrbanFit en Streamlit](https://urbanfit.streamlit.app/).

Para actualizarla, se incorporan los cambios al repositorio y la rama
configurados en Streamlit Cloud. El archivo principal es `app.py` y el
entorno utiliza Python 3.12.

## Despliegue por lotes y monitoreo

El notebook del trabajo incluye un despliegue independiente mediante
`predecir_lote.py` y el pipeline `urbanfit_pipeline_v1.pkl`. El script recibe
un CSV de casos nuevos, genera las predicciones y registra una bitácora
por caso. El monitoreo de los 2.000 casos de producción simulada se realizó
con ese script.

### Cómo ejecutar el script

El notebook [UrbanFit](pipeline/UrbanFit_Prediccion_de_abandono.ipynb)
descarga los datos desde Kaggle. Por su tamaño, GitHub no muestra la vista previa del notebook. Descargá el archivo .ipynb y abrilo en Google Colab. En el punto 5.1 genera
`entrada_produccion.csv` con el lote reservado para producción simulada.
Para reproducir el ejemplo fuera de Colab, descargá ese CSV y guardalo
dentro de `pipeline/`.


Con Python 3.12, desde la raíz del repositorio, ejecutá estos comandos:

```bash
cd pipeline
python -m pip install -r requirements-notebook.txt
python predecir_lote.py --modelo urbanfit_pipeline_v1.pkl --entrada entrada_produccion.csv --salida predicciones_produccion.csv --bitacora bitacora_nueva.jsonl
```

La bitácora incluida en el repositorio, `bitacora_produccion.jsonl`,
corresponde a la corrida evaluada en el informe. El comando de ejemplo
escribe en `bitacora_nueva.jsonl` para conservar esa evidencia.
