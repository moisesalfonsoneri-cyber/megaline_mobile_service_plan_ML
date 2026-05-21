# Megaline Mobile Service Plan Recommendation with Machine Learning
A classification model to recommend Smart or Ultra mobile service plans based on customer behavior.
PROYECTO SPRINT 10 MEGALINE

Estructura del notebook:

1. Introducción
2. Carga y revisión de datos
3. Separación de features y target
4. División entrenamiento / validación / prueba
5. Entrenamiento de modelos
6. Comparación de resultados
7. Evaluación final con test
8. Prueba de cordura
9. Conclusión

Estructura recomendada del proyecto:

megaline_mobile_service_plan_ML/
│
├── data/
│   └── users_behavior.csv
│
├── notebooks/
│   └── EDA.ipynb
│
├── theory_200526.txt
├── requirements.txt
├── README.md
└── .gitignore

CHECK LIST o Flujo recomendado de trabajo:

Primero ejecutas el Prompt 1 en CODEX. Revisamos que el EDA quede correcto.
Después ejecutas el Prompt 2. Revisamos que la segmentación quede bien.
Luego ejecutas el Prompt 3. Ahí veremos qué modelo gana.
Finalmente ejecutas el Prompt 4. Cerramos con test, cordura y conclusiones.

GitHub: commits recomendados

Para que se vea profesional, haría commits por etapa:

1. Add initial EDA notebook structure
2. Add data split for model training
3. Add classification model comparison
4. Add final model evaluation and sanity check
Veredicto sobre requirements.txt

Tu archivo ya está bien para el proyecto. No requiere otra librería obligatoria.

1. Notebook de análisis y entrenamiento
2. Modelo aprobado RandomForestClassifier
3. Aplicación Streamlit para probar recomendaciones

## Streamlit Demo App

To run the app locally:

```bash
streamlit run app.py

El punto clave era scikit-learn, y ya está incluido.
