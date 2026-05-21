from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "megaline_plan_model.joblib"
LOGO_PATH = BASE_DIR / "assets" / "grabapro_logo.png"
FEATURE_COLUMNS = ["calls", "minutes", "messages", "mb_used"]
PLAN_LABELS = {0: "Smart", 1: "Ultra"}


@st.cache_resource
def load_model():
    """Carga el modelo entrenado desde disco."""
    return joblib.load(MODEL_PATH)


def build_input_dataframe(
    calls: int,
    minutes: float,
    messages: int,
    mb_used: float,
) -> pd.DataFrame:
    """Convierte las entradas del formulario en un DataFrame."""
    return pd.DataFrame(
        [
            {
                "calls": calls,
                "minutes": minutes,
                "messages": messages,
                "mb_used": mb_used,
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def inject_styles() -> None:
    """Aplica estilos simples para una vista más limpia."""
    st.markdown(
        """
        <style>
        .main {
            background-color: #f7f9fc;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1100px;
        }
        .hero-box {
            background: linear-gradient(135deg, #ffffff 0%, #eef4ff 100%);
            border: 1px solid #dbe4f0;
            border-radius: 18px;
            padding: 1.5rem 1.5rem 1.2rem 1.5rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
        }
        .hero-title {
            color: #0f172a;
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .hero-subtitle {
            color: #1d4ed8;
            font-size: 1rem;
            font-weight: 600;
            margin-bottom: 0.85rem;
        }
        .hero-text {
            color: #334155;
            font-size: 1rem;
            line-height: 1.6;
        }
        .result-card {
            background: #ffffff;
            border: 1px solid #dbe4f0;
            border-left: 8px solid #1d4ed8;
            border-radius: 18px;
            padding: 1.25rem 1.5rem;
            margin-top: 1rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
        }
        .result-label {
            color: #475569;
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.35rem;
        }
        .result-plan-smart {
            color: #0f766e;
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 0.4rem;
        }
        .result-plan-ultra {
            color: #7c2d12;
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 0.4rem;
        }
        .result-text {
            color: #334155;
            font-size: 1rem;
        }
        .footer-note {
            color: #64748b;
            text-align: center;
            font-size: 0.9rem;
            margin-top: 2rem;
            padding-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Muestra información del proyecto en la barra lateral."""
    st.sidebar.header("Project Overview")
    st.sidebar.markdown("**Proyecto:** Megaline Mobile Service Plan ML")
    st.sidebar.markdown(
        "**Descripción:** Demo para recomendar el plan móvil más adecuado "
        "según el comportamiento mensual del usuario."
    )
    st.sidebar.markdown("**Modelo usado:** RandomForestClassifier")
    st.sidebar.markdown("**Objetivo:** Recomendar Smart o Ultra")
    st.sidebar.markdown("**Accuracy de prueba:** 0.8009")
    st.sidebar.success(
        "El modelo supera el umbral mínimo solicitado de 0.75."
    )


def render_header() -> None:
    """Muestra el encabezado principal de la aplicación."""
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=170)

    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">Megaline Mobile Service Plan Recommendation</div>
            <div class="hero-subtitle">Powered by GrabaPro | Machine Learning Demo</div>
            <div class="hero-text">
                Esta aplicación estima si un usuario debe permanecer en el plan Smart
                o cambiar al plan Ultra, usando un modelo de clasificación entrenado
                con variables de uso mensual de llamadas, mensajes e internet.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_card(
    recommended_plan: str,
    smart_probability: float,
    ultra_probability: float,
) -> None:
    """Muestra el resultado dentro de un bloque visual."""
    plan_class = "result-plan-ultra" if recommended_plan == "Ultra" else "result-plan-smart"
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Plan recomendado</div>
            <div class="{plan_class}">{recommended_plan}</div>
            <div class="result-text">
                Probabilidad de Smart: <strong>{smart_probability:.2%}</strong><br>
                Probabilidad de Ultra: <strong>{ultra_probability:.2%}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Megaline Mobile Service Plan Recommendation",
        layout="wide",
    )
    inject_styles()
    render_sidebar()
    render_header()

    if not MODEL_PATH.exists():
        st.error(
            "No se encontró el modelo entrenado. Ejecuta primero "
            "`python train_model.py`."
        )
        st.stop()

    model = load_model()

    st.subheader("Datos del usuario")

    # Los campos se organizan en dos columnas para una vista más limpia.
    col_left, col_right = st.columns(2)

    with col_left:
        calls = st.number_input("Calls", min_value=0, value=50, step=1)
        minutes = st.number_input(
            "Minutes", min_value=0.0, value=400.0, step=1.0
        )

    with col_right:
        messages = st.number_input("Messages", min_value=0, value=30, step=1)
        mb_used = st.number_input(
            "MB Used", min_value=0.0, value=15000.0, step=100.0
        )

    if st.button("Recommend Plan", use_container_width=True):
        user_data = build_input_dataframe(
            calls=int(calls),
            minutes=float(minutes),
            messages=int(messages),
            mb_used=float(mb_used),
        )

        prediction = model.predict(user_data)[0]
        probabilities = model.predict_proba(user_data)[0]
        probability_map = dict(zip(model.classes_, probabilities))

        smart_probability = probability_map.get(0, 0.0)
        ultra_probability = probability_map.get(1, 0.0)
        recommended_plan = PLAN_LABELS.get(prediction, "Desconocido")

        render_result_card(
            recommended_plan=recommended_plan,
            smart_probability=smart_probability,
            ultra_probability=ultra_probability,
        )

        metric_col_1, metric_col_2 = st.columns(2)
        with metric_col_1:
            st.metric("Probabilidad de Smart", f"{smart_probability:.2%}")
        with metric_col_2:
            st.metric("Probabilidad de Ultra", f"{ultra_probability:.2%}")

        st.subheader("Datos ingresados")
        st.dataframe(user_data, use_container_width=True)

    st.markdown(
        '<div class="footer-note">Developed by GrabaPro</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
