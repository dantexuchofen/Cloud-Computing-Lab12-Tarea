import streamlit as st
from supabase import create_client
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from datetime import datetime, timezone
from dotenv import load_dotenv
import pandas as pd
import os

# ==================================================
# CONFIGURACIÓN
# ==================================================

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET")

if not SUPABASE_URL or not SUPABASE_KEY:
    st.error(
        "Define SUPABASE_URL y SUPABASE_KEY en tu archivo .env"
    )
    st.stop()

supabase = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)

# ==================================================
# STREAMLIT
# ==================================================

st.set_page_config(
    page_title="Análisis de Sentimientos",
    layout="wide"
)

# ==================================================
# MODELO
# ==================================================

@st.cache_resource
def train_model():

    texts = [

        "me encantó el producto",
        "excelente servicio",
        "muy buena experiencia",
        "funciona perfectamente",
        "gran calidad",
        "muy recomendable",
        "estoy satisfecho",
        "fue una excelente compra",

        "muy mala experiencia",
        "producto defectuoso",
        "pésimo servicio",
        "no lo recomiendo",
        "muy decepcionado",
        "mala calidad",
        "fue una mala compra",
        "horrible atención"
    ]

    labels = [

        "Positivo",
        "Positivo",
        "Positivo",
        "Positivo",
        "Positivo",
        "Positivo",
        "Positivo",
        "Positivo",

        "Negativo",
        "Negativo",
        "Negativo",
        "Negativo",
        "Negativo",
        "Negativo",
        "Negativo",
        "Negativo"
    ]

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression())
    ])

    model.fit(texts, labels)

    return model


model = train_model()

# ==================================================
# CARGA DE DATOS
# ==================================================

@st.cache_data(ttl=60)
def load_reviews():

    try:

        response = (
            supabase
            .table("reviews")
            .select("*")
            .execute()
        )

        return response.data

    except Exception:

        return []


# ==================================================
# TÍTULO
# ==================================================

st.title(
    "Opiniones y Análisis de Sentimiento"
)

menu = st.sidebar.selectbox(
    "Menú",
    [
        "Entrar / Registrar",
        "App",
        "Análisis"
    ]
)

# ==================================================
# LOGIN / REGISTRO
# ==================================================

if menu == "Entrar / Registrar":

    st.header("Autenticación")

    action = st.radio(
        "Acción",
        [
            "Entrar",
            "Registrar"
        ]
    )

    email = st.text_input(
        "Email"
    )

    password = st.text_input(
        "Contraseña",
        type="password"
    )

    if action == "Registrar":

        if st.button("Crear cuenta"):

            try:

                supabase.auth.sign_up({
                    "email": email,
                    "password": password
                })

                st.success(
                    "Cuenta creada correctamente"
                )

            except Exception as e:

                st.error(str(e))

    else:

        if st.button("Entrar"):

            try:

                supabase.auth.sign_in_with_password({
                    "email": email,
                    "password": password
                })

                st.session_state["user"] = {
                    "email": email
                }

                st.success(
                    "Sesión iniciada"
                )

            except Exception as e:

                st.error(str(e))

    if st.button("Cerrar sesión"):

        try:
            supabase.auth.sign_out()
        except:
            pass

        st.session_state.pop(
            "user",
            None
        )

        st.success(
            "Sesión cerrada"
        )

# ==================================================
# APP
# ==================================================

elif menu == "App":

    user = st.session_state.get(
        "user"
    )

    if not user:

        st.warning(
            "Primero inicia sesión."
        )

    else:

        st.write(
            f"Usuario: {user['email']}"
        )

        with st.form(
            "review_form"
        ):

            st.subheader(
                "Registro de opinión"
            )

            name = st.text_input(
                "Nombre"
            )

            age = st.number_input(
                "Edad",
                min_value=1,
                max_value=120,
                value=18
            )

            city = st.text_input(
                "Ciudad"
            )

            rating = st.slider(
                "Calificación",
                1,
                5,
                3
            )

            uploaded = st.file_uploader(
                "Opinión (TXT)",
                type=["txt"]
            )

            submitted = st.form_submit_button(
                "Analizar y guardar"
            )

        if submitted:

            if uploaded is None:

                st.warning(
                    "Sube un archivo TXT."
                )

            else:

                try:

                    text = uploaded.read().decode(
                        "utf-8"
                    )

                    st.subheader(
                        "Contenido"
                    )

                    st.text_area(
                        "",
                        text,
                        height=200
                    )

                    prediction = model.predict(
                        [text]
                    )[0]

                    st.success(
                        f"Sentimiento: {prediction}"
                    )

                    user_email = user["email"]

                    timestamp = datetime.now(
                        timezone.utc
                    ).strftime(
                        "%Y%m%dT%H%M%S"
                    )

                    filename = (
                        f"{user_email.replace('@','_at_')}_{timestamp}.txt"
                    )

                    public_url = None

                    try:

                        supabase.storage.from_(
                            SUPABASE_BUCKET
                        ).upload(
                            filename,
                            text.encode("utf-8"),
                            {
                                "content-type":
                                "text/plain"
                            }
                        )

                        public_url = (
                            supabase.storage
                            .from_(SUPABASE_BUCKET)
                            .get_public_url(
                                filename
                            )
                        )

                    except Exception as e:

                        st.error(
                            f"Storage: {e}"
                        )

                    record = {

                        "user_id":
                        user_email,

                        "email":
                        user_email,

                        "name":
                        name,

                        "age":
                        int(age),

                        "city":
                        city,

                        "rating":
                        int(rating),

                        "sentiment":
                        prediction,

                        "comment_url":
                        public_url
                    }

                    try:

                        supabase.table(
                            "reviews"
                        ).insert(
                            record
                        ).execute()

                        st.success(
                            "Registro guardado."
                        )

                    except Exception as e:

                        st.error(
                            f"Base de datos: {e}"
                        )

                except Exception as e:

                    st.error(str(e))

# ==================================================
# ANÁLISIS
# ==================================================

elif menu == "Análisis":

    st.header(
        "Área de análisis"
    )

    if "last_refresh" not in st.session_state:

        st.session_state[
            "last_refresh"
        ] = None

    col1, col2 = st.columns(
        [1, 3]
    )

    with col1:

        if st.button(
            "Actualizar datos"
        ):

            st.cache_data.clear()

            st.session_state[
                "last_refresh"
            ] = datetime.now()

            st.rerun()

    with col2:

        if st.session_state[
            "last_refresh"
        ]:

            st.info(
                f"Última actualización: "
                f"{st.session_state['last_refresh']}"
            )

    rows = load_reviews()

    if not rows:

        st.warning(
            "No existen registros."
        )

        st.stop()

    df = pd.DataFrame(
        rows
    )

    # ======================================
    # MÉTRICAS
    # ======================================

    total_reviews = len(df)

    avg_rating = round(
        df["rating"].mean(),
        2
    )

    positive_pct = round(
        (
            (
                df["sentiment"]
                == "Positivo"
            ).sum()
            /
            total_reviews
        ) * 100,
        1
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Opiniones",
        total_reviews
    )

    m2.metric(
        "Rating Promedio",
        avg_rating
    )

    m3.metric(
        "% Positivas",
        positive_pct
    )

    st.divider()

    # ======================================
    # GRÁFICO 1
    # ======================================

    st.subheader(
        "Distribución de sentimientos"
    )

    sentiment_counts = (
        df["sentiment"]
        .value_counts()
    )

    st.bar_chart(
        sentiment_counts
    )

    # ======================================
    # GRÁFICO 2
    # ======================================

    st.subheader(
        "Opiniones por ciudad"
    )

    city_counts = (
        df["city"]
        .value_counts()
    )

    st.bar_chart(
        city_counts
    )

    # ======================================
    # GRÁFICO 3
    # ======================================

    st.subheader(
        "Rating promedio por ciudad"
    )

    rating_city = (
        df.groupby("city")["rating"]
        .mean()
        .sort_values(
            ascending=False
        )
    )

    st.bar_chart(
        rating_city
    )

    # ======================================
    # TABLA
    # ======================================

    st.subheader(
        "Datos registrados"
    )

    st.dataframe(
        df,
        use_container_width=True
    )