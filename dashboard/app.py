from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PERCORSI DEL PROGETTO
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SRC_DIR = BASE_DIR / "src"
MODELS_DIR = BASE_DIR / "models"

CATEGORY_MODEL_FILE = MODELS_DIR / "modello_categoria.pkl"
PRIORITY_MODEL_FILE = MODELS_DIR / "modello_priorita.pkl"

# Permette alla dashboard di importare la funzione clean_text
# dal file src/utils.py.
sys.path.append(str(SRC_DIR))

from utils import clean_text


# ============================================================
# CONFIGURAZIONE PAGINA
# ============================================================

st.set_page_config(
    page_title="Triage Ticket ML",
    page_icon="🎫",
    layout="wide",
)


# ============================================================
# FUNZIONI DI SUPPORTO
# ============================================================

@st.cache_resource
def load_models():
    """
    Carica i modelli addestrati.

    La funzione usa la cache di Streamlit per evitare di ricaricare i modelli
    a ogni interazione dell'utente.
    """
    if not CATEGORY_MODEL_FILE.exists():
        st.error(
            "Modello categoria non trovato. "
            "Esegui prima: python src\\02_train_models.py"
        )
        st.stop()

    if not PRIORITY_MODEL_FILE.exists():
        st.error(
            "Modello priorità non trovato. "
            "Esegui prima: python src\\02_train_models.py"
        )
        st.stop()

    category_model = joblib.load(CATEGORY_MODEL_FILE)
    priority_model = joblib.load(PRIORITY_MODEL_FILE)

    return category_model, priority_model


def prepare_single_text(title: str, body: str) -> str:
    """
    Prepara un singolo ticket per la predizione.

    Il modello è stato addestrato unendo title e body.
    Per coerenza, anche nella dashboard usiamo la stessa logica.
    """
    full_text = f"{title} {body}"
    return clean_text(full_text)


def predict_label_and_confidence(model, text: str):
    """
    Restituisce:
    - etichetta prevista;
    - confidenza della previsione;
    - tabella con le probabilità per ogni classe.

    La confidenza è la probabilità più alta assegnata dal modello.
    """
    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_

    proba_df = pd.DataFrame(
        {
            "classe": classes,
            "probabilità": probabilities,
        }
    ).sort_values(
        by="probabilità",
        ascending=False,
    )

    predicted_index = list(classes).index(prediction)
    confidence = probabilities[predicted_index]

    return prediction, confidence, proba_df


def get_top_influential_words(
    model,
    text: str,
    predicted_label: str,
    top_n: int = 5,
):
    """
    Estrae le parole più influenti per la previsione.

    Il modello è una pipeline composta da:
    - TfidfVectorizer;
    - LogisticRegression.

    La funzione calcola il contributo di ogni parola moltiplicando:
    - il valore TF-IDF della parola nel ticket;
    - il peso assegnato dal classificatore alla classe prevista.

    Restituisce le prime top_n parole o coppie di parole con contributo positivo.
    """
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    x_vector = vectorizer.transform([text])
    feature_names = np.array(vectorizer.get_feature_names_out())

    classes = list(classifier.classes_)
    class_index = classes.index(predicted_label)

    coefficients = classifier.coef_

    if coefficients.shape[0] == 1:
        class_coefficients = coefficients[0]
        if class_index == 0:
            class_coefficients = -class_coefficients
    else:
        class_coefficients = coefficients[class_index]

    text_values = x_vector.toarray()[0]
    contribution_scores = text_values * class_coefficients

    non_zero_indexes = np.where(text_values > 0)[0]

    if len(non_zero_indexes) == 0:
        return []

    sorted_indexes = non_zero_indexes[
        np.argsort(contribution_scores[non_zero_indexes])[::-1]
    ]

    top_words = []

    for index in sorted_indexes:
        word = feature_names[index]
        score = contribution_scores[index]

        if score > 0 and word not in top_words:
            top_words.append(word)

        if len(top_words) == top_n:
            break

    # Se non ci sono abbastanza contributi positivi, usa come riserva
    # le parole con valore TF-IDF più alto nel testo.
    if len(top_words) < top_n:
        fallback_indexes = non_zero_indexes[
            np.argsort(text_values[non_zero_indexes])[::-1]
        ]

        for index in fallback_indexes:
            word = feature_names[index]

            if word not in top_words:
                top_words.append(word)

            if len(top_words) == top_n:
                break

    return top_words


def prepare_batch_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepara un file batch caricato dall'utente.

    Il file deve contenere almeno:
    - title;
    - body.

    Se manca la colonna id, viene creata automaticamente.
    """
    required_columns = {"title", "body"}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Colonne mancanti nel file CSV: {missing_columns}. "
            "Il file deve contenere almeno title e body."
        )

    df = df.copy()

    if "id" not in df.columns:
        df.insert(0, "id", range(1, len(df) + 1))

    df["title"] = df["title"].fillna("")
    df["body"] = df["body"].fillna("")
    df["text"] = (df["title"] + " " + df["body"]).apply(clean_text)

    return df


def predict_batch(df: pd.DataFrame, category_model, priority_model) -> pd.DataFrame:
    """
    Esegue la predizione su un batch di ticket.
    """
    df = prepare_batch_dataframe(df)

    category_predictions = category_model.predict(df["text"])
    priority_predictions = priority_model.predict(df["text"])

    category_probabilities = category_model.predict_proba(df["text"])
    priority_probabilities = priority_model.predict_proba(df["text"])

    category_confidence = category_probabilities.max(axis=1)
    priority_confidence = priority_probabilities.max(axis=1)

    output_df = df[["id", "title", "body"]].copy()

    output_df["category_predicted"] = category_predictions
    output_df["category_confidence"] = category_confidence

    output_df["priority_predicted"] = priority_predictions
    output_df["priority_confidence"] = priority_confidence

    return output_df


# ============================================================
# CARICAMENTO MODELLI
# ============================================================

category_model, priority_model = load_models()


# ============================================================
# INTERFACCIA DASHBOARD
# ============================================================

st.title("Triage automatico dei ticket aziendali")
st.write(
    "Dashboard dimostrativa per classificare ticket aziendali in base "
    "alla categoria di competenza e alla priorità operativa."
)

st.divider()


# ============================================================
# SEZIONE 1 - PREDIZIONE SINGOLO TICKET
# ============================================================

st.header("1. Classificazione di un singolo ticket")

col_left, col_right = st.columns(2)

with col_left:
    title_input = st.text_input(
        "Titolo del ticket",
        value="Errore durante il login",
    )

with col_right:
    st.write("")
    st.write(
        "Categorie previste: Amministrazione, Commerciale, Tecnico"
    )
    st.write(
        "Priorità previste: bassa, media, alta"
    )

body_input = st.text_area(
    "Descrizione del ticket",
    value="Non riesco ad accedere al portale clienti e la procedura è bloccata.",
    height=120,
)

if st.button("Classifica ticket"):
    cleaned_text = prepare_single_text(title_input, body_input)

    category_prediction, category_confidence, category_proba_df = (
        predict_label_and_confidence(
            category_model,
            cleaned_text,
        )
    )

    priority_prediction, priority_confidence, priority_proba_df = (
        predict_label_and_confidence(
            priority_model,
            cleaned_text,
        )
    )

    category_words = get_top_influential_words(
        category_model,
        cleaned_text,
        category_prediction,
        top_n=5,
    )

    priority_words = get_top_influential_words(
        priority_model,
        cleaned_text,
        priority_prediction,
        top_n=5,
    )

    result_col_1, result_col_2 = st.columns(2)

    with result_col_1:
        st.subheader("Categoria prevista")
        st.metric(
            label="Categoria",
            value=category_prediction,
        )
        st.write(
            f"Confidenza: {category_confidence:.2%}"
        )

    with result_col_2:
        st.subheader("Priorità suggerita")
        st.metric(
            label="Priorità",
            value=priority_prediction,
        )
        st.write(
            f"Confidenza: {priority_confidence:.2%}"
        )

    st.subheader("Parole più influenti")

    word_col_1, word_col_2 = st.columns(2)

    with word_col_1:
        st.write("Per la categoria:")
        if category_words:
            st.write(", ".join(category_words))
        else:
            st.write("Nessuna parola significativa individuata.")

    with word_col_2:
        st.write("Per la priorità:")
        if priority_words:
            st.write(", ".join(priority_words))
        else:
            st.write("Nessuna parola significativa individuata.")

    with st.expander("Dettaglio probabilità categoria"):
        st.dataframe(
            category_proba_df,
            use_container_width=True,
        )

    with st.expander("Dettaglio probabilità priorità"):
        st.dataframe(
            priority_proba_df,
            use_container_width=True,
        )


st.divider()


# ============================================================
# SEZIONE 2 - PREDIZIONE BATCH
# ============================================================

st.header("2. Classificazione batch da file CSV")

st.write(
    "Carica un file CSV contenente almeno le colonne `title` e `body`. "
    "La colonna `id` è facoltativa: se manca, viene creata automaticamente."
)

uploaded_file = st.file_uploader(
    "Carica file CSV",
    type=["csv"],
)

if uploaded_file is not None:
    try:
        batch_df = pd.read_csv(uploaded_file)

        st.subheader("Anteprima file caricato")
        st.dataframe(
            batch_df.head(),
            use_container_width=True,
        )

        if st.button("Classifica batch"):
            predictions_df = predict_batch(
                batch_df,
                category_model,
                priority_model,
            )

            st.subheader("Predizioni generate")
            st.dataframe(
                predictions_df,
                use_container_width=True,
            )

            st.subheader("Distribuzione categorie previste")
            st.dataframe(
                predictions_df["category_predicted"]
                .value_counts()
                .rename_axis("categoria")
                .reset_index(name="conteggio"),
                use_container_width=True,
            )

            st.subheader("Distribuzione priorità previste")
            st.dataframe(
                predictions_df["priority_predicted"]
                .value_counts()
                .rename_axis("priorità")
                .reset_index(name="conteggio"),
                use_container_width=True,
            )

            csv_data = predictions_df.to_csv(
                index=False,
                encoding="utf-8-sig",
            ).encode("utf-8-sig")

            st.download_button(
                label="Scarica CSV con predizioni",
                data=csv_data,
                file_name="predizioni_dashboard.csv",
                mime="text/csv",
            )

    except Exception as error:
        st.error(f"Errore durante l'elaborazione del file: {error}")


st.divider()

st.caption(
    "Project Work - Triage automatico dei ticket aziendali con tecniche di Machine Learning"
)