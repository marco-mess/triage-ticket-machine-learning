from pathlib import Path

import joblib
import pandas as pd

from utils import clean_text


# ============================================================
# PERCORSI DEL PROGETTO
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

INPUT_FILE = DATA_DIR / "batch_ticket_da_predire.csv"
OUTPUT_FILE = OUTPUTS_DIR / "predizioni_batch.csv"

CATEGORY_MODEL_FILE = MODELS_DIR / "modello_categoria.pkl"
PRIORITY_MODEL_FILE = MODELS_DIR / "modello_priorita.pkl"

OUTPUTS_DIR.mkdir(exist_ok=True)


# ============================================================
# FUNZIONI DI CARICAMENTO
# ============================================================

def load_models():
    """
    Carica i modelli addestrati nella fase precedente.

    I file .pkl contengono l'intera pipeline:
    - TF-IDF;
    - classificatore Logistic Regression.
    """
    if not CATEGORY_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Modello categoria non trovato: {CATEGORY_MODEL_FILE}\n"
            "Esegui prima: python src\\02_train_models.py"
        )

    if not PRIORITY_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Modello priorità non trovato: {PRIORITY_MODEL_FILE}\n"
            "Esegui prima: python src\\02_train_models.py"
        )

    category_model = joblib.load(CATEGORY_MODEL_FILE)
    priority_model = joblib.load(PRIORITY_MODEL_FILE)

    return category_model, priority_model


def load_batch_file() -> pd.DataFrame:
    """
    Carica il file CSV contenente i ticket da classificare.

    Il file deve contenere almeno:
    - title
    - body

    La colonna id è consigliata. Se manca, viene creata automaticamente.
    """
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File batch non trovato: {INPUT_FILE}\n"
            "Crea prima il file data\\batch_ticket_da_predire.csv"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {"title", "body"}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Il file batch non contiene tutte le colonne richieste. "
            f"Colonne mancanti: {missing_columns}"
        )

    if "id" not in df.columns:
        df.insert(0, "id", range(1, len(df) + 1))

    return df


# ============================================================
# PREPARAZIONE E PREDIZIONE
# ============================================================

def prepare_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepara i testi dei ticket per la predizione.

    Viene creata la colonna 'text' unendo:
    - title
    - body

    Poi viene applicata la stessa pulizia usata nel training.
    """
    df = df.copy()

    df["title"] = df["title"].fillna("")
    df["body"] = df["body"].fillna("")

    df["text"] = (df["title"] + " " + df["body"]).apply(clean_text)

    return df


def predict_with_confidence(model, texts: pd.Series):
    """
    Esegue la predizione e calcola una semplice confidenza.

    La confidenza è la probabilità più alta assegnata dal modello
    tra le classi possibili.

    Esempio:
    - Amministrazione: 0.80
    - Commerciale: 0.10
    - Tecnico: 0.10

    La classe prevista sarà Amministrazione con confidenza 0.80.
    """
    predictions = model.predict(texts)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(texts)
        confidence = probabilities.max(axis=1)
    else:
        confidence = [None] * len(texts)

    return predictions, confidence


def main() -> None:
    print("Caricamento modelli...")
    category_model, priority_model = load_models()

    print("Caricamento file batch...")
    df = load_batch_file()

    print("Preparazione testi...")
    df = prepare_text(df)

    print("Predizione categoria...")
    category_predictions, category_confidence = predict_with_confidence(
        category_model,
        df["text"],
    )

    print("Predizione priorità...")
    priority_predictions, priority_confidence = predict_with_confidence(
        priority_model,
        df["text"],
    )

    output_df = df[["id", "title", "body"]].copy()

    output_df["category_predicted"] = category_predictions
    output_df["category_confidence"] = category_confidence

    output_df["priority_predicted"] = priority_predictions
    output_df["priority_confidence"] = priority_confidence

    output_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nPredizione batch completata correttamente.")
    print(f"Ticket elaborati: {len(output_df)}")
    print(f"File generato: {OUTPUT_FILE}")

    print("\nDistribuzione categorie previste:")
    print(output_df["category_predicted"].value_counts())

    print("\nDistribuzione priorità previste:")
    print(output_df["priority_predicted"].value_counts())

    print("\nPrime righe del file prodotto:")
    print(output_df.head())


if __name__ == "__main__":
    main()