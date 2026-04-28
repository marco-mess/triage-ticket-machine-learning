from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils import clean_text


# ============================================================
# PERCORSI DEL PROGETTO
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

DATA_FILE = DATA_DIR / "tickets_sintetici.csv"

OUTPUTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# ============================================================
# ETICHETTE ATTESE
# ============================================================

CATEGORY_LABELS = [
    "Amministrazione",
    "Commerciale",
    "Tecnico",
]

PRIORITY_LABELS = [
    "bassa",
    "media",
    "alta",
]


# ============================================================
# CARICAMENTO E PREPARAZIONE DATASET
# ============================================================

def load_dataset() -> pd.DataFrame:
    """
    Carica il dataset sintetico generato dallo script 01_generate_dataset.py.

    Il dataset deve contenere le colonne:
    - id
    - title
    - body
    - category
    - priority
    """
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"File non trovato: {DATA_FILE}\n"
            "Prima esegui lo script: python src\\01_generate_dataset.py"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = {"id", "title", "body", "category", "priority"}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Il dataset non contiene tutte le colonne richieste. "
            f"Colonne mancanti: {missing_columns}"
        )

    return df


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepara il dataset per il Machine Learning.

    Viene creata una nuova colonna chiamata 'text', ottenuta unendo:
    - title
    - body

    Il testo viene poi pulito tramite clean_text().
    """
    df = df.copy()

    df["title"] = df["title"].fillna("")
    df["body"] = df["body"].fillna("")

    df["text"] = (df["title"] + " " + df["body"]).apply(clean_text)

    return df


def choose_stratification_labels(df: pd.DataFrame) -> pd.Series:
    """
    Crea etichette combinate categoria-priorità per lo split train/test.

    La stratificazione serve a mantenere nel training set e nel test set
    una distribuzione simile delle classi.

    In questo progetto usiamo una stratificazione combinata, ad esempio:
    - Amministrazione_bassa
    - Amministrazione_media
    - Amministrazione_alta
    - Tecnico_bassa
    - ...

    Questo è utile perché il dataset è bilanciato su 9 combinazioni.
    """
    combined_labels = df["category"].astype(str) + "_" + df["priority"].astype(str)

    if combined_labels.value_counts().min() < 2:
        raise ValueError(
            "Impossibile stratificare: almeno una combinazione categoria-priorità "
            "ha meno di 2 esempi."
        )

    return combined_labels


# ============================================================
# COSTRUZIONE MODELLO
# ============================================================

def build_text_classifier() -> Pipeline:
    """
    Costruisce una pipeline di classificazione testuale.

    Pipeline significa sequenza ordinata di passaggi.

    In questo caso:
    1. TfidfVectorizer:
       trasforma il testo in numeri.
    2. LogisticRegression:
       usa quei numeri per imparare a classificare i ticket.

    Parametri principali:
    - ngram_range=(1, 2):
      considera sia parole singole sia coppie di parole.
      Esempio:
      "fattura"
      "nota credito"

    - max_df=0.95:
      ignora termini troppo frequenti, presenti in quasi tutti i testi.

    - class_weight="balanced":
      aiuta il modello a trattare le classi in modo equilibrato.
      Nel nostro dataset le classi sono già bilanciate, ma questo parametro
      rende la scelta più robusta.
    """
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    max_features=200,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    return model


# ============================================================
# VALUTAZIONE
# ============================================================

def evaluate_model(
    model_name: str,
    model: Pipeline,
    x_test: pd.Series,
    y_test: pd.Series,
    labels: list,
    confusion_matrix_file: Path,
) -> dict:
    """
    Valuta un modello già addestrato.

    Metriche calcolate:
    - accuracy;
    - F1 macro;
    - classification report;
    - matrice di confusione.

    Accuracy:
    percentuale di previsioni corrette sul totale.

    F1 macro:
    media della F1 calcolata separatamente per ogni classe.
    È utile perché assegna lo stesso peso a tutte le classi.

    Matrice di confusione:
    tabella che confronta etichette reali ed etichette previste.
    """
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=labels,
        ax=ax,
    )

    ax.set_title(f"Matrice di confusione - {model_name}")
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe reale")

    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    fig.savefig(confusion_matrix_file, dpi=150)
    plt.close(fig)

    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "classification_report": report,
        "predictions": y_pred,
    }


def save_metrics_report(
    category_results: dict,
    priority_results: dict,
    train_size: int,
    test_size: int,
    category_distribution_train: pd.Series,
    category_distribution_test: pd.Series,
    priority_distribution_train: pd.Series,
    priority_distribution_test: pd.Series,
) -> None:
    """
    Salva su file TXT le metriche principali dei due modelli.
    """
    metrics_file = OUTPUTS_DIR / "metriche_modelli.txt"

    content = f"""
REPORT METRICHE MODELLI
=======================

Dataset:
- Numero esempi training set: {train_size}
- Numero esempi test set: {test_size}
- Suddivisione: 80% training, 20% test
- Random state: 42

Distribuzione categorie nel training set:
{category_distribution_train.to_string()}

Distribuzione categorie nel test set:
{category_distribution_test.to_string()}

Distribuzione priorità nel training set:
{priority_distribution_train.to_string()}

Distribuzione priorità nel test set:
{priority_distribution_test.to_string()}


MODELLO 1 - CLASSIFICAZIONE CATEGORIA
-------------------------------------
Obiettivo:
prevedere il reparto corretto tra Amministrazione, Commerciale e Tecnico.

Accuracy: {category_results["accuracy"]:.4f}
F1 macro: {category_results["f1_macro"]:.4f}

Report per classe:
{category_results["classification_report"]}


MODELLO 2 - STIMA PRIORITÀ
--------------------------
Obiettivo:
prevedere la priorità operativa tra bassa, media e alta.

Accuracy: {priority_results["accuracy"]:.4f}
F1 macro: {priority_results["f1_macro"]:.4f}

Report per classe:
{priority_results["classification_report"]}
"""

    metrics_file.write_text(content, encoding="utf-8")


# ============================================================
# FUNZIONE PRINCIPALE
# ============================================================

def main() -> None:
    print("Caricamento dataset...")
    df = load_dataset()

    print("Preparazione testo...")
    df = prepare_dataset(df)

    print("Controllo dimensione dataset...")
    print(f"Numero totale ticket: {len(df)}")

    print("\nDistribuzione categorie dataset completo:")
    print(df["category"].value_counts().sort_index())

    print("\nDistribuzione priorità dataset completo:")
    print(df["priority"].value_counts().sort_index())

    stratify_labels = choose_stratification_labels(df)

    print("\nSuddivisione train/test 80/20 con stratificazione...")
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=stratify_labels,
    )

    x_train = train_df["text"]
    x_test = test_df["text"]

    y_category_train = train_df["category"]
    y_category_test = test_df["category"]

    y_priority_train = train_df["priority"]
    y_priority_test = test_df["priority"]

    print(f"Esempi training set: {len(train_df)}")
    print(f"Esempi test set: {len(test_df)}")

    print("\nDistribuzione categorie training set:")
    print(y_category_train.value_counts().sort_index())

    print("\nDistribuzione categorie test set:")
    print(y_category_test.value_counts().sort_index())

    print("\nDistribuzione priorità training set:")
    print(y_priority_train.value_counts().sort_index())

    print("\nDistribuzione priorità test set:")
    print(y_priority_test.value_counts().sort_index())

    print("\nAddestramento modello categoria...")
    category_model = build_text_classifier()
    category_model.fit(x_train, y_category_train)

    print("Addestramento modello priorità...")
    priority_model = build_text_classifier()
    priority_model.fit(x_train, y_priority_train)

    print("Valutazione modello categoria...")
    category_results = evaluate_model(
        model_name="Categoria",
        model=category_model,
        x_test=x_test,
        y_test=y_category_test,
        labels=CATEGORY_LABELS,
        confusion_matrix_file=OUTPUTS_DIR / "confusion_matrix_categoria.png",
    )

    print("Valutazione modello priorità...")
    priority_results = evaluate_model(
        model_name="Priorità",
        model=priority_model,
        x_test=x_test,
        y_test=y_priority_test,
        labels=PRIORITY_LABELS,
        confusion_matrix_file=OUTPUTS_DIR / "confusion_matrix_priorita.png",
    )

    print("Salvataggio modelli...")
    joblib.dump(category_model, MODELS_DIR / "modello_categoria.pkl")
    joblib.dump(priority_model, MODELS_DIR / "modello_priorita.pkl")

    print("Salvataggio metriche...")
    save_metrics_report(
        category_results=category_results,
        priority_results=priority_results,
        train_size=len(train_df),
        test_size=len(test_df),
        category_distribution_train=y_category_train.value_counts().sort_index(),
        category_distribution_test=y_category_test.value_counts().sort_index(),
        priority_distribution_train=y_priority_train.value_counts().sort_index(),
        priority_distribution_test=y_priority_test.value_counts().sort_index(),
    )

    print("Salvataggio predizioni sul test set...")
    predictions_df = test_df[
        ["id", "title", "body", "category", "priority"]
    ].copy()

    predictions_df["category_predicted"] = category_results["predictions"]
    predictions_df["priority_predicted"] = priority_results["predictions"]

    predictions_df.to_csv(
        OUTPUTS_DIR / "predizioni_test.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nTraining completato correttamente.")

    print("\nRisultati modello categoria:")
    print(f"Accuracy: {category_results['accuracy']:.4f}")
    print(f"F1 macro: {category_results['f1_macro']:.4f}")

    print("\nRisultati modello priorità:")
    print(f"Accuracy: {priority_results['accuracy']:.4f}")
    print(f"F1 macro: {priority_results['f1_macro']:.4f}")

    print("\nFile generati:")
    print(f"- {MODELS_DIR / 'modello_categoria.pkl'}")
    print(f"- {MODELS_DIR / 'modello_priorita.pkl'}")
    print(f"- {OUTPUTS_DIR / 'metriche_modelli.txt'}")
    print(f"- {OUTPUTS_DIR / 'confusion_matrix_categoria.png'}")
    print(f"- {OUTPUTS_DIR / 'confusion_matrix_priorita.png'}")
    print(f"- {OUTPUTS_DIR / 'predizioni_test.csv'}")


if __name__ == "__main__":
    main()