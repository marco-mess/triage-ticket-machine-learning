import random
import re
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURAZIONE GENERALE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = DATA_DIR / "tickets_sintetici.csv"

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

TICKETS_PER_COMBINATION = 40

CATEGORIES_ORDER = [
    "Amministrazione",
    "Commerciale",
    "Tecnico",
]

PRIORITIES_ORDER = [
    "bassa",
    "media",
    "alta",
]


# ============================================================
# DATI PER CATEGORIA
# ============================================================

CATEGORY_DATA = {
    "Amministrazione": {
        "core_terms": [
            "fattura",
            "copia fattura",
            "fattura ordine",
            "pagamento",
            "rimborso",
            "nota di credito",
            "dati fiscali",
            "addebito",
            "documento contabile",
            "documentazione contabile",
            "scadenza pagamento",
        ],
        "intent_sentences": [
            "serve una verifica contabile da parte dell'ufficio amministrativo",
            "la richiesta riguarda importi, documenti fiscali o registrazioni amministrative",
            "il cliente chiede un controllo sui dati amministrativi della pratica",
            "la risposta richiede il controllo di una pratica contabile",
            "sono coinvolti documenti amministrativi collegati al cliente",
            "il cliente richiede una copia o una verifica della fattura",
            "la pratica riguarda documentazione contabile collegata a un ordine già effettuato",
        ],
        "title_templates": [
            "Richiesta su pratica cliente",
            "Verifica documentazione",
            "Aggiornamento richiesta aziendale",
            "Controllo pratica aperta",
            "Supporto per {topic}",
            "Chiarimento su {topic}",
        ],
    },
    "Commerciale": {
        "core_terms": [
            "preventivo",
            "offerta",
            "ordine",
            "promozione",
            "contratto",
            "disponibilità prodotto",
            "condizioni commerciali",
            "fornitura",
        ],
        "intent_sentences": [
            "serve il coinvolgimento di un referente commerciale",
            "la richiesta riguarda condizioni di vendita, ordine o proposta commerciale",
            "il cliente desidera informazioni prima di confermare l'acquisto",
            "la risposta richiede una valutazione dell'offerta o del contratto",
            "sono coinvolti tempi, disponibilità o condizioni di fornitura",
        ],
        "title_templates": [
            "Richiesta su pratica cliente",
            "Verifica documentazione",
            "Aggiornamento richiesta aziendale",
            "Controllo pratica aperta",
            "Supporto per {topic}",
            "Chiarimento su {topic}",
        ],
    },
    "Tecnico": {
        "core_terms": [
            "login",
            "portale",
            "accesso al portale",
            "errore login",
            "messaggio di errore",
            "applicazione",
            "password",
            "caricamento file",
            "dashboard",
            "servizio online",
            "configurazione",
            "sistema non raggiungibile",
            "malfunzionamento",
        ],
        "intent_sentences": [
            "serve una verifica tecnica del comportamento della piattaforma",
            "la richiesta riguarda accessi, configurazioni o funzionalità digitali",
            "il cliente segnala un comportamento anomalo del sistema",
            "la risposta richiede controllo tecnico su applicazione o area clienti",
            "sono coinvolti strumenti informatici utilizzati dal cliente",
            "il cliente segnala un errore durante l'utilizzo del servizio online",
            "la richiesta riguarda un problema di accesso o un malfunzionamento del portale",
        ],
        "title_templates": [
            "Richiesta su pratica cliente",
            "Verifica documentazione",
            "Aggiornamento richiesta aziendale",
            "Controllo pratica aperta",
            "Supporto per {topic}",
            "Chiarimento su {topic}",
        ],
    },
}


# ============================================================
# DATI PER PRIORITÀ
# ============================================================

PRIORITY_DATA = {
    "bassa": {
        "signals": [
            "la richiesta è informativa e può essere gestita senza urgenza",
            "il cliente chiede solo un chiarimento per uso futuro",
            "non risultano blocchi operativi o scadenze immediate",
            "la risposta può essere fornita secondo le normali tempistiche",
            "il ticket serve per avere dettagli prima di procedere",
        ],
        "soft_signals": [
            "viene usato il termine urgente solo per chiedere cortesia, ma non c'è un blocco reale",
            "è presente un riferimento a errore passato, già risolto",
            "la richiesta contiene pochi dettagli ma non segnala impatti immediati",
        ],
    },
    "media": {
        "signals": [
            "la pratica richiede un aggiornamento entro tempi ragionevoli",
            "il ticket non è bloccante ma può generare ritardi",
            "è presente una scadenza da rispettare nei prossimi giorni",
            "il cliente sollecita una risposta per completare la procedura",
            "la richiesta ha un impatto operativo moderato",
        ],
        "soft_signals": [
            "il cliente usa un tono urgente, ma l'attività può proseguire temporaneamente",
            "è citato un problema tecnico già parzialmente aggirato",
            "serve una verifica perché la pratica è ancora aperta",
        ],
    },
    "alta": {
        "signals": [
            "il cliente non riesce a completare l'operazione principale",
            "la situazione impedisce la prosecuzione delle attività",
            "il problema è bloccante e richiede intervento rapido",
            "il servizio risulta fermo per l'utente",
            "l'anomalia causa un'interruzione operativa",
            "il cliente non riesce ad accedere al servizio",
            "il sistema restituisce un errore che impedisce di completare la procedura",
            "il servizio non è raggiungibile e blocca l'attività",
        ],
        "soft_signals": [
            "anche se il messaggio è breve, l'impatto operativo è immediato",
            "il cliente cita anche informazioni commerciali, ma il blocco è prioritario",
            "la pratica deve essere presa in carico subito per evitare fermo operativo",
        ],
    },
}


COMMON_TOPICS = [
    "pratica cliente",
    "richiesta aziendale",
    "segnalazione ricevuta",
    "situazione operativa",
    "procedura",
    "area clienti",
    "documentazione",
    "servizio",
]

CHANNELS = [
    "Ticket ricevuto tramite modulo web.",
    "Richiesta ricevuta via email.",
    "Segnalazione inserita nell'area clienti.",
    "Comunicazione aperta dal customer care.",
]

NEUTRAL_SENTENCES = [
    "Il testo è sintetico e contiene informazioni parziali.",
    "Il cliente chiede un riscontro da parte dell'assistenza.",
    "La pratica dovrà essere controllata prima della chiusura.",
    "La richiesta è stata registrata come ticket interno.",
]

CROSS_REFERENCES = {
    "Amministrazione": [
        "nel messaggio viene citato anche un ordine",
        "il cliente menziona il portale solo come canale di consultazione",
        "è presente un riferimento a una proposta commerciale precedente",
    ],
    "Commerciale": [
        "nel testo viene citata anche una fattura",
        "il cliente accenna al portale dove ha visto l'offerta",
        "è presente un riferimento a un pagamento futuro",
    ],
    "Tecnico": [
        "nel messaggio viene citato anche un ordine",
        "il cliente menziona una fattura solo come contesto",
        "è presente un riferimento commerciale non centrale",
    ],
}


TYPO_MAP = {
    "fattura": "fatura",
    "pagamento": "pagamnto",
    "preventivo": "preventvo",
    "offerta": "offeta",
    "portale": "portle",
    "password": "pasword",
    "cliente": "clinte",
    "richiesta": "richesta",
    "servizio": "servizo",
    "applicazione": "aplicazione",
    "documento": "documnto",
}


def apply_small_typos(text: str, probability: float = 0.08) -> str:
    """
    Introduce piccoli refusi in modo controllato.

    Non serve a creare errori casuali pesanti, ma a rendere alcuni ticket
    leggermente più realistici. Nei ticket reali possono comparire parole
    scritte velocemente o con piccoli errori.
    """
    words = text.split()
    new_words = []

    for word in words:
        clean_word = re.sub(r"[^\wàèéìòù]", "", word.lower())

        if clean_word in TYPO_MAP and random.random() < probability:
            new_words.append(TYPO_MAP[clean_word])
        else:
            new_words.append(word)

    return " ".join(new_words)


def create_ticket(category: str, priority: str, difficulty: str) -> dict:
    """
    Crea un ticket sintetico.

    La difficoltà può essere:
    - facile: testo più chiaro e coerente;
    - media: testo con qualche riferimento incrociato;
    - difficile: testo più generico o ambiguo.

    L'etichetta resta comunque corretta: viene assegnata in base
    all'intento principale del ticket.
    """
    category_info = CATEGORY_DATA[category]
    priority_info = PRIORITY_DATA[priority]

    if difficulty == "facile":
        topic = random.choice(category_info["core_terms"])
        title_template = random.choice(category_info["title_templates"])
        title = title_template.format(topic=topic)

        body = (
            f"{random.choice(CHANNELS)} "
            f"La richiesta riguarda {topic}. "
            f"{random.choice(category_info['intent_sentences'])}. "
            f"{random.choice(priority_info['signals'])}."
        )

        if random.random() < 0.25:
            body += " " + random.choice(NEUTRAL_SENTENCES)

    elif difficulty == "media":
        topic = random.choice(category_info["core_terms"] + COMMON_TOPICS)
        title_template = random.choice(category_info["title_templates"])
        title = title_template.format(topic=topic)

        if random.random() < 0.45:
            title = random.choice(
                [
                    "Verifica pratica cliente",
                    "Aggiornamento richiesta",
                    "Controllo situazione",
                    "Richiesta supporto",
                ]
            )

        body = (
            f"{random.choice(CHANNELS)} "
            f"Il ticket fa riferimento a {topic}. "
            f"{random.choice(category_info['intent_sentences'])}. "
            f"{random.choice(priority_info['signals'])}. "
            f"{random.choice(CROSS_REFERENCES[category])}."
        )

        if random.random() < 0.60:
            body += " " + random.choice(NEUTRAL_SENTENCES)

    else:
        topic = random.choice(COMMON_TOPICS)

        title = random.choice(
            [
                "Verifica pratica cliente",
                "Aggiornamento richiesta",
                "Controllo situazione",
                "Richiesta supporto",
                f"Chiarimento su {topic}",
            ]
        )

        other_categories = [
            item for item in CATEGORIES_ORDER if item != category
        ]

        decoy_category = random.choice(other_categories)
        decoy_word = random.choice(CATEGORY_DATA[decoy_category]["core_terms"])
        own_word = random.choice(category_info["core_terms"])

        body = (
            f"{random.choice(CHANNELS)} "
            f"La segnalazione riguarda una {topic} con riferimento a {decoy_word} e {own_word}. "
            f"{random.choice(priority_info['signals'])}. "
            f"{random.choice(category_info['intent_sentences'])}. "
            f"{random.choice(priority_info['soft_signals'])}."
        )

        if random.random() < 0.85:
            body += " " + random.choice(CROSS_REFERENCES[category])

    if random.random() < 0.10:
        title = apply_small_typos(title, probability=0.25)

    if random.random() < 0.10:
        body = apply_small_typos(body, probability=0.20)

    return {
        "title": title,
        "body": body,
        "category": category,
        "priority": priority,
    }


def generate_dataset() -> pd.DataFrame:
    """
    Genera un dataset sintetico bilanciato ma non eccessivamente semplice.

    Per ogni combinazione categoria-priorità vengono creati:
    - 18 ticket facili;
    - 14 ticket medi;
    - 8 ticket difficili.

    Totale:
    3 categorie x 3 priorità x 40 ticket = 360 ticket.
    """
    records = []
    used_texts = set()

    for category in CATEGORIES_ORDER:
        for priority in PRIORITIES_ORDER:
            difficulty_plan = (
                ["facile"] * 18
                + ["media"] * 14
                + ["difficile"] * 8
            )

            random.shuffle(difficulty_plan)

            for difficulty in difficulty_plan:
                created = False

                for _ in range(1000):
                    ticket = create_ticket(
                        category=category,
                        priority=priority,
                        difficulty=difficulty,
                    )

                    unique_key = (
                        ticket["title"],
                        ticket["body"],
                    )

                    if unique_key not in used_texts:
                        used_texts.add(unique_key)
                        records.append(ticket)
                        created = True
                        break

                if not created:
                    raise RuntimeError(
                        "Non è stato possibile generare un ticket univoco."
                    )

    random.shuffle(records)

    for index, record in enumerate(records, start=1):
        record["id"] = index

    df = pd.DataFrame(
        records,
        columns=["id", "title", "body", "category", "priority"],
    )

    return df


def run_quality_checks(df: pd.DataFrame) -> None:
    """
    Esegue controlli di qualità sul dataset.
    """
    required_columns = ["id", "title", "body", "category", "priority"]

    print("\nCONTROLLO QUALITÀ DATASET")
    print("=========================")

    print(f"Numero totale ticket: {len(df)}")

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        print(f"Colonne mancanti: {missing_columns}")
    else:
        print("Colonne richieste presenti: sì")

    missing_values = df[required_columns].isna().sum().sum()
    print(f"Valori mancanti: {missing_values}")

    duplicated_rows = df.duplicated(
        subset=["title", "body"]
    ).sum()
    print(f"Ticket duplicati: {duplicated_rows}")

    print("\nDistribuzione categorie:")
    print(df["category"].value_counts().sort_index())

    print("\nDistribuzione priorità:")
    print(df["priority"].value_counts().sort_index())

    print("\nDistribuzione incrociata categoria-priorità:")
    print(pd.crosstab(df["category"], df["priority"]))


def main() -> None:
    df = generate_dataset()

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("Dataset sintetico riprogettato generato correttamente.")
    print(f"Percorso file: {OUTPUT_FILE}")

    run_quality_checks(df)

    print("\nPrime 5 righe del dataset:")
    print(df.head())


if __name__ == "__main__":
    main()