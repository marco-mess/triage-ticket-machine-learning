import re


def clean_text(text: str) -> str:
    """
    Pulisce un testo in modo semplice e riproducibile.

    Operazioni eseguite:
    1. converte il valore ricevuto in stringa;
    2. trasforma tutto in minuscolo;
    3. rimuove la punteggiatura;
    4. mantiene lettere accentate, numeri e spazi;
    5. elimina eventuali spazi multipli.

    Esempio:
    "Errore durante il LOGIN!!!"
    diventa:
    "errore durante il login"
    """
    if text is None:
        return ""

    text = str(text)
    text = text.lower()

    # Rimuove la punteggiatura mantenendo lettere, numeri, underscore,
    # spazi e principali lettere accentate italiane.
    text = re.sub(r"[^\w\sàèéìòù]", " ", text, flags=re.UNICODE)

    # Sostituisce più spazi consecutivi con un solo spazio.
    text = re.sub(r"\s+", " ", text).strip()

    return text