# Triage automatico dei ticket aziendali con tecniche di Machine Learning

## Descrizione del progetto

Questo progetto realizza un prototipo essenziale per il triage automatico di ticket aziendali tramite tecniche di Machine Learning.

Il sistema riceve in input un ticket composto da titolo e descrizione e restituisce:

- la categoria prevista del ticket;
- la priorità operativa suggerita.

Le categorie considerate sono:

- Amministrazione;
- Commerciale;
- Tecnico.

Le priorità considerate sono:

- bassa;
- media;
- alta.

Il progetto utilizza dati sintetici generati appositamente e non contiene informazioni personali reali.

---

## Obiettivo del progetto

L'obiettivo è dimostrare come un modello di classificazione testuale possa supportare lo smistamento iniziale dei ticket aziendali.

Il prototipo permette di:

- generare un dataset sintetico di ticket;
- addestrare un modello per classificare la categoria del ticket;
- addestrare un modello per stimare la priorità;
- valutare i modelli tramite accuracy, F1 macro e matrice di confusione;
- classificare un batch di ticket da file CSV;
- utilizzare una dashboard interattiva per inserire ticket singoli o caricare file CSV.

---

## Struttura del progetto

La struttura principale del progetto è la seguente:

- `data/`  
  Contiene il dataset sintetico e il file batch da classificare.

- `src/`  
  Contiene gli script Python principali.

- `models/`  
  Contiene i modelli addestrati salvati in formato `.pkl`.

- `outputs/`  
  Contiene metriche, matrici di confusione e file CSV con predizioni.

- `dashboard/`  
  Contiene la dashboard realizzata con Streamlit.

File principali:

- `src/01_generate_dataset.py`  
  Genera il dataset sintetico.

- `src/02_train_models.py`  
  Addestra e valuta i modelli di Machine Learning.

- `src/03_predict_batch.py`  
  Esegue predizioni su un batch di ticket.

- `src/utils.py`  
  Contiene funzioni di supporto, come la pulizia del testo.

- `dashboard/app.py`  
  Avvia la dashboard Streamlit.

---

## Dataset

Il dataset viene generato automaticamente dallo script:

`python src/01_generate_dataset.py`

Il file prodotto è:

`data/tickets_sintetici.csv`

Il dataset contiene 360 ticket sintetici.

Le colonne presenti sono:

- `id`: identificativo del ticket;
- `title`: titolo del ticket;
- `body`: descrizione del ticket;
- `category`: categoria reale del ticket;
- `priority`: priorità reale del ticket.

Le categorie sono bilanciate tra:

- Amministrazione;
- Commerciale;
- Tecnico.

Le priorità sono bilanciate tra:

- bassa;
- media;
- alta.

---

## Tecniche utilizzate

Il progetto utilizza una pipeline di classificazione testuale composta da:

1. pulizia del testo;
2. trasformazione del testo tramite TF-IDF;
3. classificazione tramite Logistic Regression.

La pulizia del testo comprende:

- conversione in minuscolo;
- rimozione della punteggiatura;
- eliminazione degli spazi multipli;
- unione di titolo e descrizione del ticket.

TF-IDF viene utilizzato per trasformare il testo in valori numerici.

Logistic Regression viene utilizzata per addestrare due modelli distinti:

- un modello per prevedere la categoria;
- un modello per prevedere la priorità.

---

## Requisiti

Il progetto richiede Python e le seguenti librerie:

- pandas;
- numpy;
- scikit-learn;
- matplotlib;
- streamlit;
- joblib.

Le librerie sono elencate nel file:

`requirements.txt`

---

## Installazione

Aprire il terminale nella cartella principale del progetto.

Creare un ambiente virtuale:

`python -m venv .venv`

Attivare l'ambiente virtuale su Windows:

`.venv\Scripts\activate`

Installare le librerie richieste:

`pip install -r requirements.txt`

---

## Esecuzione del progetto

### 1. Generazione del dataset sintetico

Eseguire:

`python src/01_generate_dataset.py`

Questo comando genera il file:

`data/tickets_sintetici.csv`

---

### 2. Addestramento dei modelli

Eseguire:

`python src/02_train_models.py`

Questo comando:

- carica il dataset;
- prepara il testo;
- divide i dati in training set e test set;
- addestra il modello per la categoria;
- addestra il modello per la priorità;
- calcola accuracy e F1 macro;
- genera le matrici di confusione;
- salva i modelli addestrati.

I modelli vengono salvati nella cartella:

`models/`

I risultati vengono salvati nella cartella:

`outputs/`

---

### 3. Predizione batch

Eseguire:

`python src/03_predict_batch.py`

Questo comando legge il file:

`data/batch_ticket_da_predire.csv`

e produce il file:

`outputs/predizioni_batch.csv`

Il file finale contiene:

- titolo del ticket;
- descrizione del ticket;
- categoria prevista;
- confidenza della categoria;
- priorità prevista;
- confidenza della priorità.

---

### 4. Avvio della dashboard

Eseguire:

`streamlit run dashboard/app.py`

In alternativa:

`python -m streamlit run dashboard/app.py`

La dashboard permette di:

- inserire manualmente un ticket;
- visualizzare la categoria prevista;
- visualizzare la priorità suggerita;
- osservare le parole più influenti;
- caricare un file CSV batch;
- scaricare un CSV con le predizioni.

---

## Risultati ottenuti

I risultati ottenuti sul test set sono:

| Modello | Accuracy | F1 macro |
|---|---:|---:|
| Categoria | 0.9306 | 0.9295 |
| Priorità | 0.9167 | 0.9166 |

Le metriche indicano che il modello è in grado di classificare correttamente la maggior parte dei ticket presenti nel test set.

Il modello per la categoria riconosce il reparto di competenza tra Amministrazione, Commerciale e Tecnico.

Il modello per la priorità suggerisce il livello operativo tra bassa, media e alta.

---

## File di output principali

| File | Descrizione |
|---|---|
| `outputs/metriche_modelli.txt` | Report testuale con accuracy, F1 macro e classification report |
| `outputs/confusion_matrix_categoria.png` | Matrice di confusione per la categoria |
| `outputs/confusion_matrix_priorita.png` | Matrice di confusione per la priorità |
| `outputs/predizioni_test.csv` | Predizioni sul test set |
| `outputs/predizioni_batch.csv` | Predizioni su un batch di nuovi ticket |

---

## Limiti del progetto

Il progetto presenta alcuni limiti:

- il dataset è sintetico;
- i ticket sono brevi e controllati;
- il modello non è stato addestrato su dati aziendali reali;
- non è stata applicata lemmatizzazione;
- non è stata usata una lista completa di stopword italiane;
- i casi molto ambigui possono essere classificati in modo non corretto;
- le soglie di confidenza non sono state usate per bloccare automaticamente predizioni incerte.

---

## Possibili miglioramenti futuri

Possibili sviluppi futuri includono:

- addestramento su ticket reali anonimizzati;
- introduzione di stopword italiane;
- uso della lemmatizzazione;
- ampliamento del dataset;
- aggiunta di ulteriori categorie aziendali;
- gestione dei ticket assegnabili a più reparti;
- uso di soglie di confidenza per inviare a revisione manuale i casi incerti;
- confronto con altri algoritmi di classificazione.

---

## Autore

Marco Messina  
Matricola: 0312301715  
Corso di Laurea: Informatica per le Aziende Digitali L-31  
Titolo elaborato: Triage automatico dei ticket aziendali con tecniche di Machine Learning