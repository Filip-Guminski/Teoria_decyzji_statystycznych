# Prototyp klasyfikacji spamu (Laboratorium 3)

Lokalny prototyp klasyfikatora wiadomości e-mail (`spam` / `ham`) zbudowany na podstawie [plan.md](plan.md) oraz zbioru danych Apache SpamAssassin w `data/`. Prototyp działa wyłącznie lokalnie — nie łączy się ze skrzynką pocztową i nie modyfikuje oryginalnych plików danych.

## Struktura projektu

- `data/` — oryginalne dane z Labu 2 (`train.csv` — 180 wiadomości do uczenia, `validation.csv` — 60 wiadomości do końcowej oceny, `manifest.json`, `README.md`). Podział pozostaje nienaruszony.
- `src/` — kod rozwiązania:
  - `src/config.py` — konfiguracja ścieżek, cech i parametrów modelu.
  - `src/data.py` — wczytywanie CSV (UTF-8) i weryfikacja integralności z `manifest.json`.
  - `src/features.py` — dwuetapowa reprezentacja tekstu: 4 cechy strukturalne z surowego tekstu (`upper_ratio`, `char_length`, `has_html`, `is_reply`) + `MinMaxScaler` oraz `TfidfVectorizer` (lowercase, 1–2-gramy, `min_df=2`).
  - `src/train.py` — uczenie Regresji Logistycznej (L2) wyłącznie na `data/train.csv` i zapis artefaktów.
  - `src/predict.py` — wczytanie zapisanych artefaktów bez ponownego uczenia i predykcja (`--text`, `--file`, `--csv`).
  - `src/evaluate.py` — ocena zapisanego modelu na `data/validation.csv`, analiza błędów po `message_id` oraz 5-krotna walidacja krzyżowa (CV) wyłącznie na `data/train.csv`.
- `tests/` — testy jednostkowe i behawioralne (`pytest`), w tym test ponownego wczytania artefaktów i predykcji bez powtarzania uczenia.
- `artifacts/` — zapisany potok (`model_pipeline.joblib`) i metadane z progiem decyzyjnym (`metadata.json`).
- `results/` — wyniki predykcji, metryk, analizy błędów i eksperymentów CV.

## Wymagane zależności

- Python 3.11+ (przetestowano na Python 3.13.9)
- Pakiety z `requirements.txt`: `numpy`, `scipy`, `pandas`, `scikit-learn`, `joblib`, `pytest`.

Instalacja zależności (z katalogu `project/`):

```bash
python -m pip install -r requirements.txt
```

## Sposób uruchomienia

Wszystkie poniższe polecenia uruchamiaj z katalogu `project/`:

### 1. Trening modelu i zapis artefaktów (wyłącznie na `data/train.csv`)

```bash
python -m src.train
```

Zapisuje gotowy potok (ekstraktor 4 cech + `MinMaxScaler` + `TfidfVectorizer` + `LogisticRegression`) do `artifacts/model_pipeline.joblib` oraz konfigurację i próg (`0.50`) do `artifacts/metadata.json`.

### 2. Ewaluacja na `data/validation.csv` i eksperymenty CV na `data/train.csv`

```bash
python -m src.evaluate --run-cv-experiments
```

Wczytuje zapisane artefakty z `artifacts/` bez powtarzania uczenia, generuje predykcje dla `data/validation.csv` i zapisuje wyniki w `results/`. Flaga `--run-cv-experiments` dodatkowo uruchamia 5-krotną warstwową walidację krzyżową wyłącznie na `data/train.csv`.

### 3. Predykcja dla nowej wiadomości (bez ponownego uczenia)

Dla surowego tekstu z linii poleceń:

```bash
python -m src.predict --text "Subject: FREE OFFER NOW!\n<html><body>Click here!</body></html>"
```

Dla wiadomości z pliku tekstowego lub zbioru CSV:

```bash
python -m src.predict --file sciezka/do/wiadomosci.txt
python -m src.predict --csv data/validation.csv --output results/custom_predictions.csv
```

### 4. Uruchomienie testów

```bash
python -m pytest tests -v
```

## Lokalizacje artefaktów i wyników

| Plik | Zawartość |
|---|---|
| `artifacts/model_pipeline.joblib` | Zapisany potok `scikit-learn` (ekstraktor 4 cech, `MinMaxScaler`, słownik i wagi TF-IDF, wyuczona Regresja Logistyczna). |
| `artifacts/metadata.json` | Próg decyzyjny (`0.50`), hiperparametry, rozmiar słownika i wersje bibliotek. |
| `results/predictions.csv` | Predykcje dla wszystkich 60 wiadomości z `data/validation.csv` (`message_id`, `true_label`, `predicted_label`, `spam_probability`, `is_error`, `error_type`, `shared_thread_with_train`). |
| `results/metrics.json` | Macierz pomyłek (TP, TN, FP, FN), Precision, Recall, F1, Accuracy, analiza wspólnych wątków i diagnostyka progów. |
| `results/errors.csv` | Zestawienie błędnych klasyfikacji wraz z `message_id` i tematem wiadomości. |
| `results/experiments_cv.json` | Wyniki 5-krotnej CV na `data/train.csv` (`min_df`, test ablacyjny 4 cech, `log1p`, pominięcie skrajnych wiadomości, przegląd progów OOF). |

## Wyniki konfiguracji bazowej (`validation.csv`, próg `0.50`)

- **Macierz pomyłek:** `TP = 19`, `TN = 40`, `FP = 0`, `FN = 1` (łącznie 60 wiadomości)
- **Precision:** `1.0000` | **Recall:** `0.9500` | **F1-score:** `0.9744`
- **Ograniczenia:** mały, historyczny korpus z 2003 r. o sztucznej proporcji klas 2:1 (`ham`:`spam`); jedyny błąd `FN` dotyczy wiadomości w języku francuskim (`017f0817d4c92951`), której słownictwo słabiej pokrywa się ze zbiorem treningowym.
