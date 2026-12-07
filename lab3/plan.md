## 1. Cel i zakres

- Prototyp otrzymuje surowy tekst wiadomości e-mail.
- Zwraca przewidywaną kategorię (`spam` lub `ham`) oraz prawdopodobieństwo bycia spamem $[0,1]$.
- Służy do wykrywania wiadomości e-mail, które są spamem.
- Zachowujemy oryginalny, warstwowy podział danych `data/train.csv` wyłącznie do uczenia oraz `data/validation.csv` wyłącznie do końcowej oceny.

---

## 2. Wybrane podejście i uzasadnienie

- Wczytanie plików pełnym parserem CSV (kodowanie UTF-8, obsługa wieloliniowych wiadomości). W obu zbiorach nie ma braków danych (0 pustych pól) ani duplikatów tekstu czy identyfikatorów.
- Kolumna `message_id` zostaje wyłączona z cech modelu (służy tylko do identyfikacji wiadomości podczas analizy błędów).
- Kolumna `label` stanowi cel uczenia i oceny (`1` = spam, `0` = ham).
- **Dwuetapowa reprezentacja wiadomości (`text`):**
  - **Najpierw (przed normalizacją liter) ekstrakcja 4 prostych cech strukturalnych z surowego tekstu:**
    - `upper_ratio` (udział wielkich liter — w `train.csv` średnio 14,4% w spam vs 6,2% w ham),
    - `char_length` (długość wiadomości — w `train.csv` średnio 2354 znaki w spam vs 1379 znaków w ham),
    - `has_html` (obecność znaczników HTML — częstsza w spam),
    - `is_reply` (czy temat zaczyna się od `Subject: Re:` — w `train.csv` 41,7% w ham vs 6,7% w spam).
  - **Następnie normalizacja tekstu (zamiana na małe litery) i wektoryzacja TF-IDF (1-gramy i 2-gramy):**
    - Zamiana na małe litery zapobiega sztucznemu rozdrabnianiu słownika przy małym zbiorze (180 maili), a wcześniejsze wyliczenie `upper_ratio` sprawia, że nie tracimy informacji o pisaniu WIELKIMI LITERAMI.
    - TF-IDF z normalizacją długości wektora wyrównuje wpływ skrajnie różnej długości maili (od 15 do 2810 słów) i osłabia słowa występujące w każdym mailu, a dodanie 2-gramów (par sąsiednich słów) pozwala uchwycić krótkie zwroty (np. `"per minute"`, `"credit cards"`).
- **Co reprezentacja zachowuje, a co traci:** Zachowuje kluczowe słownictwo, lokalne pary słów oraz styl/strukturę maila (CAPS, długość, HTML, odpowiedź `Re:`), natomiast pomija pełną składnię całych zdań oraz synonimy spoza słownika treningowego.
- **Wybór modelu i porównanie z alternatywą:**
  - **Wybrany model:** Regresja Logistyczna z regularyzacją L2.
  - **Dlaczego:** Dobrze radzi sobie z wysokowymiarową, rzadką macierzą TF-IDF przy małej liczbie przykładów (180 maili), naturalnie łączy cechy TF-IDF z ciągłymi cechami strukturalnymi (`upper_ratio`, `char_length`), optymalizuje wagi wszystkich cech wspólnie (nie dubluje wpływu skorelowanych słów i bigramów) oraz zwraca dobrze skalibrowane prawdopodobieństwa pozwalające regulować próg ostrożności.

---

## 3. Kroki planu i ich zależności

- **Krok 1 – Wczytanie i rozdzielenie kolumn:** Oddzielenie `text` (wejście), `label` (etykieta 0/1) oraz `message_id` (identyfikator pomocniczy).
- **Krok 2 – Dopasowanie reprezentacji wyłącznie na `train.csv`:**
  - Wyliczenie 4 cech strukturalnych na surowym tekście `train.csv` i dopasowanie na nich parametrów skalowania.
  - Zamiana tekstu `train.csv` na małe litery i dopasowanie słownika oraz wag rzadkości TF-IDF wyłącznie na 180 wiadomościach treningowych.
  - Połączenie cech TF-IDF i przeskalowanych cech strukturalnych w macierz treningową $X_{\text{train}}$.
- **Krok 3 – Uczenie modelu:** Wytrenowanie Regresji Logistycznej (L2) na macierzy $X_{\text{train}}$ oraz etykietach $y_{\text{train}}$.
- **Krok 4 – Zapis artefaktów do późniejszego użycia:** Zachowanie na dysku: (a) dopasowanego słownika i wag IDF ekstraktora TF-IDF, (b) parametrów skalowania 4 cech strukturalnych, (c) wyuczonych wag modelu Regresji Logistycznej oraz (d) ustalonego progu decyzyjnego. (Są one niezbędne, by nową wiadomość bez etykiety przekształcić dokładnie do tej samej przestrzeni cech i sklasyfikować).
- **Krok 5 – Przekształcenie `validation.csv` i predykcja:** Zastosowanie zapisanego w Kroku 2 słownika TF-IDF i skalera (bez ponownego uczenia!) na 60 wiadomościach z `validation.csv` → wygenerowanie prawdopodobieństw i przewidywanych etykiet przez model z Kroku 3.
- **Krok 6 – Ocena i analiza błędów:** Porównanie przewidywanych etykiet z prawdziwymi etykietami `label` z `validation.csv` oraz sprawdzenie po `message_id`, na których wiadomościach model się pomylił.

---

## 4. Planowana ocena

- **Izolacja danych walidacyjnych:** Zbiór `validation.csv` nie bierze udziału ani w uczeniu wag modelu, ani w budowie słownika TF-IDF czy liczeniu statystyk skalowania (ochrona przed przeciekiem informacji — _data leakage_ — oraz przeuczeniem).
- **Dlaczego samo Accuracy nie wystarczy:** Klasy są niezbalansowane w stosunku 2:1 (66,7% ham, 33,3% spam), więc model przewidujący zawsze ham uzyskałby 66,7% Accuracy przy zerowej użyteczności.
- **Wybrane miary (dla klasy pozytywnej `1` = spam):**
  - **Macierz pomyłek (Confusion Matrix):** Pokazuje dokładną liczbę sztuk dla 4 przypadków na 60 mailach walidacyjnych (TP, TN, FP, FN).
  - **Precision (Precyzja = $\frac{TP}{TP + FP}$):** Pokazuje ochronę przed fałszywymi alarmami (FP — prawidłowy mail ham błędnie oznaczony jako spam). To najważniejszy wskaźnik bezpieczeństwa dla użytkownika, bo błąd FP grozi przeoczeniem ważnej korespondencji.
  - **Recall (Czułość = $\frac{TP}{TP + FN}$):** Pokazuje, jaką część rzeczywistego spamu wyłapaliśmy, czyli mierzy problem przeoczonego spamu (FN — spam wpuszczony jako ham).
  - **F1-score:** Średnia harmoniczna Precision i Recall, oceniająca łączny balans modelu.

---

## 5. Niewiadome i możliwe korekty

- **Wpływ wspólnych wątków między `train.csv` a `validation.csv`:** W danych wykryliśmy 6 powtarzających się tematów wiadomości między zbiorami.
  - _Sprawdzenie:_ Porównamy błędy modelu na mailach ze wspólnych wątków i spoza nich.
  - _Korekta:_ Gdyby model działał dobrze tylko na znanych wątkach, wzmocnimy regularyzację L2 i odfiltrujemy rzadkie słowa specyficzne dla pojedynczych wątków.
- **Wybór progu rzadkości słów (`min_df = 1` vs `min_df = 2` lub `3`) oraz zakresu n-gramów:** Przy tylko 60 mailach spam w `train.csv`, `min_df = 1` zachowuje rzadkie słowa spamowe, ale może wprowadzać szum (literówki, nazwiska).
  - _Sprawdzenie:_ Porównanie w walidacji krzyżowej na `train.csv` słownika z `min_df = 1` vs `min_df = 2`.
  - _Korekta:_ Jeśli model przeucza się na pojedynczych słowach, podniesiemy `min_df` do 2 lub 3 i ograniczymy liczbę cech.
- **Rzeczywisty zysk z 4 cech strukturalnych (szczególnie surowej długości `char_length`):** Choć średnio spam jest dłuższy, najdłuższy pojedynczy mail w `train.csv` (20 076 znaków) to akurat ham.
  - _Sprawdzenie:_ Test ablacyjny (model z samym TF-IDF vs TF-IDF + cechy strukturalne).
  - _Korekta:_ Zastosowanie logarytmu długości `log(1 + char_length)` lub odrzucenie cechy, która nie poprawia wyniku.
- **Dostosowanie progu decyzyjnego prawdopodobieństwa (domyślnie `0.50`):**
  - _Sprawdzenie:_ Analiza liczby błędów FP i FN przy różnych progach na zbiorze walidacyjnym.
  - _Korekta:_ Jeśli przy progu `0.50` pojawiają się fałszywe alarmy ($FP > 0$, czyli ham wpada do spamu), podniesiemy próg decyzyjny (np. do `0.70`), kosztem nieco niższego Recall, aby chronić prawidłową pocztę.

---

## 6. Doprecyzowanie implementacyjne (ustalenia do Labu 3)

Na podstawie analizy braków planu przed rozpoczęciem implementacji doprecyzowano poniższe szczegóły techniczne:

- **Dokładne definicje 4 cech strukturalnych (wyliczane na surowym tekście przed normalizacją):**
  - `upper_ratio` — liczba wielkich liter (`isupper()`) dzielona przez liczbę wszystkich liter (`isalpha()`); `0.0` przy braku liter.
  - `char_length` — długość wiadomości w znakach (`len(text)`).
  - `has_html` — wartość binarna `0/1` dla rzeczywistych znaczników HTML (`<(html|body|div|p|br|table|tr|td|a|font|img|span|head|style)\b[^>]*>`, bez rozróżniania wielkości liter), bez dopasowywania adresów e-mail `<adres@domena>` ani encji typu `&#8220;`.
  - `is_reply` — wartość binarna `0/1`, gdy pierwsza linia tekstu pasuje do `^Subject:\s*Re:` (bez rozróżniania wielkości liter).
- **Skalowanie i warianty dla skrajnych długości:** 4 cechy strukturalne skalowane przez `MinMaxScaler`. W eksperymentach CV na `train.csv` dodatkowo sprawdzany jest wariant `log1p(char_length)` oraz wariant z pominięciem skrajnie długich wiadomości (`> 15 000` znaków) podczas uczenia.
- **Bazowe parametry TF-IDF i modelu:**
  - `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=False)` (w CV porównanie `min_df` ∈ {1, 2, 3}).
  - `LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=2026)` (domyślna regularyzacja L2).
- **Polityka progu decyzyjnego:** start od `0.50`; przegląd progów i porównanie wariantów wykonywane są w 5-krotnej warstwowej walidacji krzyżowej wyłącznie na `train.csv` (bez przecieku z `validation.csv`), a tabela progów na `validation.csv` ma charakter wyłącznie diagnostyczny.
- **Środowisko i zależności:** Python 3.13+, `pandas`, `numpy`, `scipy`, `scikit-learn`, `joblib`, `pytest` (zapisane w `requirements.txt`).
- **Architektura kodu i serializacja:**
  - Moduły w `src/`: `config.py`, `data.py`, `features.py`, `train.py`, `predict.py`, `evaluate.py`.
  - Artefakty w `artifacts/`: jeden potok `model_pipeline.joblib` (ekstraktor 4 cech + `MinMaxScaler` + `TfidfVectorizer` + `LogisticRegression`) oraz `metadata.json` z progiem decyzyjnym i parametrami.
  - Wyniki w `results/`: `predictions.csv`, `metrics.json`, `errors.csv`, `experiments_cv.json`.
- **Feedback i granice samodzielności:** automatyczne testy `pytest` w `tests/` (integralność `data/` wobec `manifest.json`, testy cech, test behawioralny ponownego wczytania modelu i predykcji bez powtarzania uczenia, spójność metryk); błędy techniczne agent poprawia samodzielnie, natomiast każda zmiana merytoryczna konfiguracji/progu wymaga konsultacji.
