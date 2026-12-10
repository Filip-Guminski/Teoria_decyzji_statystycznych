# LINK DO REPOZYTORIUM: https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/tree/main

> **Antigravity · Gemini 4 Argon · Medium**
> **Antigravity · Gemini 4 Neon · Medium**

## 1. Cel i zakres

- Prototyp otrzymuje surowy tekst wiadomości e-mail.
- Zwraca przewidywaną kategorię (`spam` lub `ham`) oraz prawdopodobieństwo bycia spamem $[0,1]$.
- Służy do wykrywania wiadomości e-mail, które są spamem.
- Zachowujemy oryginalny, warstwowy podział danych `data/train.csv` wyłącznie do uczenia oraz `data/validation.csv` wyłącznie do końcowej oceny.
- Prototyp działa lokalnie, bez podłączenia do skrzynki oraz bez usuwania wiadomości.
- Zbiór jest historycznym podzbiorem dydaktycznym z 2003 roku.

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
  - **Dlaczego:** Dobrze radzi sobie z wysokowymiarową, rzadką macierzą TF-IDF przy małej liczbie przykładów (180 maili), naturalnie łączy cechy TF-IDF z ciągłymi cechami strukturalnymi (`upper_ratio`, `char_length`), optymalizuje wagi wszystkich cech wspólnie (nie dubluje wpływu skorelowanych słów i bigramów) oraz zwraca dobrze skalibrowane prawdopodobieństwa pozwalające regulować próg ostrożności. Alternatywą byłby wielomianowy Naiwny Klasyfikator Bayesa. Problemem jest założenie o niezależności cech, tzn. traktuje każde słowo niezależnie od pozostałych. W rzeczywistości niektóre słowa często występują razem więc trzeba rozpatrywać je razem. W Regresji Logistycznej uwzględnione jest współwystępowanie słów.

---

## 3. Etapy realizacji i powiązania między nimi

- **Krok 1 – Wczytanie danych i podział kolumn:** Wyodrębnienie kolumny `text` (dane wejściowe), `label` (etykieta klasy 0/1) oraz `message_id` (identyfikator służący do późniejszej analizy).
- **Krok 2 – Budowa reprezentacji cech wyłącznie na zbiorze `train.csv`:**
  - Obliczenie 4 cech strukturalnych na nieprzetworzonym tekście z `train.csv` i wyznaczenie na ich podstawie parametrów skalera.
  - Sprowadzenie tekstu z `train.csv` do małych liter, a następnie utworzenie słownika i obliczenie wag IDF (TF-IDF) wyłącznie na 180 wiadomościach ze zbioru treningowego.
  - Złączenie macierzy TF-IDF ze przeskalowanymi cechami strukturalnymi w jedną macierz treningową $X_{\text{train}}$.
- **Krok 3 – Trenowanie klasyfikatora:** Dopasowanie modelu Regresji Logistycznej (z regularyzacją L2) do macierzy cech $X_{\text{train}}$ oraz wektora etykiet $y_{\text{train}}$.
- **Krok 4 – Zapisanie artefaktów modelu:** Utrwalenie na dysku: (a) wyuczonego słownika i wag IDF ekstraktora TF-IDF, (b) parametrów skalowania 4 cech strukturalnych, (c) wag wytrenowanej Regresji Logistycznej oraz (d) przyjętego progu odcięcia. Elementy te pozwalają odwzorować dowolną nową, nieoznaczoną wiadomość w identycznej przestrzeni cech i dokonać jej klasyfikacji.
- **Krok 5 – Transformacja `validation.csv` i predykcja:** Przetworzenie 60 wiadomości ze zbioru `validation.csv` przy użyciu zapisanego w Kroku 2 słownika TF-IDF oraz skalera (bez ponownego dopasowywania), a następnie obliczenie prawdopodobieństw i przypisanie etykiet modelem z Kroku 3.
- **Krok 6 – Ewaluacja i inspekcja błędów:** Zestawienie predykcji modelu z rzeczywistymi wartościami `label` w zbiorze `validation.csv` oraz identyfikacja błędnie sklasyfikowanych wiadomości na podstawie `message_id`.

---

## 4. Strategia ewaluacji

- **Pełna separacja zbioru walidacyjnego:** Dane z `validation.csv` nie są wykorzystywane ani podczas trenowania wag modelu, ani przy tworzeniu słownika TF-IDF czy obliczaniu parametrów skalowania. Zapobiega to przeciekowi danych (_data leakage_) oraz nadmiernemu dopasowaniu do zbioru testowego.
- **Niewystarczalność samej miary Accuracy:** Ze względu na nierówny rozkład klas w proporcji 2:1 (66,7% ham vs 33,3% spam), naiwny model przypisujący każdej wiadomości klasę ham osiągnąłby 66,7% skuteczności, pozostając całkowicie bezużytecznym.
- **Wykorzystane metryki (przy założeniu, że klasą pozytywną `1` jest spam):**
  - **Macierz pomyłek (Confusion Matrix):** Zestawia dokładne liczebności wszystkich 4 kategorii wyników dla 60 wiadomości walidacyjnych (TP, TN, FP, FN).
  - **Precision (Precyzja = $\frac{TP}{TP + FP}$):** Określa skuteczność w unikaniu fałszywych alarmów (FP — pożądana wiadomość ham zaklasyfikowana jako spam). Jest to kluczowa metryka z perspektywy bezpieczeństwa użytkownika, ponieważ pomyłka FP wiąże się z ryzykiem utraty ważnego maila.
  - **Recall (Czułość = $\frac{TP}{TP + FN}$):** Informuje, jaki odsetek całego faktycznego spamu został poprawnie wykryty, obrazując tym samym skalę przepuszczonego spamu (FN — spam oznaczony jako ham).
  - **F1-score:** Średnia harmoniczna miar Precision i Recall, podsumowująca ogólny kompromis między precyzją a czułością modelu.

---

## 5. Obszary niepewności i potencjalne modyfikacje

- **Obecność wspólnych wątków w `train.csv` i `validation.csv`:** Analiza danych ujawniła 6 powtarzających się tematów korespondencji występujących w obu zbiorach.
  - _Weryfikacja:_ Porównanie skuteczności modelu osobno dla wiadomości należących do wspólnych wątków oraz dla wiadomości spoza nich.
  - _Działanie korygujące:_ Jeśli model będzie osiągał wysokie wyniki wyłącznie na powtarzających się wątkach, zwiększymy siłę regularyzacji L2 oraz odfiltrujemy rzadkie słowa charakterystyczne tylko dla pojedynczych wątków.
- **Dobór progu odcięcia rzadkich słów (`min_df = 1` vs `min_df = 2` lub `3`) i zakresu n-gramów:** Przy zaledwie 60 przykładach spamu w `train.csv` ustawienie `min_df = 1` pozwala zachować rzadkie słowa kluczowe dla spamu, ale niesie ryzyko wprowadzenia szumu (np. literówek czy nazw własnych).
  - _Weryfikacja:_ Porównanie za pomocą walidacji krzyżowej na `train.csv` słowników zbudowanych dla `min_df = 1` oraz `min_df = 2`.
  - _Działanie korygujące:_ W przypadku nadmiernego dopasowania do pojedynczych wyrazów zwiększymy parametr `min_df` do wartości 2 lub 3 i zredukujemy łączny wymiar przestrzeni cech.
- **Faktyczna wartość predykcyjna 4 cech strukturalnych (w tym surowej długości `char_length`):** Mimo że statystycznie wiadomości spamowe są dłuższe, najobszerniejszy pojedynczy mail w `train.csv` (20 076 znaków) należy do klasy ham.
  - _Weryfikacja:_ Przeprowadzenie testu ablacyjnego (porównanie samego TF-IDF z wariantem łączącym TF-IDF i cechy strukturalne).
  - _Działanie korygujące:_ Zastosowanie transformacji logarytmicznej długości `log(1 + char_length)` lub usunięcie cech, które nie wnoszą poprawy jakości predykcji.
- **Kalibracja progu decyzyjnego prawdopodobieństwa (domyślnie `0.50`):**
  - _Weryfikacja:_ Ocena rozkładu błędów FP oraz FN dla różnych wartości progu odcięcia stosując walidację krzyżową na `train.csv`.
  - _Działanie korygujące:_ Jeśli domyślny próg `0.50` wygeneruje fałszywe alarmy ($FP > 0$, czyli trafianie poprawnych maili do spamu), podwyższymy próg decyzyjny (np. do poziomu `0.70`), akceptując nieco niższy Recall w zamian za pełną ochronę pożądanej korespondencji.
