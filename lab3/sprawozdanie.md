# Link do repozytorium

[Filip-Guminski/Teoria_decyzji_statystycznych](https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/tree/main)

> **Środowisko:** Antigravity · Gemini 4 Neon · Medium

---

## 1. Delegacja

Do wykonania pracy zostały wykonane dwie różne próby.

Pierwsza nie zawierała jeden szczegółowj wiadomości delegującej. Infmowała o sposobie wykonania pracy odnocząc się do planu oraz zawerała pytanie o potrzebne doprezycowania. Po odpowiedzi agenta o braki, zostały one wspólnie wybrane po analizie zalet i wad. Po doprezycowaniu od razu agent przeszedł do implementacji.

W drugim podejściu uwzględniajac już poczynione wcześniej doprezycowania napisano wiadomość doprecyzowującą:

> _"Zaimplementuj projekt opisany w pliku plan.md, oraz wcześniej wykonanych uszczegółowień do implementacji. Rezulatatem ma być działający model wykyrwający spam oraz ham, oraz wyniki testów modelu na plikach validacyjnych, zgodnie z ustalonymi miarami. Pracę podziel na etapy, które wyżej zostały opisane. Przy każdym etapie pracy zwracaj krótkie podsumowanie co zostało wykonane. W przypadku pojawienia się problemu, błędu lub nieścisłości pytaj o nią zanim przejdziesz do dalszej pracy. Edytuj również plan na podstawie naszej rozmowy i doszczegółowień które wykonaliśmy. Po wykonaniu sprawdź implementację pod względem składni, stylistyki kodu oraz poprwności rozwiązania. Na podstawie wyników miar określ czy model działa poprawnie."_

---

## 2. Uzasadnienie organizacji pracy

Praca z wcześniejszym skonsultowaniem z agentem została podzielona na 5 prostych etapów. Feedback miał zawierać wyniki testów z różnymi konfiguracjami, aby można było wybrać optymalne decyzje dotyczące uczenia się modelu. Projekt nie jest obszerny, więc odwołanie się do wcześniej skrupulatnie utworzonego planu, przy jednym zleceniu było wystarczajce, jako delegacja pracy.

---

## 3. Wykorzystanie feedbacku w trakcie pracy

Przy analizie pracy wyszły pewne niepewności, które trzeba było przetestować, aby upewnić się jakie będzie wyjście optymalne. Takimi niepewnosciami były między innymi jaką wartość powinna mieć `min_df`, jaki powinien być ustalon próg, czy wykluczenie pojedyńczych bardzo długich wiadomości wpłynie pozytywnie na model. Na podstawie miar takich jak precyzja, `TP`, `FP`, `FN`, `Recall`, `F1` dla różnych konfiguracji wybrana została optymalna.

---

## 4. Rezultat i ograniczenia

### Wygenerowane pliki i artefakty

- **Projekt i dokumentacja:** `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/README.md`, `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/plan.md`, `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/requirements.txt`
- **Zapisane artefakty modelu:** `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/artifacts/model_pipeline.joblib`, `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/artifacts/metadata.json`
- **Wyniki:** `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/results/predictions.csv`, `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/results/metrics.json`, `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/results/errors.csv`, `https://github.com/Filip-Guminski/Teoria_decyzji_statystycznych/blob/main/lab3/results/experiments_cv.json`

### Wyniki ewaluacji (`validation.csv` — próg `0.50`, 60 wiadomości)

| Miara / Macierz pomyłek    | Wartość  |
| :------------------------- | :------: |
| **TP** _(True Positives)_  |   `19`   |
| **TN** _(True Negatives)_  |   `40`   |
| **FP** _(False Positives)_ |   `0`    |
| **FN** _(False Negatives)_ |   `1`    |
| **Precision**              | `1.0000` |
| **Recall**                 | `0.9500` |
| **F1-score**               | `0.9744` |

> Wszystkie **11 testów `pytest`** przeszło pomyślnie, w tym sprawdzenie ponownego wczytania modelu bez powtarzania uczenia oraz weryfikacja sum **SHA-256** oryginalnych danych.

### Odstępstwa i ograniczenia

- **Odstępstwa od planu:** niewielkie, polegające na dodaniu kilku sprawdzających konfigruracji uczenia modelu
- **Ograniczenia:** mały zbiór uczący, jeden błąd `FN` dla wiadomości w języku francuskim
