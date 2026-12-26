# Klasyfikacja zjawisk pogodowych (WEAPD)

Projekt z przedmiotu AiPO, kategoria A (klasyfikacja obrazów), zbiór A11.

Cel: rozpoznawanie 11 klas zjawisk pogodowych na zdjęciach. Pipeline: transfer learning w PyTorch, eksport do ONNX, kwantyzacja INT8, API w Dockerze.

Metryki: macro-F1 (główna), accuracy.

## Status

- [ ] Pobranie danych i ustalenie licencji
- [ ] EDA i podział train/val/test ze stałym ziarnem
- [ ] Baseline bez uczenia głębokiego
- [ ] Transfer learning: zamrożony backbone vs fine-tuning
- [ ] Próg `unknown` dobrany na val, macierz pomyłek
- [ ] Analiza błędów: 10 najgorszych przykładów z testu
- [ ] Eksport do ONNX i test zgodności na całym zbiorze testowym
- [ ] Kwantyzacja INT8: statyczna i dynamiczna
- [ ] Benchmark CPU: PyTorch, ONNX FP32, ONNX INT8
- [ ] API: `POST /predict`, `GET /health`, `GET /model-info`
- [ ] Docker: `docker compose up`
- [ ] Testy pytest
- [ ] Raport 6-10 stron

## Struktura

| Katalog | Zawartość |
| --- | --- |
| `data/` | zbiór danych (poza repozytorium) |
| `notebooks/` | EDA i trening na Kaggle/Colab |
| `src/` | trening, eksport, kwantyzacja, benchmark |
| `api/` | serwis inferencyjny |
| `tests/` | testy i przykładowe wejścia |
| `models/` | wagi PyTorch i modele ONNX |
| `experiments/` | log uruchomień |
| `reports/` | raport, wykresy, prezentacje |

## Uruchomienie

Instrukcja powstanie razem z API.
