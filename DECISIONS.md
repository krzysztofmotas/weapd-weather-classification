# Dziennik decyzji

Wymagane minimum: 8 wpisów. Nowe wpisy na końcu pliku.

## Szablon

### RRRR-MM-DD: tytuł

- **Decyzja:**
- **Rozważone alternatywy:**
- **Uzasadnienie:**
- **Eksperyment:** `run_id` z `experiments/log.csv`

## Wpisy

### 2026-12-30: usunięcie tylko identycznych plików

- **Decyzja:** z identycznych plików (SHA-256) zostaje jeden, a zdjęcia tylko podobne zostają w zbiorze. Jedyne zdjęcie z dwiema różnymi etykietami jest usunięte w całości.
- **Rozważone alternatywy:** pozostawienie wszystkich plików; usunięcie także zdjęć podobnych według dHash.
- **Uzasadnienie:** kopie nic nie wnoszą, a mogą spowodować wyciek do testu. Kasowanie według dHash usunęłoby też różne zdjęcia, bo gładkie kadry (mgła, burza piaskowa) mają podobne hashe.
- **Eksperyment:** `notebooks/01_eda.ipynb`, sekcja 4

### 2026-12-30: podział grupowy 70/15/15

- **Decyzja:** podobne zdjęcia (dHash do 25) trafiają razem do jednej części. Proporcje klas są zachowane, ziarno 42, lista plików w `splits/split.csv`.
- **Rozważone alternatywy:** zwykły podział losowy; podział 8:1:1; inny próg podobieństwa.
- **Uzasadnienie:** podział losowy rozdzieliłby kopie między train i test i zawyżył wynik. Przy 8:1:1 najmniejsza klasa `rainbow` miałaby w teście ok. 23 zdjęcia zamiast 36. Do odległości 25 trafiały się jeszcze prawdziwe kopie, wyżej głównie różne zdjęcia.
- **Eksperyment:** `notebooks/01_eda.ipynb`, sekcja 4, oraz `src/split.py`
