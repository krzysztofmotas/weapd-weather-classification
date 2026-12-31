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

### 2026-12-31: fine-tuning całej sieci zamiast zamrożonego backbone

- **Decyzja:** ResNet18 z wagami ImageNet uczony w całości, learning rate 1e-4 dla backbone i 1e-3 dla nowej warstwy.
- **Rozważone alternatywy:** uczenie tylko nowej warstwy przy zamrożonym backbone.
- **Uzasadnienie:** macro-F1 na val 0,921 wobec 0,888. Najwięcej zyskały `snow` (0,761 do 0,847) i `rain` (0,839 do 0,920). Kosztem jest przeuczenie: na train macro-F1 sięga 0,996.
- **Eksperyment:** `resnet18_frozen_s42_1231-140602`, `resnet18_finetune_s42_1231-140825`

### 2026-12-31: mocniejsza augmentacja przeciw przeuczeniu

- **Decyzja:** mniejsze losowe wycinki, silniejsza zmiana jasności i kontrastu oraz losowe zasłanianie fragmentu, bez zmiany odcienia.
- **Rozważone alternatywy:** label smoothing 0,1; label smoothing razem z augmentacją; SGD ze StepLR.
- **Uzasadnienie:** augmentacja poprawiła macro-F1 na val na obu ziarnach: 0,921 do 0,935 (ziarno 42) i 0,925 do 0,931 (ziarno 43). Pozostałe warianty miały na ziarnie 42 od 0,921 do 0,930. Odcień zostaje bez zmian, bo odróżnia `sandstorm` od `fogsmog`.
- **Eksperyment:** `resnet18_finetune_s42_1231-141626`, `resnet18_finetune_s43_1231-142853`
