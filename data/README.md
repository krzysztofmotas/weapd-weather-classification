# Dane

Zbiór WEAPD (6877 zdjęć, 11 klas) nie jest przechowywany w repozytorium.

- Źródło: Xiao, Haixia, 2021, "Weather phenomenon database (WEAPD)", Harvard Dataverse, V1, https://doi.org/10.7910/DVN/M8JQCR
- Licencja: CC0 1.0
- Publikacja: Xiao H. i in., "Classification of Weather Phenomenon From Images by Using Deep Convolutional Neural Network", Earth and Space Science, 2021, 8(5), https://doi.org/10.1029/2020EA001604

Po pobraniu archiwum rozpakuj je tak, żeby foldery klas leżały bezpośrednio w `data/weapd/`, np. `data/weapd/dew/2208.jpg`.

Podział train/val/test jest zapisany w `splits/split.csv`. Można go odtworzyć poleceniem `python src/split.py`.
