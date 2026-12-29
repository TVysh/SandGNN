# SandGNN
Графовая нейросеть учится повторять движение песка из физического симулятора.

- `collapse/` — обрушение столбика, `obstacle/` — песок и шар, `report/` — исходники доклада (XeLaTeX).
- `sim.c` — симулятор, `gnn.py` — граф и сеть, `train.py` — обучение, `evaluate.py` — метрики и кадры анимации.
- `*.pt` — уже обученные модели.

## Запуск (Ubuntu)
```bash
pip install torch numpy matplotlib
cd collapse
gcc -O3 -march=native -ffast-math -o sim sim.c -lm
python3 ../make_data.py      # 48 сцен
python3 evaluate.py          # проверить готовые модели, кадры появятся в fr/
```
Обучить заново: `python3 train.py 0 26 clean2.pt` (шум, минуты, файл). С шумом: `python3 train.py 0.3 26 noise2.pt`.
В `obstacle/` файлы моделей называются `clean.pt` и `noise.pt`, шум во второй 0.1.

Модели в `collapse/` обучались в два захода (18 + 8 минут): между ними исправлена ошибка, из-за которой зерно попадало в соседи самому себе. При обучении с нуля числа могут немного отличаться.

Метод: Sanchez-Gonzalez et al., Learning to Simulate Complex Physics with Graph Networks, ICML 2020.
