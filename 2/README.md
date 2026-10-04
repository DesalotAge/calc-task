# 2. Ядерная оценка плотности (KDE)

`KDE(x)` из [kde.py](kde.py) строит гладкую оценку плотности по выборке с помощью гауссовских ядер. Параметр `bw_method` управляет сглаживанием: меньшее значение показывает больше деталей.

Запуск **из корня проекта** через [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv sync --locked
uv run example 2
uv run test 2
```

В `sample.txt` — 272 длительности извержений Old Faithful в минутах ([источник](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/faithful.html)).

Пример сохраняет `2/kde.png`: сравнение автоматического сглаживания и `bw_method=0.15`. Видны две группы извержений — около **2 и 4.4 минуты**.

Для своих данных замените числа в `sample.txt`. Нужны хотя бы два конечных значения, не все одинаковые.
