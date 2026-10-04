# 1. Эмпирическая функция распределения и квантили

`ECDF(x, p)` из [ecdf.py](ecdf.py) строит график доли наблюдений, не превышающих заданное значение, и возвращает квантиль уровня `p`. Квантили берутся из самой выборки, без интерполяции.

Запуск **из корня проекта** через [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv sync --locked
uv run example 1
uv run test 1
```

В `sample.txt` — 272 времени ожидания следующего извержения Old Faithful в минутах ([источник](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/faithful.html)).

Пример сохраняет `1/ecdf.png` и выводит квантили 10%, 50% и 90%: **51, 76 и 86 минут**.

Для своих данных замените числа в `sample.txt`; уровни квантилей задаются в `example.py` переменной `probabilities`.
