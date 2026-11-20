# Курсовой проект по внутренней баллистике

Проект предназначен для расчёта прямой задачи внутренней баллистики и
последующей реализации обратной задачи баллистического проектирования.

## Запуск

После установки зависимостей:

```powershell
.\.venv\Scripts\uv.exe sync --frozen
.\.venv\Scripts\python.exe main.py
```

Основная расчётная логика прямой задачи размещается в `direct_problem.py`.
Файл `main.py` используется как точка запуска. Для ручного запуска обратной
задачи по паре порохов:

```powershell
.\.venv\Scripts\python.exe main.py --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --workers 16 `
  --seed 17
```

Для трёхкомпонентного запуска добавляется `--powder-c`:

```powershell
.\.venv\Scripts\python.exe main.py --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --powder-c "4/7 ПТ-3 фл" `
  --workers 16 `
  --seed 17
```

В трёхкомпонентном DE оптимизируются две независимые массовые доли, а третья
вычисляется как `1 - alpha_1 - alpha_2`. На итоговых картах показываются
массовые проценты компонентов.

Диапазоны обратной задачи явно заданы в начале `inverse_optimizer.py`:

- `Delta = 200..850 кг/м^3`, шаг `25 кг/м^3`;
- `omega/q = 0.15..0.50`, шаг `0.025`;
- `alpha = 0..1`, финальный шаг `0.002`;
- `T0 = 293.15` и `323.15 К`.

Алгоритм оптимизации — `DE/rand/1/bin`, локальное уточнение выполняется
координатным поиском Хука—Дживса. Результаты обычной задачи сохраняются в
`Results/Inverse problem/W_pm/`.

Для ускоренного пакетного перебора сначала ранжируются чистые пороха, затем
для ограниченного числа пар запускаются быстрый и финальный DE-этапы:

```powershell
\.venv\Scripts\python.exe main.py --mode inverse --all-pairs `
  --workers 16 `
  --screen-top-n 25 `
  --fast-pair-limit 50 `
  --final-pair-limit 10
```

Ограниченный список пар можно передать через `--pair-file`; формат строки —
`порох_A,порох_B`. Для всех этапов пакетного запуска используется единый пул
процессов и общий кэш.

Для полного ограниченного batch по всем категориям составов используется:

```powershell
.\.venv\Scripts\python.exe main.py --mode inverse --all-compositions `
  --workers 16 `
  --screen-top-n 25 `
  --fast-pair-limit 50 `
  --fast-triplet-limit 50 `
  --final-pair-limit 10 `
  --final-triplet-limit 10 `
  --verify-best
```

Этот режим уточняет 25 чистых порохов на полной сетке, запускает Fast DE для
50 пар и 50 троек, а затем Final DE для 10 лучших пар и 10 лучших троек.
Сохраняются лучшие одно-, двух- и трёхкомпонентные решения. В конце в консоль
выводится финальная сводная таблица, которая также сохраняется в
`Results/Inverse problem/W_pm/Tables/final_summary.csv`.

В финальной сводке также выводятся `v_mz`, `l_m` и `p_m_max` для режимов
`−50 °C`, `+20 °C` и `+50 °C`, а `eta_e` и основной расчёт `W_pm` — для
`+20 °C`. Ограничение `p_m_max <= 350 МПа` проверяется для всех трёх
температур.

Для отдельной оптимизации температурной независимости используется модуль
`inverse_optimizer_Z_B5.py` и режим `inverse-z-b5`:

```powershell
.\.venv\Scripts\python.exe main.py --mode inverse-z-b5 `
  --workers 16 `
  --screen-top-n 25 `
  --fast-pair-limit 50 `
  --fast-triplet-limit 50 `
  --final-pair-limit 10 `
  --final-triplet-limit 10
```

Критерий `Z_B5 = (l_m_minus50 - l_m_plus50) / l_m_plus20`, минимизируется
`|Z_B5|`. Результаты этого режима сохраняются отдельно в
`Results/Inverse problem/Z_B5/`.

В пакетном режиме в терминале отображается прогресс screening, Fast DE,
финального DE и построения карт с оценкой оставшегося времени.

Для лучшей двухкомпонентной смеси дополнительно сохраняются три карты
динамики `W_pm(Delta, omega/q)`:
`mixture_progression_initial.png`,
`mixture_progression_intermediate.png` и
`mixture_progression_final.png`, а также их объединённый вариант
`mixture_progression.png`.

Для трёхкомпонентного запуска сохраняются итоговые карты:

```text
best_single_component_map.png
best_two_component_map.png
best_three_component_map.png
```
