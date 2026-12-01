# Логи запуска оптимизации температурной независимости

## Формула критерия

```text
J_T^(L) = max_T |(l_m(T) - l_m(+20)) / l_m(+20)|
W_pm(T) = W_0 + S * l_m(T)
W_pm_max = max(W_pm(-50), W_pm(+20), W_pm(+50))
Z_B5 = J_T^(L) * W_pm_max → min
```

`Z_B5` имеет размерность м³; `J_T^(L)`, `L_max` и `W_pm_max` сохраняются
отдельно для контроля вкладов относительного отклонения, длины и объёма.

Температуры расчёта: −50 °C, +20 °C и +50 °C.

Ограничение максимального среднебаллистического давления $p_m^{\max} \leq
350$ МПа применяется только при нормальных условиях (+20 °C). Давления при
остальных температурах сохраняются для диагностики. Ограничение дульного давления
при +50 °C остаётся равным 100 МПа.

Для оптимизации `Z_B5` используется сетка `Delta=200...850 кг/м³` с шагом
25 кг/м³ и `omega/q=0.075...0.425` с шагом 0.025, как и для `W_pm`.
На картах критерия основные деления осей составляют 50 кг/м³ для `Delta` и
0.05 для `omega/q`.

`Z_B5_run.log` дополнительно фиксирует формулы объёма, единицы критерия,
диапазоны и шаги сетки, а также диагностические поля `J_T_length`, `L_max_m`,
`W_0_m3`, `W_pm_max_m3` и `W_pm_max_temperature_C`.

## Полный ручной запуск

Полный запуск соответствует обновлённому batch-конвейеру `Z_B5`:

- полный перебор сетки `27x15` для 102 чистых порошков;
- выбор 25 порошков по позициям 4, 8, ..., 100 рейтинга;
- полный precision-перебор пяти лучших чистых составов;
- эволюционный поиск для 60 пар и 200 троек;
- локальное уточнение трёх лучших пар и троек с шагами `Delta=1 кг/м³` и
  `omega/q=0.002`.

Для сохранения полного stdout/stderr используется встроенный параметр
`--terminal-log`. `Tee-Object` не используется, поскольку он превращает
stdout в построчный pipe и нарушает однострочное обновление progressbar.

```powershell
$terminalLog = 'Results\Inverse problem\Z_B5\Other\manual_Z_B5_terminal.log'
New-Item -ItemType Directory -Force -Path (Split-Path $terminalLog) | Out-Null
.\.venv\Scripts\python.exe main.py `
  --mode inverse-z-b5 `
  --workers 16 `
  --seed 17 `
  --screen-top-n 25 `
  --single-fast-limit 102 `
  --fast-pair-limit 300 `
  --fast-triplet-limit 2300 `
  --single-final-top 5 `
  --single-final-stride 17 `
  --pair-powder-stride 4 `
  --pair-final-top 45 `
  --pair-final-stride 17 `
  --triplet-final-top 135 `
  --triplet-final-stride 33 `
  --final-pair-limit 60 `
  --final-triplet-limit 200 `
  --precision-top-per-category 3 `
  --terminal-log $terminalLog
```

Прямой запуск отдельного модуля поддерживает тот же pipeline и параметры,
однако для сохранения progressbar в одну строку рекомендуется запускать
через `main.py`.

## Контрольный запуск

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse-z-b5 `
  --workers 1 `
  --population 4 `
  --generations 1 `
  --screen-top-n 3 `
  --single-fast-limit 3 `
  --fast-pair-limit 3 `
  --fast-triplet-limit 1 `
  --single-final-top 1 `
  --single-final-stride 1 `
  --pair-final-top 1 `
  --pair-final-stride 1 `
  --triplet-final-top 1 `
  --triplet-final-stride 1 `
  --final-pair-limit 1 `
  --final-triplet-limit 1 `
  --precision-top-per-category 1 `
  --no-save
```

## Функциональные сообщения progressbar

```text
→ Z_B5 предварительная оценка 102 чистых порошков
→ Z_B5 эволюционный поиск 20 чистых порошков
→ выбор 25 порошков по позициям 4, 8, ..., 100
→ Z_B5 предварительная оценка 300 пар
→ Z_B5 эволюционный поиск 60 пар
→ Z_B5 предварительная оценка 2300 троек
→ Z_B5 эволюционный поиск 200 троек
→ Z_B5 локальное уточнение трёх чистых составов
→ Z_B5 локальное уточнение трёх пар
→ Z_B5 локальное уточнение трёх троек
→ шесть итоговых карт Z_B5
→ Z_B5 сохранение
```

Пример формата прогресса:

```text
Z_B5 полный перебор сетки чистых составов: [##############--------------] 51/102 (50.0%) ETA 00:42 | Z_B5=0.121147
Z_B5 точный полный перебор пяти чистых составов: [##############--------------] 3/5 (60.0%) ETA 00:42 | Z_B5=0.119812
Z_B5 эволюционный поиск пар: [################------------] 36/60 (60.0%) ETA 01:25 | Z_B5=0.0846317
Z_B5 предварительная оценка троек: [################------------] 1472/2300 (64.0%) ETA 08:40 | Z_B5=0.0839123
Z_B5 локальное уточнение троек: [############################] 3/3 (100.0%) ETA --:-- | Z_B5=0.0837712
Z_B5 итоговые карты: [############################] 6/6 (100.0%) ETA --:--
Z_B5 сохранение: [############################] 1/1 (100.0%) ETA --:--
```

Численные значения `Z_B5` и ETA в примере показывают только формат вывода;
фактические значения появляются после выполнения полного расчёта.

## Расположение результатов

```text
Results/Inverse problem/Z_B5/Tables/final_summary_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/best_Z_B5_maps.csv
Results/Inverse problem/Z_B5/Tables/precision_Z_B5_maps.csv
Results/Inverse problem/Z_B5/Tables/powder_fast_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/powder_full_grid_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/single_full_grid_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/single_fast_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/single_component_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/pair_fast_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/pair_ranking_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/final_pair_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/triplet_fast_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/triplet_ranking_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/final_triplet_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/precision_refinement_results_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/precision_best_results_Z_B5.csv
Results/Inverse problem/Z_B5/Graphs/best_single_component_Z_B5_de_map.png
Results/Inverse problem/Z_B5/Graphs/best_two_component_Z_B5_de_map.png
Results/Inverse problem/Z_B5/Graphs/best_three_component_Z_B5_de_map.png
Results/Inverse problem/Z_B5/Graphs/best_single_component_Z_B5_precision_map.png
Results/Inverse problem/Z_B5/Graphs/best_two_component_Z_B5_precision_map.png
Results/Inverse problem/Z_B5/Graphs/best_three_component_Z_B5_precision_map.png
Results/Inverse problem/Z_B5/Other/Z_B5_summary.json
Results/Inverse problem/Z_B5/Other/Z_B5_metadata.json
Results/Inverse problem/Z_B5/Other/Z_B5_best.json
Results/Inverse problem/Z_B5/Other/Z_B5_run.log
Results/Inverse problem/Z_B5/Other/manual_Z_B5_terminal.log
```

В таблицах сохраняются отдельные значения давления и запаса по давлению для
режимов −50, +20 и +50 °C, а также `J_T_length`, `L_max_m`,
`L_max_temperature_C`, `W_0_m3`, `W_pm_max_m3`,
`W_pm_max_temperature_C` и итоговый `Z_B5`.

Для чистых порохов batch-режим выполняет полный coarse-перебор `27×15` точек,
затем пять лучших составов проходят полный локальный precision-перебор с
шагами `1 кг/м³` и `0,002`. Ветви пар и троек не изменяются.

`Z_B5_run.log` содержит компактную машинную сводку количества результатов
полного перебора одиночных составов и их точного уточнения, времени
функциональных операций, параметров локального уточнения и размера кэша.
В конце файла записываются признаки завершения полного coarse-перебора,
точного перебора пяти singles, эволюционного поиска пар и троек, локального
уточнения, построения карт и сохранения.
Полный stdout/stderr ручного запуска сохраняется через `--terminal-log` в
`manual_Z_B5_terminal.log`. Предыдущий запуск перед обновлением формата
сохранён в `Other/archive/2026-11-25_full_run/`.

Обычные результаты оптимизации по `W_pm` сохраняются отдельно в:

```text
Results/Inverse problem/W_pm/
```
