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

## Полный запуск

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse-z-b5 `
  --workers 16 `
  --screen-top-n 25 `
  --single-fast-limit 10 `
  --fast-pair-limit 50 `
  --fast-triplet-limit 100 `
  --pair-screen-ranked-limit 40 `
  --pair-screen-random-limit 10 `
  --triplet-screen-ranked-limit 80 `
  --triplet-screen-random-limit 20 `
  --final-pair-limit 10 `
  --final-triplet-limit 10
```

Прямой запуск отдельного модуля:

```powershell
.\.venv\Scripts\python.exe inverse_optimizer_Z_B5.py `
  --workers 16 `
  --screen-top-n 25 `
  --single-fast-limit 10 `
  --fast-pair-limit 50 `
  --fast-triplet-limit 100 `
  --pair-screen-ranked-limit 40 `
  --pair-screen-random-limit 10 `
  --triplet-screen-ranked-limit 80 `
  --triplet-screen-random-limit 20 `
  --final-pair-limit 10 `
  --final-triplet-limit 10
```

## Контрольный запуск

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse-z-b5 `
  --workers 1 `
  --population 4 `
  --generations 1 `
  --screen-top-n 3 `
  --single-fast-limit 1 `
  --fast-pair-limit 1 `
  --fast-triplet-limit 1 `
  --final-pair-limit 1 `
  --final-triplet-limit 1 `
  --no-save
```

## Этапы progressbar

```text
Z_B5 screening порохов
→ Z_B5 Fast DE по 10 чистым составам
→ Z_B5 screening 300 пар
→ Z_B5 Fast DE по 40 ranked + 10 random парам
→ Z_B5 Final DE по 10 парам
→ Z_B5 screening 2300 троек
→ Z_B5 Fast DE по 80 ranked + 20 random тройкам
→ Z_B5 Final DE по 10 тройкам
→ Z_B5 итоговые карты
→ Z_B5 сохранение
```

## Расположение результатов

```text
Results/Inverse problem/Z_B5/Tables/final_summary_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/best_Z_B5_maps.csv
Results/Inverse problem/Z_B5/Tables/pair_screening_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/triplet_screening_Z_B5.csv
Results/Inverse problem/Z_B5/Graphs/best_single_component_Z_B5_map.png
Results/Inverse problem/Z_B5/Graphs/best_two_component_Z_B5_map.png
Results/Inverse problem/Z_B5/Graphs/best_three_component_Z_B5_map.png
Results/Inverse problem/Z_B5/Other/Z_B5_summary.json
Results/Inverse problem/Z_B5/Other/Z_B5_run.log
```

В таблицах сохраняются отдельные значения давления и запаса по давлению для
режимов −50, +20 и +50 °C, а также `J_T_length`, `L_max_m`,
`L_max_temperature_C`, `W_0_m3`, `W_pm_max_m3`,
`W_pm_max_temperature_C` и итоговый `Z_B5`.

Обычные результаты оптимизации по `W_pm` сохраняются отдельно в:

```text
Results/Inverse problem/W_pm/
```
