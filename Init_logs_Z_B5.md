# Логи запуска оптимизации по критерию Z_B5

## Формула критерия

```text
Z_B5 = (l_m_minus50 - l_m_plus50) / l_m_plus20
Оптимизируется |Z_B5| → min
```

Температуры расчёта: −50 °C, +20 °C и +50 °C.

Ограничение максимального среднебаллистического давления $p_m^{\max} \leq
350$ МПа проверяется отдельно для всех трёх температур. Ограничение
дульного давления при +50 °C остаётся равным 100 МПа.

## Полный запуск

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse-z-b5 `
  --workers 16 `
  --screen-top-n 25 `
  --fast-pair-limit 50 `
  --fast-triplet-limit 50 `
  --final-pair-limit 10 `
  --final-triplet-limit 10
```

Прямой запуск отдельного модуля:

```powershell
.\.venv\Scripts\python.exe inverse_optimizer_Z_B5.py `
  --workers 16 `
  --screen-top-n 25 `
  --fast-pair-limit 50 `
  --fast-triplet-limit 50 `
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
  --fast-pair-limit 1 `
  --fast-triplet-limit 1 `
  --final-pair-limit 1 `
  --final-triplet-limit 1 `
  --no-save
```

## Этапы progressbar

```text
Z_B5 screening порохов
→ Z_B5 уточнение одиночных составов
→ Z_B5 Fast DE по парам
→ Z_B5 Fast DE по тройкам
→ Z_B5 Final DE по парам
→ Z_B5 Final DE по тройкам
→ Z_B5 итоговые карты
→ Z_B5 сохранение
```

## Расположение результатов

```text
Results/Inverse problem/Z_B5/Tables/final_summary_Z_B5.csv
Results/Inverse problem/Z_B5/Tables/best_Z_B5_maps.csv
Results/Inverse problem/Z_B5/Graphs/best_single_component_Z_B5_map.png
Results/Inverse problem/Z_B5/Graphs/best_two_component_Z_B5_map.png
Results/Inverse problem/Z_B5/Graphs/best_three_component_Z_B5_map.png
Results/Inverse problem/Z_B5/Other/Z_B5_summary.json
Results/Inverse problem/Z_B5/Other/Z_B5_run.log
```

В таблицах сохраняются отдельные значения давления и запаса по давлению для
режимов −50, +20 и +50 °C.

Обычные результаты оптимизации по `W_pm` сохраняются отдельно в:

```text
Results/Inverse problem/W_pm/
```
