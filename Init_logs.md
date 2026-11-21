# Логи и команды запуска обратной оптимизации

Файл `inverse_optimizer.py` запускается через CLI-точку `main.py` с ключом
`--mode inverse`. Команды ниже предназначены для PowerShell из корня проекта.

## 1. Полный запуск одной пары

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --workers 16 `
  --seed 17 `
  --verify-best
```

Для одновременного сохранения вывода терминала в текстовый лог:

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --workers 16 `
  --seed 17 `
  --verify-best 2>&1 | Tee-Object -FilePath 'Results\Inverse problem\terminal_single.log'
```

## 2. Запуск трёхкомпонентной оптимизации

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --powder-c "4/7 ПТ-3 фл" `
  --workers 16 `
  --seed 17 `
  --verify-best
```

Вектор состава содержит две независимые массовые доли, третья доля равна
`1 - alpha_1 - alpha_2`. В консоли отдельно выводятся лучшие точки для
одного, двух и трёх активных компонентов.

Основные файлы трёхкомпонентного запуска:

```text
Results/Inverse problem/W_pm/Graphs/best_single_component_map.png
Results/Inverse problem/W_pm/Graphs/best_two_component_map.png
Results/Inverse problem/W_pm/Graphs/best_three_component_map.png
Results/Inverse problem/W_pm/Tables/best_composition_maps.csv
Results/Inverse problem/W_pm/Other/best_composition_solutions.json
Results/Inverse problem/W_pm/Other/triplet_summary.json
```

В заголовке каждой карты указываются марки компонентов и их массовые доли в
процентах. Серые границы точек обозначают недопустимые расчётные точки, если
для соответствующей категории не удалось найти допустимое решение.

Ожидаемые основные строки вывода:

Текущая точная сетка: `Delta=200..850` с шагом `25 кг/м³`,
`omega/q=0.075..0.425` с шагом `0.025`, массовые доли — с шагом `0.002`.

```text
Сценарий: обратная задача DE/rand/1/bin
DE: population=16, generations=40, workers=16
Останов: stall или generations_max
Оценок: <число>; время: <секунды> с
Лучший кандидат: Delta=<...>, omega/q=<...>, alpha=<...>, feasible=<...>
Лучшая допустимая или расчётная двухкомпонентная точка: alpha=<...>, W_pm=<...> м^3
```

Контрольный запуск пары `17/7` и `22/1 тр` с параметрами по умолчанию дал:

```text
Сценарий: обратная задача DE/rand/1/bin
DE: population=16, generations=40, workers=16
Останов: stall
Оценок: 293; время: около 17 с
Лучший кандидат: Delta=550, omega/q=0.2, alpha=0, feasible=True
W_pm: 0.086252404 м^3
```

В этом запуске глобальный оптимум оказался однокомпонентным. Если допустимой
внутренней смеси нет, программа всё равно сохраняет лучшую расчётную
двухкомпонентную точку с пометкой `best_two_component_infeasible`; она служит
только для иллюстративной карты и не заменяет допустимое решение.

Во время запуска пакетного режима консоль обновляет прогресс по этапам:

```text
Screening порохов: [##############--------------] 51/102 (50.0%) ETA 00:42 | W_pm=0.121147
Fast DE по парам: [################------------] 32/50 (64.0%) ETA 02:10 | W_pm=0.0862705
Финальный DE: [######----------------------] 3/10 (30.0%) ETA 04:25 | W_pm=0.106732
Карты смеси: [############################] 3/3 (100.0%) ETA --:--
Сохранение результатов: [############################] 1/1 (100.0%) ETA --:--
```

Прогресс обновляется главным процессом по мере завершения задач. Рабочие
процессы не печатают свои сообщения непосредственно в терминал, поэтому строки
не перемешиваются.

## 3. Быстрый проверочный запуск одной пары

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --workers 16 `
  --population 4 `
  --generations 1 `
  --no-save
```

Этот режим предназначен только для проверки запуска и не заменяет финальный
расчёт.

## 4. Пакетный запуск всех пар

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --all-pairs `
  --workers 16 `
  --screen-top-n 25 `
  --fast-pair-limit 50 `
  --final-pair-limit 10 `
  --verify-best
```

В этом режиме выполняются:

1. screening чистых порохов;
2. fast DE для не более чем 50 пар;
3. точный DE для не более чем 10 лучших пар;
4. построение карт динамики лучшей двухкомпонентной смеси.

## 5. Полный batch для одиночных составов, пар и троек

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --all-compositions `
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
  --final-triplet-limit 10 `
  --verify-best
```

Этапы полного batch:

```text
screening 102 порохов
→ Fast DE: 10 чистых составов
→ screening: 300 уникальных пар
→ Fast DE: 40 лучших + 10 случайных пар
→ Final DE: 10 пар
→ screening: 2300 уникальных троек
→ Fast DE: 80 лучших + 20 случайных троек
→ Final DE: 10 троек
→ три итоговые карты
→ финальная сводная таблица в консоли и `Tables/final_summary.csv`

Финальная таблица содержит для каждой категории состава:

```text
v_mz(-50/+20/+50), l_m(-50/+20/+50),
p_m_max(-50/+20/+50), eta_e(+20), W_pm
```

Ограничение $p_m^{\max} \leq 350$ МПа проверяется для каждого расчёта при
−50, +20 и +50 °C. Дульное давление дополнительно ограничивается при
+50 °C значением 100 МПа.

В `final_summary.csv` давления сохраняются с тремя знаками после запятой,
`W_pm` и `score` — с шестью, остальные численные показатели — с двумя.

Для проверки можно временно уменьшить лимиты, например:

```powershell
--screen-top-n 3 --single-fast-limit 1 --fast-pair-limit 1 --fast-triplet-limit 1 `
--final-pair-limit 1 --final-triplet-limit 1 --population 4 --generations 1
```

## 6. Запуск по файлу пар

Пример `pairs.txt`:

```text
17/7,22/1 тр
22/1 тр,4/7 ПТ-3 фл
```

Запуск:

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --pair-file pairs.txt `
  --workers 16 `
  --screen-top-n 25 `
  --fast-pair-limit 50 `
  --final-pair-limit 10
```

## 7. Сохраняемые результаты

Для одиночного запуска:

```text
Results/Inverse problem/W_pm/Graphs/convergence.png
Results/Inverse problem/W_pm/Graphs/feasible_solutions.png
Results/Inverse problem/W_pm/Graphs/mixture_progression.png
Results/Inverse problem/W_pm/Graphs/mixture_progression_initial.png
Results/Inverse problem/W_pm/Graphs/mixture_progression_intermediate.png
Results/Inverse problem/W_pm/Graphs/mixture_progression_final.png
Results/Inverse problem/W_pm/Graphs/best_two_component_criterion_map.png
Results/Inverse problem/W_pm/Graphs/best_single_component_map.png
Results/Inverse problem/W_pm/Graphs/best_two_component_map.png
Results/Inverse problem/W_pm/Tables/best_composition_maps.csv
Results/Inverse problem/W_pm/Other/best_composition_solutions.json
Results/Inverse problem/W_pm/Tables/mixture_progression.csv
Results/Inverse problem/W_pm/Other/best_two_component_solution.json
Results/Inverse problem/W_pm/Other/inverse_run.log
```

Для пакетного запуска дополнительно сохраняются:

```text
Results/Inverse problem/W_pm/Tables/powder_screening.csv
Results/Inverse problem/W_pm/Tables/fast_pair_results.csv
Results/Inverse problem/W_pm/Tables/final_pair_results.csv
Results/Inverse problem/W_pm/Other/pairwise_summary.json
Results/Inverse problem/W_pm/Other/pairwise_run.log
```

Для `--all-compositions` дополнительно сохраняются:

```text
Results/Inverse problem/W_pm/Tables/single_component_results.csv
Results/Inverse problem/W_pm/Tables/pair_screening.csv
Results/Inverse problem/W_pm/Tables/fast_triplet_results.csv
Results/Inverse problem/W_pm/Tables/final_triplet_results.csv
Results/Inverse problem/W_pm/Tables/triplet_screening.csv
Results/Inverse problem/W_pm/Tables/final_summary.csv
Results/Inverse problem/W_pm/Tables/best_composition_maps.csv
Results/Inverse problem/W_pm/Other/all_compositions_summary.json
Results/Inverse problem/W_pm/Other/all_compositions_metadata.json
Results/Inverse problem/W_pm/Other/all_compositions_run.log
```

Если глобальный оптимум является чистым порохом, в
`best_two_component_solution.json` сохраняется лучший допустимый состав с
двумя положительными долями. Если допустимой внутренней точки нет, сохраняется
лучшая расчётная внутренняя точка с пометкой
`best_two_component_infeasible`; она используется только для иллюстративной
карты двухкомпонентной смеси. Если даже расчётная точка отсутствует, файл
содержит статус `not_found` и пояснение.

Оптимизация по критерию температурной независимости запускается отдельно.
Команды и ожидаемые этапы описаны в `Init_logs_Z_B5.md`; её результаты
сохраняются в `Results/Inverse problem/Z_B5/`.
