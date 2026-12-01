# Логи и команды запуска обратной оптимизации

Файл `inverse_optimizer.py` запускается через CLI-точку `main.py` с ключом
`--mode inverse`. Команды ниже предназначены для PowerShell из корня проекта.

## 0. Физические режимы и каталоги результатов

В обратных задачах `W_pm` и `Z_B5` теперь используется инженерная физическая
конфигурация:

```text
calculation_mode=inverse_engineering
p_0a=101325.0 Па
shock_wave=True
k_air=1.4
c_0a=340.0 м/с
heat_enabled=True
heat_barrel=True
heat_Pr=0.74
heat_mu_0=0.175e-4 Па·с
heat_T_cs=628.0 К
heat_T_0s=273.0 К
heat_c_b=500.0 Дж/(кг·К)
heat_rho_b=7900.0 кг/м³
heat_lambda_b=40.0 Вт/(м·К)
heat_lambda_g=0.2218 Вт/(м·К)
heat_F_0=auto:4*W_0/d
heat_T_w0=auto:T_0
```

Параметры сохраняются в машинных логах и JSON-метаданных каждого ручного
запуска. Поэтому перед сравнением результатов необходимо проверить строки
`calculation_mode`, `p_0a`, `shock_wave`, `heat_enabled` и `heat_barrel`.

Методическая валидация прямой задачи остаётся отдельным режимом и не изменена:

```text
heat.enabled=False
heat.heat_barrel=False
windage.shock_wave=False
windage.p_0a=0 Па
```

Старые результаты в каталогах `Results/Inverse problem/W_pm` и
`Results/Inverse problem/Z_B5` относятся к прежней модели без теплообмена и
противодавления. Для нового ручного запуска рекомендуется использовать
отдельный каталог, например:

```text
Results/Inverse problem/W_pm/Physical model
Results/Inverse problem/Z_B5/Physical model
```

Для `W_pm` это задаётся ключом `--output-root`. Если ключ не указан, программа
записывает результаты в стандартный каталог и может перезаписать старые файлы.

## 1. Полный запуск одной пары

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --workers 16 `
  --seed 17 `
  --output-root 'Results\Inverse problem\W_pm\Physical model' `
  --verify-best
```

Для одновременного сохранения вывода терминала в текстовый лог:

```powershell
$terminalLog = 'Results\Inverse problem\W_pm\Physical model\Other\terminal_single.log'
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --workers 16 `
  --seed 17 `
  --output-root 'Results\Inverse problem\W_pm\Physical model' `
  --verify-best `
  --terminal-log $terminalLog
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
  --output-root 'Results\Inverse problem\W_pm\Physical model' `
  --verify-best
```

Вектор состава содержит две независимые массовые доли, третья доля равна
`1 - alpha_1 - alpha_2`. В консоли отдельно выводятся лучшие точки для
одного, двух и трёх активных компонентов.

Основные файлы трёхкомпонентного запуска:

В этом разделе пути указаны относительно корня запуска. Для команд выше корень
результатов — `Results/Inverse problem/W_pm/Physical model`.

```text
Results/Inverse problem/W_pm/Physical model/Graphs/best_single_component_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_two_component_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_three_component_map.png
Results/Inverse problem/W_pm/Physical model/Tables/best_composition_maps.csv
Results/Inverse problem/W_pm/Physical model/Other/best_composition_solutions.json
Results/Inverse problem/W_pm/Physical model/Other/triplet_summary.json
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

Ранее сохранённый контрольный запуск пары `17/7` и `22/1 тр` относится к старой
модели без теплообмена и противодавления. Его численные значения:

```text
Сценарий: обратная задача DE/rand/1/bin
DE: population=16, generations=40, workers=16
Останов: stall
Оценок: 293; время: около 17 с
Лучший кандидат: Delta=550, omega/q=0.2, alpha=0, feasible=True
W_pm: 0.086252404 м^3
```

Эти значения не являются результатом новой инженерной постановки и не должны
использоваться как ожидаемый результат после ручного пересчёта.

В этом запуске глобальный оптимум оказался однокомпонентным. Если допустимой
внутренней смеси нет, программа всё равно сохраняет лучшую расчётную
двухкомпонентную точку с пометкой `best_two_component_infeasible`; она служит
только для иллюстративной карты и не заменяет допустимое решение.

Во время запуска пакетного режима консоль обновляет прогресс по этапам:

```text
Fast DE по чистым порошкам: [##############--------------] 51/102 (50.0%) ETA 00:42 | W_pm=0.121147
Подробная DE по чистым порошкам: [################------------] 10/20 (50.0%) ETA 00:18 | W_pm=0.106732
Fast DE по парам: [################------------] 192/300 (64.0%) ETA 02:10 | W_pm=0.0862705
Подробная DE по парам: [##############--------------] 36/60 (60.0%) ETA 01:25 | W_pm=0.0862524
Fast DE по тройкам: [################------------] 1472/2300 (64.0%) ETA 08:40 | W_pm=0.0849123
Подробная DE по тройкам: [##############--------------] 120/200 (60.0%) ETA 05:10 | W_pm=0.0837712
Точное уточнение чистых порошков: [############################] 3/3 (100.0%) ETA --:-- | W_pm=0.0862524
Точное уточнение пар: [############################] 3/3 (100.0%) ETA --:-- | W_pm=0.0846317
Точное уточнение троек: [############################] 3/3 (100.0%) ETA --:-- | W_pm=0.0837712
Итоговые карты состава: [############################] 6/6 (100.0%) ETA --:--
Сохранение результатов: [############################] 1/1 (100.0%) ETA --:--
```

Числа `W_pm`, ETA и времени в этом фрагменте являются примером формата
вывода. Фактические значения появляются только после выполнения полного
расчёта.

Прогресс обновляется главным процессом по мере завершения задач. Рабочие
процессы не печатают свои сообщения непосредственно в терминал, поэтому строки
не перемешиваются. В обычном интерактивном терминале progressbar
перерисовывает одну строку через `\r`. Для одновременного сохранения вывода
используется параметр `--terminal-log`, который дублирует stdout/stderr внутри
Python и сохраняет stdout подключённым к TTY. Поэтому progressbar остаётся
одной обновляемой строкой и одновременно записывается в
`manual_all_compositions_terminal.log`.

## 3. Быстрый проверочный запуск одной пары

```powershell
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --powder-a "17/7" `
  --powder-b "22/1 тр" `
  --workers 16 `
  --population 4 `
  --generations 1 `
  --output-root 'Results\Inverse problem\W_pm\Physical model' `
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
  --output-root 'Results\Inverse problem\W_pm\Physical model' `
  --verify-best
```

В этом режиме выполняются:

1. screening чистых порохов;
2. fast DE для не более чем 50 пар;
3. точный DE для не более чем 10 лучших пар;
4. построение карт динамики лучшей двухкомпонентной смеси.

## 5. Полный ручной запуск всей оптимизации `W_pm`

Актуальный batch соответствует задаче 43 из `CP_todo.md`. Запуск выполняется
из корня проекта. Параметры полного перебора одиночных составов, DE смешанных
составов и precision-уточнения лучше задавать явно, чтобы лог запуска содержал
полную постановку:

```powershell
$terminalLog = 'Results\Inverse problem\W_pm\Physical model\Other\manual_all_compositions_terminal.log'
New-Item -ItemType Directory -Force -Path (Split-Path $terminalLog) | Out-Null
.\.venv\Scripts\python.exe main.py `
  --mode inverse `
  --all-compositions `
  --workers 16 `
  --seed 17 `
  --output-root 'Results\Inverse problem\W_pm\Physical model' `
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
  --verify-best `
  --terminal-log $terminalLog
```

Команда запускает полный ручной расчёт и одновременно сохраняет весь вывод
терминала в `manual_all_compositions_terminal.log`. `Tee-Object` в этой команде
не используется: он превращает stdout в построчный pipe и не может обновлять
строку через `\r`. Отдельный машинный лог
создаётся самой программой после сохранения результатов:

```text
Results/Inverse problem/W_pm/Physical model/Other/all_compositions_run.log
Results/Inverse problem/W_pm/Physical model/Other/all_compositions_metadata.json
```

Этапы полного batch:

```text
→ полный перебор coarse-сетки 27×15 для 102 чистых порошков
→ ранжирование и выбор порошков с позиций 4, 8, ..., 100
→ формирование 300 пар и 2300 троек из 25 выбранных порошков
→ Fast DE: 300 пар
→ подробная DE: top-45 и каждая 17-я оставшаяся пара, всего 60
→ Fast DE: 2300 троек
→ подробная DE: top-135 и каждая 33-я оставшаяся тройка, всего 200
→ полный precision-перебор пяти лучших чистых порошков
→ precision top-3 пар и троек: 3 + 3 кандидата
→ шесть итоговых карт
→ финальная сводная таблица в консоли и `Tables/final_summary.csv`

```

Параметры инженерной и точной сеток:

```text
Fast DE: n_cells=120, dt=2e-6 с, population=12, generations=15,
         stall_generations=4, alpha_step=0.025
Подробная DE: n_cells=300, dt=1e-6 с, population=16, generations=40,
              stall_generations=8, alpha_step=0.002
Precision: Delta step=1 кг/м³, omega/q step=0.002,
           локальное окно ±25 кг/м³ и ±0.025
```

Ожидаемый итоговый фрагмент терминального лога:

```text
Сценарий: полный batch для 1-, 2- и 3-компонентных составов
Полный перебор singles=102 (27x15); Fast DE: pairs=300, triplets=2300
Точный перебор singles top=5; Final DE: pairs top/stride=45/17,
          triplets top/stride=135/33; limits pairs/triplets=60/200;
          precision top/category=3
Полный перебор: 102 порошка (27x15 на каждый), 300 пар, 2300 троек; выбрано порошков для комбинаций: 25
Точный перебор singles=5; Final DE: pairs=60, triplets=200; precision pairs/triplets=3/3; cache=<...>
Общее время: <...> с
Лучшая однокомпонентная точка: <...>, W_pm=<...>
Лучшая двухкомпонентная точка: <...>, W_pm=<...>
Лучшая трёхкомпонентная точка: <...>, W_pm=<...>
Проверка повышенной точности: выполнена
Результаты сохранены: Results/Inverse problem/W_pm/Physical model
```

Строки с `<...>` заполняются фактическими значениями конкретного запуска и
не должны подменяться заранее придуманными результатами.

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
  --final-pair-limit 10 `
  --output-root 'Results\Inverse problem\W_pm\Physical model'
```

## 7. Сохраняемые результаты

Для одиночного запуска:

```text
Results/Inverse problem/W_pm/Physical model/Graphs/convergence.png
Results/Inverse problem/W_pm/Physical model/Graphs/feasible_solutions.png
Results/Inverse problem/W_pm/Physical model/Graphs/mixture_progression.png
Results/Inverse problem/W_pm/Physical model/Graphs/mixture_progression_initial.png
Results/Inverse problem/W_pm/Physical model/Graphs/mixture_progression_intermediate.png
Results/Inverse problem/W_pm/Physical model/Graphs/mixture_progression_final.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_two_component_criterion_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_single_component_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_two_component_map.png
Results/Inverse problem/W_pm/Physical model/Tables/best_composition_maps.csv
Results/Inverse problem/W_pm/Physical model/Other/best_composition_solutions.json
Results/Inverse problem/W_pm/Physical model/Tables/mixture_progression.csv
Results/Inverse problem/W_pm/Physical model/Other/best_two_component_solution.json
Results/Inverse problem/W_pm/Physical model/Other/inverse_run.log
Results/Inverse problem/W_pm/Physical model/Other/triplet_run.log
```

Для пакетного запуска дополнительно сохраняются:

```text
Results/Inverse problem/W_pm/Physical model/Tables/powder_screening.csv
Results/Inverse problem/W_pm/Physical model/Tables/fast_pair_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/final_pair_results.csv
Results/Inverse problem/W_pm/Physical model/Other/pairwise_summary.json
Results/Inverse problem/W_pm/Physical model/Other/pairwise_run.log
```

Для `--all-compositions` дополнительно сохраняются:

```text
Results/Inverse problem/W_pm/Physical model/Tables/powder_fast_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/powder_full_grid_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/powder_screening.csv  # совместимый alias
Results/Inverse problem/W_pm/Physical model/Tables/single_full_grid_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/single_fast_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/single_component_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/pair_fast_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/pair_ranking.csv
Results/Inverse problem/W_pm/Physical model/Tables/fast_pair_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/final_pair_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/fast_triplet_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/triplet_fast_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/triplet_ranking.csv
Results/Inverse problem/W_pm/Physical model/Tables/final_triplet_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/precision_refinement_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/precision_best_results.csv
Results/Inverse problem/W_pm/Physical model/Tables/final_summary.csv
Results/Inverse problem/W_pm/Physical model/Tables/best_composition_maps.csv
Results/Inverse problem/W_pm/Physical model/Tables/precision_composition_maps.csv
Results/Inverse problem/W_pm/Physical model/Graphs/best_single_component_de_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_two_component_de_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_three_component_de_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_single_component_precision_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_two_component_precision_map.png
Results/Inverse problem/W_pm/Physical model/Graphs/best_three_component_precision_map.png
Results/Inverse problem/W_pm/Physical model/Other/all_compositions_summary.json
Results/Inverse problem/W_pm/Physical model/Other/all_compositions_metadata.json
Results/Inverse problem/W_pm/Physical model/Other/all_compositions_run.log
Results/Inverse problem/W_pm/Physical model/Other/all_compositions_best.json
Results/Inverse problem/W_pm/Physical model/Other/manual_all_compositions_terminal.log
```

В batch-режиме каждый чистый порох сначала проходит полный coarse-перебор
`27×15` точек (`Delta=200…850 кг/м³`, `omega/q=0,075…0,425`), затем пять
лучших порохов проходят полный локальный precision-перебор с шагами
`1 кг/м³` и `0,002`. Парные и тройные ветви используют прежние screening,
эволюционный поиск и локальное уточнение.

`all_compositions_run.log` содержит компактную машинную сводку: версию
алгоритма, количества результатов одиночного полного перебора и точного
уточнения, время стадий, параметры precision и размер кэша, а также физическую
конфигурацию обратной задачи. `manual_all_compositions_terminal.log` содержит полный stdout/stderr,
дублированный встроенным параметром `--terminal-log` без построчного pipe.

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
