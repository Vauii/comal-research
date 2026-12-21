# COMAL under preference uncertainty

Как ошибка learned preference model влияет на exploitability политики COMAL при оценке по исходным предпочтениям?

## Окружение

Выполняйте команды из корня репозитория в Bash. Для нового окружения нужен Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Если окружение уже есть, активируйте его и выполните только последнюю команду.
В VS Code выберите тот же интерпретатор как kernel ноутбука. Проверьте импорт через
`python -c "import comal; print(comal.__file__)"`. Для нейросетевых экспериментов дополнительно установите `python -m pip install -e '.[neural]'`.

## План экспериментов

| Notebook | Вопрос |
|---|---|
| [00_prepare_reference_data](notebooks/00_prepare_reference_data.ipynb) | Подготовка данных и сохранение эталонного судьи |
| [01_reference_judge_and_nash_policy](notebooks/01_reference_judge_and_nash_policy.ipynb) | Проверка игры и эталонной политики LP |
| 01_synthetic_game | Как ведут себя последние итерации MWU и COMAL в циклической игре? |
| 02_preference_noise | Как меняется exploitability при контролируемом шуме в предпочтениях? |
| 03_preference_models | Как ошибки BT и pairwise judge меняют равновесие, найденное через LP? |
| 04_neural_policies | Что меняется при переходе от табличной политики к общей нейросети? |
| 05_intransitivity | Как зависит сравнение BT и COMAL от силы цикла? |

Исходники в src/comal/, проверки в tests/ (запуск через python -m pytest).
Обработанные данные сохраняются в data/processed/,
результаты в results/{figures,metrics,checkpoints}/, слайды в presentation/.

## Данные

[UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) из proposal.
Исходные файлы исключены из Git. Для восстановления после клонирования выполните:

```bash
revision=40b436560ca83a8dba36114c22ab3c66e43f6d5e
mkdir -p data/raw/UltraFeedback
for file in README.md {evol_instruct,false_qa,flan,sharegpt,truthful_qa,ultrachat}.jsonl; do
  curl -fL --retry 3 "https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/$revision/$file" -o "data/raw/UltraFeedback/$file" || break
done
sha256sum -c data/SHA256SUMS
```

В шести JSONL 63 967 записей. В sharegpt.jsonl одна запись без ответов.
При подготовке выборки нужно проверить уникальность prompts, наличие четырёх разных ответов и полноту оценок.
Разбиение по prompts выполняется до построения пар. Оценки GPT-4 служат основой для benchmark preferences.

### Стратификация

[Квоты выборки](data/stratification.json) заданы по полю `source`. В шести файлах девять значений этого поля, включая четыре поднабора FLAN. Для воспроизведения обходите файлы по имени в алфавитном порядке, строки в исходном порядке. Удалите внешние пробелы у instruction и response. Оставьте первое подходящее вхождение каждого непустого instruction с четырьмя различными непустыми ответами и 16 оценками Rating от 1 до 5 после преобразования в int.

Для каждого источника weight = eligible / 54 307. Квоты total (10 000) и validation (1 000) рассчитаны методом наибольших остатков. Квота test равна validation, train получает остаток. При выборке используйте готовые целые квоты. Внутри каждого источника перемешайте prompts один раз без возвращения (общий random.Random(42), источники в алфавитном порядке) и выделите непересекающиеся блоки train, validation, test в этом порядке. Веса применяются только для формирования выборки.
