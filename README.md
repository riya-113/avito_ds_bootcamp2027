# avito_ds_bootcamp2027
Ранжирование объявлений в поиске Авито

Для запуска потребуются Python и библиотеки pandas, numpy, catboost.

```bash
python3 -m pip install pandas numpy catboost
```
Распаковать `train.csv.gz` и `test.csv.gz`. Поместить `train.csv`, `test.csv` и `sample_submission.csv` в одну папку со скриптами.
1. Обучить модель
```bash
python3 learn_отправка3.py
```
Дополнительные признаки рассчитываются с помощью функций из `features.py`. Обученная модель сохраняется в `avito_ranker_v3.cbm`.
2. Получить прогнозы для тестовой выборки
```bash
python3 predict_v3.py
```
Скрипт формирует `submission_v3.csv` с прогнозами для каждой пары `search_id` и `item_id` в порядке, заданном в `sample_submission.csv`.
3. Упаковать прогнозы с помощью скрипта организаторов
```bash
python3 pack_submission.py submission_v3.csv --candidates test.csv --output submission-top10-v3.txt
```
Итоговый файл для отправки — `submission-top10-v3.txt`.
