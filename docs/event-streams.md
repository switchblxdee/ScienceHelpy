# Тема 8. Каталог потоков ScienceHelpy

| Контекст | Поток | Событие | Когда публиковать |
| --- | --- | --- | --- |
| Paper Library | `paper-library` | `paperImportRequested` | Принята ссылка на статью для импорта. |
| | | `paperAddedToLibrary` | PDF успешно сохранён. |
| | | `paperImportFailed` | Не удалось получить или сохранить PDF. |
| Paper Preparation | `paper-preparation` | `paperContentPrepared` | Из PDF извлечено содержимое для обработки. |
| | | `paperPreparationFailed` | Извлечь или подготовить содержимое не удалось. |
| | | `paperMadeSearchable` | Содержимое доступно в поисковом индексе. |
| Source Discovery | `source-discovery` | `sourceSearchRequested` | Принят запрос на подбор источников. |
| | | `localSourcesFound` | Поиск по библиотеке вернул фрагменты. |
| | | `localSourcesNotFound` | Поиск по библиотеке завершился без результатов. |
| | | `externalSourceSearchCompleted` | Интернет-поиск завершился. Список результатов может быть пустым. |
| | | `sourceSearchFailed` | Из-за ошибки поиск завершить не удалось. |
| Research Assistance | `research-assistance` | `conversationStarted` | Начат диалог. |
| | | `questionSubmitted` | Принят вопрос пользователя. |
| | | `answerProvided` | Ответ выведен пользователю. |
| | | `answerCouldNotBeProvided` | Обработка завершилась ошибкой. |
| | | `conversationEnded` | Сеанс диалога завершён. |

После `paperAddedToLibrary` обработчик может запустить команду `PreparePaper`.
Индексатор публикует `paperMadeSearchable` после обновления индекса.

После `questionSubmitted` обработчик может запустить `FindSources`. При
`localSourcesNotFound` он обращается к интернет-поиску. Команда `PrepareAnswer`
может использовать локальные фрагменты или результаты внешнего поиска.

# Тема 9. Transactional outbox

`events.sqlite3` содержит журнал `events` и таблицу `outbox`. Для создания
веб-чата и сохранения ответа чат и outbox коммитятся вместе. Существующая
база `chats.sqlite3` сохраняется. SQLite присоединяет вторую базу через
`ATTACH`. На одном локальном диске атомарный commit нескольких файлов
использует rollback journal. Для обеих баз проверяется `journal_mode=DELETE`
и включается `synchronous=FULL`. Включать WAL для этих двух баз нельзя.
Сохранение файлов PDF и запись событий о них не составляют общую транзакцию.
Старые записи журнала сохраняются, но автоматически не публикуются заново.

Два экземпляра relay работают с общей базой отправителя. Каждый берёт
`BEGIN IMMEDIATE`, выбирает до 16 записей по позиции и удерживает блокировку
до публикации и отметки в outbox. Второй экземпляр может продолжить работу
после освобождения блокировки, в том числе после аварии первого. Брокер —
отдельная SQLite-база. Если он получил сообщение, а relay упал до отметки,
запись отправится повторно с тем же UUID. Брокер не вставит дубль.

Получатель обновляет проекцию аудита и подтверждает доставку в одной
транзакции. Первичный ключ проекции — UUID события. Некорректная схема и
`PermanentError` попадают в DLQ сразу. Для `RetryableError` выполняются
три попытки с задержками 1 и 2 секунды, затем запись уходит в DLQ.
При ошибке инфраструктуры SQLite транзакция откатывается, worker пишет
ошибку в лог и повторяет цикл. Бизнес-события о неудачном поиске или
импорте сами по себе являются корректными сообщениями.

Локальная учебная схема рассчитана на процессы на одной машине и один
локальный том. Это не распределённый брокер, и блокировка relay может
задержать новые записи отправителя на время публикации ограниченной пачки.

```sh
docker compose up --build -d --scale relay=2
docker compose logs relay receiver
docker compose exec receiver python -m event_delivery.worker status
docker compose exec receiver python -m event_delivery.worker redrive EVENT_UUID
```

Без Docker запусти в двух терминалах `python -m event_delivery.worker relay`,
а в третьем `python -m event_delivery.worker receiver`. Для тестовой записи
используй `python -m event_delivery publish paperImportRequested --payload '{"paper_file":"1.pdf"}'`.
Команда `python -m event_delivery.worker status` покажет количество pending
и dead, старейшую запись outbox и причины DLQ. Задавай одинаковый путь
`--db` или `SCIENCEHELPY_EVENTS_DB` у всех процессов. Команда
`event_delivery consume` остаётся диагностикой старого локального журнала
и не заменяет получателя очереди.

По каждому потоку см. [каталог событий](event_catalog.md).
