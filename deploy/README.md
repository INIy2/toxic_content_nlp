# Запуск на VPS

На VPS используется faster-whisper small в INT8 и дообученный ruBert-base в ONNX Runtime. В локальном режиме по умолчанию работают Whisper large-v3-turbo и PyTorch.

Бот принимает текст и голосовые Telegram в OGG до 30 секунд и 2 МБ. Обработка на сервере идёт по одному запросу. API доступен только внутри сети Docker. При запуске на VPS нельзя запускать второй экземпляр бота с тем же токеном.

## Управление на сервере

В каталоге /opt/toxic-voice выполните нужную команду.

| Действие | Команда |
|---|---|
| Проверить состояние | `docker compose ps` |
| Посмотреть запросы | `docker compose logs --tail 30 server` |
| Остановить | `docker compose stop` |
| Включить | `docker compose up -d` |
| Обновить после изменения кода | `docker compose build server && docker compose up -d` |

## Повторное развёртывание

1. В окружении обучения установите onnx и onnxruntime. Выполните `python -m deploy.export`. На AVX2 нужен reduce_range, иначе возможны ошибки вычислений при квантовании.
2. Скопируйте на сервер каталоги src и deploy. Положите копию deploy/compose.yaml в корень рядом с ними под именем compose.yaml.
3. В weights поместите models/rubert-avx.onnx под именем rubert-int8.onnx, models/rubert_base/tokenizer.json и reports/metrics/rubert_base_doubtful.json.
4. В whisper положите config.json, vocabulary.txt, tokenizer.json и model.bin из [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small). Пользователю контейнера с UID 10001 нужен доступ на чтение обеих папок.
5. Создайте на сервере bot.env с правами 600 и переменной BOT_TOKEN. Храните его вне Git. Соберите образ и запустите сервисы командами из таблицы.

Порог сомнения взят из локальной модели. Метрики исходного проекта относятся к исходным моделям. Для VPS отдельно проверены 55 ручных фраз и три синтетических голосовых.
