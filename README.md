# GigaAM v4 — Streaming ASR Server

Локальный WebSocket-сервер потокового распознавания речи на GigaAM v4. Сервер принимает PCM16 mono 16 kHz и предоставляет два независимых режима распознавания:

- **raw** — модель GigaAM v4 RNN-T, raw-голова (нормализованный текст, числа словами);
- **CTC** — модель GigaAM v4 CTC, e2e-голова (форматированный текст с регистрами, цифрами и пунктуацией).

У каждого WebSocket-клиента собственный streaming stream. Модели загружаются один раз при запуске сервера.

## Архитектура

~~~text
app/
├── main.py                 # FastAPI и загрузка обеих моделей
├── config.py               # настройки из окружения и .env
├── api/
│   └── routes/
│       ├── asr.py          # WebSocket endpoints raw и CTC
│       └── health.py       # HTTP статус и health check
├── services/
│   ├── asr_service.py      # загрузка модели и потоковый inference
│   └── session.py          # состояние клиента, VAD и протокол
└── core/
    └── audio.py            # PCM16, RMS и длительность пакета
~~~

Сервер последовательно загружает две версии модели: revision `rnnt` и revision `ctc`. Инференс обеих моделей сериализован общей блокировкой, чтобы одновременные клиенты не создавали конкурирующую нагрузку на CPU/GPU. Потоковое состояние при этом отдельное для каждого клиента.

## Запуск через Docker

~~~bash
docker compose build
docker compose up -d
docker compose logs -f gigaam-server
~~~

Docker публикует порт контейнера 8000 на локальный порт 8013. При первом запуске сервер скачает обе модели. Дождитесь сообщения о готовности обеих моделей.

Остановка:

~~~bash
docker compose down
~~~

## WebSocket endpoints

| Режим | Адрес | Модель | Основной текст |
|---|---|---|---|
| raw, совместимый | `ws://127.0.0.1:8013/ws/asr` | RNN-T | raw |
| raw, накопительные гипотезы | `ws://127.0.0.1:8013/ws/asr/interim` | RNN-T | raw |
| CTC | `ws://127.0.0.1:8013/ws/asr/ctc` | CTC | e2e |

Старые адреса сохранены: оба продолжают использовать RNN-T raw. Для CTC-клиента подключайтесь к отдельному адресу `/ws/asr/ctc`.

## Аудио протокол

Отправляйте бинарные WebSocket-сообщения с signed PCM 16-bit little-endian:

- 16000 Hz, mono;
- PCM16LE (`pcm_s16le`);
- без WAV-заголовка.

Преобразуйте аудио в нужный формат на клиенте до отправки.

При подключении сервер присылает `ready`, где указывает revision модели и основную текстовую голову:

~~~json
{
  "type": "ready",
  "model_revision": "ctc",
  "primary_head": "e2e",
  "sample_rate": 16000,
  "format": "pcm_s16le"
}
~~~

## Формат ответов

Оба endpoint-а возвращают обе доступные головы в полях `raw` и `e2e`. Поле `text` содержит основной вариант выбранного endpoint-а:

- на RNN-T raw endpoint: `text = raw`;
- на CTC endpoint: `text = e2e`.

Пример накопительного partial:

~~~json
{
  "type": "partial",
  "sequence": 3,
  "text": "Проверка размера детали.",
  "raw": "проверка размера детали",
  "e2e": "Проверка размера детали.",
  "delta": "детали.",
  "delta_raw": "детали",
  "delta_e2e": "детали."
}
~~~

- `text` — накопленный текст основной головы текущей фразы;
- `raw` — накопленный raw-текст;
- `e2e` — накопленный форматированный текст;
- `delta` — новый фрагмент основной головы;
- `delta_raw` и `delta_e2e` — новые фрагменты соответствующих голов;
- `sequence` — номер обновления в соединении.

После VAD-паузы или команды flush сервер отправляет `final`, сбрасывает текст и создаёт новый stream для следующей фразы. В final приходят полные `text`, `raw`, `e2e`, последний фрагмент `delta` и причина завершения.

Отправьте текстовое сообщение `flush` для ручного завершения. Также поддерживаются `finish`, `final` и JSON-команда `{"type":"flush"}`.

## HTTP статус

- `http://127.0.0.1:8013/` — состояние обеих моделей и адреса WebSocket;
- `http://127.0.0.1:8013/health` — `ok`, когда загружены обе модели, иначе `loading`.

## Конфигурация

Настройки читаются из переменных окружения или файла .env.

| Переменная | По умолчанию |
|---|---|
| MODEL_NAME | ai-sage/GigaAM-v4 |
| MODEL_REVISION | rnnt (режимы сервера загружают rnnt и ctc отдельно) |
| DEVICE | cpu |
| SAMPLE_RATE | 16000 |
| AUDIO_FORMAT | pcm_s16le |
| FUTURE_CONTEXT_MS | 320 |
| VAD_SPEECH_RMS | 600 |
| VAD_SILENCE_RMS | 400 |
| VAD_SILENCE_MS | 2000 |
| VAD_MIN_SPEECH_MS | 250 |
| MAX_CLIENTS | 100 |
| HOST | 0.0.0.0 |
| PORT | 8000 |

Для изменения конфигурации контейнера передайте переменные в environment сервиса Compose и пересоздайте контейнер.

## Тестовый клиент

`test.py` использует микрофон, выбранный по умолчанию в Windows. Установите зависимости:

~~~bash
python -m pip install numpy sounddevice websockets scipy
~~~

В начале `test.py` выберите режим:

~~~python
ASR_MODE = "raw"  # RNN-T raw
# или
ASR_MODE = "ctc"  # CTC e2e
~~~

Запустите клиент:

~~~bash
python test.py
~~~

Клиент преобразует звук в PCM16 mono 16 kHz. Нажмите Enter для остановки и ручного flush.

## Технологии

Python 3.11, FastAPI, WebSocket, PyTorch, Transformers, GigaAM v4, Docker.
