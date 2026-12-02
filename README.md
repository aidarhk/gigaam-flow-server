# GigaAM v4 — Streaming ASR Server

Локальный WebSocket-сервер потокового распознавания речи на GigaAM v4. Сервер принимает PCM16 mono 16 kHz, использует отдельный stream на каждого клиента и одну общую загруженную модель.

## Архитектура

Сервер разделён по ответственности:

~~~text
app/
├── main.py                 # сборка FastAPI и lifecycle модели
├── config.py               # настройки из окружения и .env
├── api/
│   └── routes/
│       ├── asr.py          # оба WebSocket endpoint
│       └── health.py       # HTTP статус и health check
├── services/
│   ├── asr_service.py      # модель, stream factory, inference lock
│   └── session.py          # состояние одного соединения, VAD, протокол
└── core/
    └── audio.py            # PCM16, RMS и длительность пакета
~~~

Роутеры не содержат собственную реализацию распознавания. Оба WebSocket используют общий ASR-сервис и ASRSession; режим протокола выбирается endpoint-ом. Модель загружается один раз при старте и освобождается при остановке приложения.

## Запуск через Docker

~~~bash
docker compose build
docker compose up -d
docker compose logs -f gigaam-server
~~~

Docker публикует порт контейнера 8000 на локальный порт 8013. Модель загружается при старте; дождитесь сообщения о готовности.

Остановка:

~~~bash
docker compose down
~~~

## Endpoint-ы

| Назначение | Адрес |
|---|---|
| Статус | http://127.0.0.1:8013/ |
| Health check | http://127.0.0.1:8013/health |
| WebSocket совместимого протокола | ws://127.0.0.1:8013/ws/asr |
| WebSocket накопительных гипотез | ws://127.0.0.1:8013/ws/asr/interim |

### Аудио

Отправляйте бинарные WebSocket-сообщения с signed PCM 16-bit little-endian:

- 16000 Hz, mono;
- PCM16LE (pcm_s16le);
- без WAV-заголовка.

Преобразуйте аудио в нужный формат на клиенте до отправки.

### Совместимый endpoint: /ws/asr

partial отдаёт raw как основной текст в text и raw; e2e доступен отдельно для сравнения. final содержит полную raw-фразу и причину завершения.

### Накопительные гипотезы: /ws/asr/interim

Каждый partial содержит актуальный текст текущей фразы:

~~~json
{
  "type": "partial",
  "sequence": 3,
  "text": "проверка размера детали",
  "e2e": "checking size of part",
  "raw": "проверка размера детали",
  "delta": "детали",
  "delta_raw": "детали"
}
~~~

- text и raw — накопленный raw-текст (числа представлены словами).
- e2e — накопленный e2e-текст, только дополнительное поле.
- delta и delta_raw — новые фрагменты raw текущего обновления.
- sequence — номер обновления в соединении.

После VAD-паузы или команды flush сервер отправляет final и сбрасывает текст и stream для следующей фразы. final содержит полные raw в text/raw и отдельный e2e, а также последний raw-фрагмент в delta/delta_raw.

### Ручное завершение

Отправьте текстовое сообщение flush. Также поддерживаются finish, final и JSON-команда {"type":"flush"}.

### Ready и ошибки

При подключении сервер отправляет ready с частотой, форматом и параметрами VAD. Ошибки приходят как {"type":"error","message":"..."}. При достижении лимита клиентов соединение закрывается с кодом 1013.

## Конфигурация

Настройки читаются из переменных окружения или файла .env.

| Переменная | По умолчанию |
|---|---|
| MODEL_NAME | ai-sage/GigaAM-v4 |
| MODEL_REVISION | rnnt |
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

test.py — локальный микрофонный клиент. Установите зависимости:

~~~bash
python -m pip install numpy sounddevice websockets scipy
~~~

Проверьте WS_URL, DEVICE_NAME, HOST_API_NAME, частоту и количество каналов в начале файла. Для проверки накопительного протокола используйте:

~~~python
WS_URL = "ws://127.0.0.1:8013/ws/asr/interim"
~~~

Запустите:

~~~bash
python test.py
~~~

Клиент преобразует звук в PCM16 mono 16 kHz. Нажмите Enter для остановки и ручного flush.

## Технологии

Python 3.11, FastAPI, WebSocket, PyTorch, Transformers, GigaAM v4, Docker.
