# GigaAM Server V4

Версия GigaAM V4 с встроенным стримингом.

## Запуск сервера

Если доступен cuda - работает на нём, иначе CPU

```shell
docker compose build --no-cache  

docker compose up -d  
```

## Работа
Стриминг по адресу ws://127.0.0.1:8013/ws/asr

Открывается по умолчанию на "ws://127.0.0.1:8013"

Подключаться по websocket. 
Пример подключения в test.py

