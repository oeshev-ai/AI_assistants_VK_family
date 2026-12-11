# AI Assistants VK (family)

Семейная сборка бота сообщества VK: один процесс, один Redis, Postgres только если включена память. Диалог стримится, модель сама вызывает инструменты: погода, валюты, веб-поиск (Tavily), картинки, видео, расшифровка и озвучка. Основной провайдер — Polza.ai, запасной — ProxyAPI, ровно один раз на запрос.

Стек: Python 3.11, VK API 5.199 (`api.vk.com`, httpx, без vkbottle), Redis 7, Postgres+pgvector по желанию, Sentry, Docker Compose. Картинки, голос и видео считаются в процессе бота. Апдейты: Bots Long Poll (`VK_UPDATE_MODE=polling`) или Callback API (`webhook`) на `POST /vk/webhook`.

## Сообщество VK

1. Включить сообщения сообщества и кнопку «Начать». Её payload `{"command":"start"}` открывает тот же сценарий, что `/start`.
2. Создать ключ с правами `messages`, `photos`, `docs`, `video`. Записать его в `VK_GROUP_TOKEN`, числовой id сообщества — в `VK_GROUP_ID`.
3. Long Poll: версия API `5.199` (`VK_API_VERSION`). Для prod — Callback API: URL `https://assist-vk.miobot.ru/vk/webhook`, секрет в `VK_CALLBACK_SECRET`, строка подтверждения в `VK_CALLBACK_CONFIRMATION`, `VK_UPDATE_MODE=webhook`. Сервер в VK бот сам не создаёт.
4. Allowlist — id пользователей VK в `VK_ALLOWED_USER_IDS`. В production пустой список не даёт процессу стартовать. Беседы (`peer_id`, который не равен `from_id`) бот игнорирует.
5. Текст уходит без разметки. Стрим правит сообщение не чаще `STREAM_EDIT_INTERVAL` (2 с). Сообщение старше суток или нередактируемого типа бот заменяет новым.

## Что умеет бот

- Текстовый диалог со стримингом и function calling. История режется до `MAX_HISTORY_LENGTH` (по умолчанию 20) и не обрывается посередине tool-раунда.
- Несколько персон на чат: имя, иконка, свой системный промпт, текстовая, vision- и image-модель, размер картинки, голос. К общим правилам инструментов промпт персоны дописывается при запросе, в Redis хранится только текст персоны.
- Темы диалога внутри персоны. У каждой темы своя история.
- Каталог готовых персон в `/menu` → «Настройки»: Помощник, Сеньор-разработчик, Копирайтер, Бизнес-аналитик, Репетитор, Переводчик, Художник, Быстрый помощник, Аналитик документов, Сказочник.
- Голос. Входящее голосовое (до 10 минут и 20 МБ) распознаётся и уходит в диалог как текст. Ответ озвучивается по режиму персоны: `off`, `auto` (только если пользователь прислал голос), `always`.
- Фото и PDF разбирает Vision. Альбом сначала смотрит дешёвый роутер и решает: правка, новая картинка, разбор или один уточняющий вопрос.
- Генерация и правка картинок, короткий ролик, расшифровка аудио и видео файлом `transcript.txt`.
- Файл больше лимита прямой обработки уходит по одноразовой HTTPS-ссылке в Object Storage, затем бот сам делает STT.
- Погода, курсы валют и свежие факты из интернета модель не выдумывает: для них есть отдельные инструменты.

Команды: `/start`, `/cancel`. «Персоны», «Темы», «Настройки» и «Помощь» — кнопки главного меню. Остальное — inline-кнопки.

## Как устроен код

```text
app/
  bot/          handlers/ по доменам, screens/ — клавиатуры и тексты
  vk/           транспорт VK: клиент, Long Poll, Callback API, загрузки
  llm/          клиент Polza и ProxyAPI, модели, картинки, аудио, видео, tools
  media/        загрузка больших файлов, ffmpeg, проверка сигнатуры файла
  storage/      персоны, темы, пресеты, сессии upload, S3
  infra/        лимиты, breaker, health, медиа в процессе, планировщик памяти
bot.py          тонкая обёртка, то же что python -m app.bot
```

Запрос идёт так: хендлер → активная персона и тема → `AssistAIClient` → провайдер. Картинки, TTS, STT и видео ждут слот общего семафора `MEDIA_MAX_CONCURRENT` (2) и выполняются в этом же процессе.

Диалоги живут в `TopicHistoryStorage` (`TOPIC_TTL_DAYS`, по умолчанию 30). Обрезка ленты — `app/storage/message_trim.py`. `RedisConfig` в `app/storage/redis_config.py` задаёт только `REDIS_URL` для профилей персон. `create_topic_storage` и `create_assistant_storage` в production без живого Redis завершают процесс; вне production пустой или недоступный URL оставляет память процесса.

Снятые id моделей (`gpt-image-1.5`, `qwen3.8-max`, `eleven-multilingual-v2` и остальные из таблиц в `app/llm/models_config.py`) при чтении профиля из Redis переписываются на актуальные и сразу сохраняются обратно. Следующее чтение уже не логирует алиас. Выключить подмену: `IMAGE_LEGACY_ALIASES=0`, `TEXT_LEGACY_ALIASES=0`, `TTS_LEGACY_ALIASES=0`.

## Провайдеры

Нужны оба ключа: `POLZA_API_KEY` и `PROXYAPI_API_KEY`. По умолчанию текст, картинки, аудио и видео идут на Polza. ProxyAPI — один запасной вызов, если основной недоступен: таймаут, 5xx, открытый circuit breaker, 429, нет баланса. Коды 400, 401, 403, 404, 413 и внутренние `guard_*` не повторяются и на fallback не уходят. Исчерпание `POLZA_TOTAL_WAIT` тоже не уходит на запасной провайдер: задача уже принята, опрос идёт в том же вызове, и по истечении срока бот возвращает ошибку, не создавая вторую платную задачу.

Вернуть канал на ProxyAPI: соответствующий `*_PROVIDER=proxyapi`.

| Канал | Куда по умолчанию | Запасной |
|---|---|---|
| `TEXT_PROVIDER` | Polza `POST /api/v1/chat/completions` | ProxyAPI |
| `IMAGE_PROVIDER` | Polza `POST /v1/media` | ProxyAPI `/images/*` |
| `AUDIO_PROVIDER` | Polza `/api/v1/audio/*` (STT и каталожный TTS) | ProxyAPI |
| `VIDEO_PROVIDER` | Polza `/v1/media`, модель Seedance | ProxyAPI |
| `TTS_PROVIDER` | `polza`, `proxyapi` или `speechkit` | маршрут audio, если это не SpeechKit |

SpeechKit (`TTS_PROVIDER=speechkit`) ходит в Yandex TTS v3 и в эту схему fallback не входит. Нужны `YC_SPEECHKIT_API_KEY` и `YC_FOLDER_ID`.

Картинки на Polza:

- `openai/gpt-image-2.6-flare` — `aspect_ratio` и пиксельный `size`. Поле `image_resolution` этот id не принимает (HTTP 400). Точная сетка нестандартной пропорции может отличаться от запрошенной. Прежнее поведение ProxyAPI: `IMAGE_PROVIDER=proxyapi`.
- FLUX, Qwen и Nano Banana — `aspect_ratio` и `image_resolution`, без `quality`.
- `qwen/qwen-image-2.1-pro` на Polza уходит как `qwen/image-2.1`.
- Референсы — base64. Create всегда с `async: true`, статус — только `GET /v1/media/{id}` (иначе обрыв sync-POST теряет оплаченный файл без id).
- Апстрим картинок пиннится `POLZA_UPSTREAM_ONLY` (по умолчанию `OpenAI`). Потолок цены — `POLZA_MAX_PRICE_IMAGE_RUB` (0 снимает потолок). Для token pricing поле `max_price.image` не отправляется: Polza отвечает 400.
- Бот скачивает результат и отдаёт в VK байтами (фото, документ, голосовое Opus). Ссылка провайдера в чат не уходит. Видео после `video.save` ждёт обработку; если VK его не принял — уходит документом.

Ожидание картинки — `POLZA_TOTAL_WAIT` секунд (240), опрос раз в `POLZA_POLL_INTERVAL` (4). Видео ждёт не меньше `max(POLZA_TOTAL_WAIT, 600)`.

## Каталог моделей

Кнопки бота берут списки из `app/llm/models_config.py`, каталог провайдера на каждое нажатие не запрашивается. Пустой выбор в профиле — модель из окружения.

Текст: `deepseek/deepseek-v4.1-flash-1017` (дефолт `TEXT_MODEL`), `google/gemini-3.8-flash`, `google/gemini-4-argon`, `anthropic/claude-sonnet-5-5` (на Polza id `anthropic/claude-sonnet-5.5`), `openai/gpt-6-luna`, `openai/gpt-6.1-terra`, `openai/gpt-6-sol`, `qwen/qwen4-max`.

Картинки: `openai/gpt-image-2.6-flare` (дефолт генерации и правки), `black-forest-labs/flux-3-image-klein`, `black-forest-labs/flux-3-image`, `qwen/qwen-image-2.1-pro`, `google/gemini-nano-banana-2.1`.

Озвучка: `openai/gpt-4o-mini-tts` (голоса alloy, verse, nova, shimmer) и `yandex/speechkit`. STT по умолчанию — `openai/whisper-large-v3`. Видео — `bytedance/seedance-2.0`, на Polza это `bytedance/seedance-2`.

Роутер фото по умолчанию — `PHOTO_ROUTER_MODEL=deepseek/deepseek-v4.1-flash-1017` с выключенным рассуждением (`effort=none`). Он возвращает JSON: правка, новая картинка, разбор или вопрос. Порог уверенности `PHOTO_ROUTER_CONFIDENCE=0.55`. Уточнений не больше `PHOTO_MAX_CLARIFY_ROUNDS` (2). После правки или генерации персона коротко подтверждает результат (`PHOTO_CONFIRM_MODE=A`); `C` отвечает шаблоном и модель не вызывает. `PHOTO_ROUTER_FAST_PATH=1` пропускает роутер и сразу правит фото — в production бот пишет предупреждение, для обычной работы оставьте 0.

Альбом собирается в процессе бота (`ALBUM_DEBOUNCE_SECONDS=1.2`), не больше `MAX_ALBUM_ITEMS` (5) и `MAX_ALBUM_TOTAL_MB` (20). Метаданные фото (без байтов) дополнительно пишутся в Redis. Ожидание подписи к фото живёт `PHOTO_PENDING_TTL_SECONDS` (900).

## Инструменты

Модель вызывает их сама. Общие правила дописываются к промпту каждой персоны.

Погода (нужен `OPENWEATHER_API_KEY`): `get_weather_by_city`, `get_weather_by_coords`, `get_forecast_by_city`, `get_forecast_by_coords`, `get_air_pollution`, `compare_cities`, `format_notification`.

Валюты (нужен `EXCHANGERATE_API_KEY`): `convert_currency`.

Веб-поиск (нужен `TAVILY_API_KEY`): `web_search` через Tavily. Без ключа инструмент не регистрируется, модель о нём не знает. Если `api.tavily.com` отдаёт HTML 403 вместо JSON, это блок сети, не проблема ключа — бот отвечает «Поиск временно недоступен».

Медиа: `generate_image`, `edit_image`, `generate_video`, `transcribe_media`, `synthesize_speech`, `request_large_media_upload`.

Без ключа погоды, валют или Tavily соответствующий инструмент не регистрируется. Без `YC_*` и `UPLOAD_PUBLIC_BASE_URL` ссылка на большую загрузку не выдаётся, остальной бот работает.

Загрузка больших файлов: одноразовая страница на health-порту, токен в HttpOnly-cookie, MIME проверяется и по расширению, и по сигнатуре. Браузер сначала кладёт файл прямым PUT в Yandex Object Storage (`YC_BUCKET_NAME`, ключи, `YC_S3_ENDPOINT`). При старте бот добавляет в бакет CORS для origin `UPLOAD_PUBLIC_BASE_URL`, чужие правила не стирает. Если прямой PUT не прошёл, страница повторяет загрузку на сервер, и уже он кладёт файл в бакет. После загрузки бот стримит объект на диск и делает STT, не держа файл вторым экземпляром в памяти. Параллельно не больше `UPLOAD_MAX_CONCURRENT` (2) таких задач. Лимит тела — `UPLOAD_MAX_MB` (512). За nginx с TLS нужен `TRUST_PROXY=1` (в Compose уже стоит). Лимит upload опирается на IP из последнего hop `X-Forwarded-For` (текущая схема: один nginx). Если перед nginx появится CDN/дополнительный прокси, edge должен нормализовать XFF, иначе разные пользователи могут попасть в один bucket rate-limit.

## Лимиты

Денежного потолка нет. Расход держат лимиты в Redis: при сбое Redis в production лимитер отказывает, а не переходит на память процесса.

Текст, аудио и видео — скользящее окно на пользователя. Картинки — два token bucket: генерация и правка не делят запас. Параллельно один пользователь держит не больше `IMAGE_MAX_CONCURRENT_PER_USER` задач. На весь процесс одновременно не больше `MEDIA_MAX_CONCURRENT` тяжёлых задач.

`POWER_USER_IDS` — подмножество allowlist. Для них `POWER_LIMITS_MULTIPLIER` (1.0…20) умножает текстовый лимит, часовой лимит медиа, ёмкость ведра, скорость пополнения и параллельность картинок. Id вне allowlist останавливает процесс.

История диалога по умолчанию `MAX_HISTORY_LENGTH` (20). У персоны можно задать свою длину (4…200); пустое значение — дефолт окружения. Понижение обрезает старые сообщения при следующем чтении и не восстанавливается. Сверху история режется по `HISTORY_MAX_CHARS` (200000). Вход одного хода оценивается без длины base64 (`CHARS_PER_TOKEN`, `IMAGE_TOKEN_ESTIMATE`) и не уходит провайдеру, если не влезает в `TURN_INPUT_TOKEN_LIMIT` (64000).

| Операция | Лимит |
|---|---|
| Текст и чат | `TEXT_RATE_LIMIT` за `TEXT_RATE_WINDOW_SEC` (10 за 60 с) |
| Генерация картинок | запас `IMAGE_BUCKET_CAPACITY` (15), пополнение `IMAGE_BUCKET_REFILL_PER_MIN` (0.5/мин, около одной картинки за 2 минуты) |
| Правка картинок | тот же запас, отдельное ведро |
| Одновременно картинок | `IMAGE_MAX_CONCURRENT_PER_USER` (3) на пользователя |
| STT, TTS, видео | `MEDIA_HOURLY_LIMIT` (10) за 1 ч |
| История персоны | 20 сообщений или значение персоны, до `HISTORY_MAX_CHARS` |
| Вход одного хода | `TURN_INPUT_TOKEN_LIMIT` (64000) токенов оценки |

Всплеск в 15 картинок проходит сразу, дальше устойчивый темп режет пополнение. Между картинками одного чата — не меньше секунды. При сбое Redis в production лимитер отказывает, а не переходит на память процесса. Ключи ведра истекают по TTL.

## Что обязательно в production

Compose сам выставляет `ENVIRONMENT=production`, `REDIS_URL` на сервис `redis` (пароль в percent-encoding), `TRUST_PROXY=1`, health на `0.0.0.0` внутри контейнера. Наружу порт публикуется только на `127.0.0.1`. Healthcheck бота ходит в `GET /live`. Память контейнеров: Redis 512 МБ (потолок данных `REDIS_MAXMEMORY`, по умолчанию 256mb), бот 1536 МБ, Postgres памяти 512 МБ при профиле `memory`.

Бот завершается с `SystemExit`, если в production:

- пустой `VK_ALLOWED_USER_IDS`;
- нет `REDIS_URL` или Redis не отвечает (FSM, лимиты, темы, персоны);
- `MEMORY_ENABLED=1`, а `MEMORY_DB_URL` пустой или без пароля, либо Postgres не открылся.

`ENVIRONMENT=production` сам по себе не включает webhook. Для prod включите Callback API в управлении сообществом и задайте:

```text
VK_UPDATE_MODE=webhook
VK_CALLBACK_SECRET=<5–256 символов A-Za-z0-9_->
VK_CALLBACK_CONFIRMATION=<строка из настроек Callback API>
```

Адрес сервера в VK — `https://assist-vk.miobot.ru/vk/webhook`. Его, тот же секрет и строку подтверждения вводят вручную: «Управление» → «Настройки» → «Работа с API» → «Callback API». Бот этот сервер сам не создаёт. Пустой `VK_CALLBACK_URL` собирается как `{UPLOAD_PUBLIC_BASE_URL}/vk/webhook` и служит только подсказкой для nginx; в кабинет VK он не уходит. Большие загрузки открываются на том же хосте: `UPLOAD_PUBLIC_BASE_URL=https://assist-vk.miobot.ru`.

Endpoint — `POST /vk/webhook` на health-порту (Compose публикует `127.0.0.1:8086`); nginx ([deploy/nginx/assist-vk.miobot.ru.conf](deploy/nginx/assist-vk.miobot.ru.conf), установка `deploy/nginx/install-assist-vk.sh`) проксирует хост на 8086. На `type=confirmation` бот отвечает телом `VK_CALLBACK_CONFIRMATION`. На остальные события сразу отдаёт `ok`, обработка идёт в фоне. Секрет сверяется по полю JSON `secret` (constant-time), вместе с ним — `group_id`; чужой секрет или чужое сообщество дают `404`. Тело ограничено 2 МиБ и на nginx (`client_max_body_size`), и в aiohttp (health-app иначе держит потолок под upload). Режим `polling` читает Bots Long Poll и настройки Callback API не меняет.

На nginx для `/vk/webhook` стоит `limit_req` 50 r/s с burst 100 на IP (VK шлёт события со своих серверов — общий egress). Отсев `limit_req` даёт **503 до приложения**, метрики бота его не видят. Смотрите `/var/log/nginx/vk-webhook.access.log`: `status=503` и `limit=REJECTED`. Пример: `awk '$9==503 || /limit=REJECTED/' /var/log/nginx/vk-webhook.access.log`. Рост 503 на вебхуке — риск повторных запросов VK и отключения сервера в настройках сообщества.

Локально без Docker пустой allowlist пускает всех, а недоступный Redis заменяется памятью процесса. Эта память не переживает рестарт.

Allowlist проверяет сообщения и callback-кнопки. Чужому пользователю бот отвечает, что доступ только у авторизованных.

Фильтр фраз вроде «игнорируй предыдущие инструкции» — эвристика перед отправкой текста в модель, не граница доступа. Длины ограничены: сообщение 4000 символов, промпт картинки 3000.

Пароли в URL вырезаются из логов. Sentry, если задан `SENTRY_DSN`, не получает id пользователя и чата.

## Запуск

Минимум в `.env` (скопируйте `.env.example`):

```text
VK_GROUP_TOKEN
POLZA_API_KEY
PROXYAPI_API_KEY
```

Для Compose дополнительно:

```text
VK_ALLOWED_USER_IDS=<id из лога bot_started>
```

Поднять Redis и бота:

```bash
git pull && docker compose up -d --build
```

Проверка: `GET http://127.0.0.1:${HEALTH_PORT:-8086}/live` отвечает, что процесс жив. `GET /ready` и `GET /health` пингуют Redis и провайдеров и отдают 503, если зависимость недоступна. Порт меняется через `HEALTH_PORT`.

Картинки, голос и видео идут в том же процессе. По SIGTERM бот перестаёт принимать события, отменяет планировщик памяти и ждёт уже начатые медиа-задачи до `MEDIA_TASK_SHUTDOWN_TIMEOUT` (30 с). Рестарт до этого срока может потерять ещё не доставленный результат.

При `MEMORY_ENABLED=1` планировщик в боте на старте помечает зависший `processing` как interrupted (файл можно прислать снова), затем раз в час повторяет эту проверку и раз в сутки в `MEMORY_CLEANUP_CRON_HOUR` (UTC) чистит устаревшие факты. `MEMORY_DECAY_ENABLED=0` оставляет суточную задачу пустой: явные факты и готовые файлы она не удаляет.

Снимок Redis (профиль `backup`, файлы в `./backups/redis`, хранятся 7 дней):

```bash
docker compose --profile backup run --rm redis-backup
```

## Память

Долговременные факты о пользователе: короткие предпочтения, роль, проекты, ограничения. Они общие для всех персон этого пользователя и не пишутся в историю темы. В промпт попадает только блок подходящих фактов; при сбое базы или эмбеддинга ответ всё равно уходит, просто без блока.

Файлы (PDF с текстовым слоем, DOCX, текст, готовая расшифровка, фото и скан без текстового слоя) попадают в память только по кнопке под ответом бота. Фото сохраняется как описание, скан — постранично, не больше `MEMORY_VISION_MAX_PAGES`. Поиск по ним — инструмент `search_memory`, который модель вызывает сама; куски файлов в промпт сами не подмешиваются. На карточке готового файла кнопка «Выделить факты» (`MEMORY_FILE_FACTS_ENABLED`) один раз читает содержимое и пишет факты о пользователе; при ингесте это само не происходит. Такие факты попадают в промпт наравне с фактами из диалога и помечаются «из файла». Удаление файла факты не стирает. «Забудь всё» удаляет и факты, и файлы, и объекты в бакете. Сбой разбора помечает файл как failed и не останавливает чат. Экран «Память» показывает вкладку «Сводка»: только счётчики, без текстов. Автоочистка снимает протухшие факты из диалога и из файлов, старые замещённые факты диалога и файлов, failed-файлы и сироты в бакете старше суток. Явные факты, в том числе уже заменённые через `/remember`, и готовые файлы остаются до «Забудь всё».

Выключить: `MEMORY_ENABLED=0`. Тогда бот не открывает Postgres, команды `/memory` и `/remember` не попадают в меню, кнопки «Память» нет. Профиль `memory` в этом режиме не нужен.

Включить на Compose: в `.env` задать `MEMORY_ENABLED=1` и `POSTGRES_PASSWORD`, затем

```bash
docker compose --profile memory up -d --build
```

`MEMORY_DB_URL` собирает entrypoint из хоста `postgres` и пароля (символы пароля кодируются). Пустой пароль при `ENVIRONMENT=production` и включённой памяти останавливает процесс. Порт Postgres наружу не публикуется.

Снимок (профиль `backup`, каталог `./backups/postgres`, файлы `memory-*.dump`, 7 дней):

```bash
docker compose --profile memory --profile backup run --rm pg-backup
```

Восстановление в ту же базу `memory` (контейнер postgres должен быть запущен):

```bash
docker compose --profile memory exec -T postgres \
  pg_restore -U postgres -d memory --clean --if-exists \
  < ./backups/postgres/memory-STAMP.dump
```

Без Docker:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
docker compose up -d redis
python -m app.bot
```

`python bot.py` делает то же самое. Локальный Redis без пароля: `REDIS_URL=redis://127.0.0.1:6379/0`. Пустой `REDIS_URL` вне production оставляет персоны и темы в памяти процесса.

Тесты и статика (так же, как CI на `main`):

```bash
ruff check .
ruff format --check .
mypy app bot.py --ignore-missing-imports
pytest tests/ -v
```

`mypy` смотрит `app` и `bot.py` — тот же набор, что в CI. Каталог `tests/` не входит: тестовые двойники не сходятся со стабами redis-py 5.

`requirements.in` и `requirements-prod.in` задают диапазоны. `requirements.txt` и `requirements-prod.txt` — lock pip-compile: у каждого пакета версия `==` и хеши, общие пакеты совпадают. CI и образ ставят lock, не диапазоны. Образ берёт `requirements-prod.txt` (без pytest, ruff и mypy) и ffmpeg, процесс внутри контейнера идёт не от root. Пересборка lock на Linux (так же считает CI):

```bash
pip-compile --no-strip-extras --generate-hashes --output-file=requirements-prod.txt requirements-prod.in
pip-compile --constraint=requirements-prod.txt --no-strip-extras --generate-hashes --output-file=requirements.txt requirements.in
```

Нужен пакет `pip-tools` 7.7.0. Сначала прод, потом полный файл с `--constraint`, чтобы общие пакеты не разъехались. У этой версии нет флага `--check`: CI ставит `pip-tools==7.7.0`, гоняет те же две команды и сравнивает результат с файлами в репозитории.

## Деплой

CI на push и pull request в `main`: сверка lock с `.in`, ruff, format, mypy, pytest, установка `requirements-prod.txt`, сборка Docker-образа.

После зелёного CI на push в `main` workflow Deploy публикует `ghcr.io/oeshev-ai/ai_assistants_vk_family:latest` и тег по SHA проверенного коммита (имя = lower-case `github.repository`). На VPS `docker compose pull` скачивает этот SHA (тег только в окружении команды). После успешного pull тот же тег записывается в уже существующий `.env`. Если файла нет, деплой останавливается: пустой `.env` поднял бы стек без токенов. Оборванный pull оставляет прежний `APP_IMAGE`. Откат — поставить в `APP_IMAGE` SHA предыдущего зелёного деплоя и снова `compose up`. Для семьи достаточно `git pull && docker compose up -d --build` без реестра. Без `APP_IMAGE` Compose собирает локальный тег `ai-assistans:local`.

Без секретов `SSH_HOST`, `SSH_USER` и `SSH_PRIVATE_KEY` этот шаг роняет job уже после публикации образа.

### Чеклист Deploy over SSH

VPS: пользователь `deploy`, каталог `/home/deploy/AI_assistants_VK_family`.

1. На `main` есть актуальный `docker-compose.yml` с `image: ${APP_IMAGE:-…}` (не только `build: .`). На сервере: `git pull` до этого коммита.
2. В `/home/deploy/AI_assistants_VK_family/.env`:
   ```text
   APP_IMAGE=ghcr.io/oeshev-ai/ai_assistants_vk_family:<sha зелёного CI>
   ```
3. Под `deploy`: `docker login ghcr.io` (PAT с `read:packages`), если пакет private.
4. Первый раз вручную: `cd /home/deploy/AI_assistants_VK_family && docker compose pull && docker compose up -d`. Контейнер бота должен перейти на образ `ghcr.io/oeshev-ai/ai_assistants_vk_family`.
5. Секреты репозитория: `SSH_HOST`, `SSH_USER` (`deploy`), `SSH_PRIVATE_KEY` (отдельный ключ для Actions, pubkey в `authorized_keys` у `deploy`).

Один Redis с AOF и политикой `volatile-ttl`. Пароль — `REDIS_PASSWORD`; в URL он percent-encoding, пустой пароль не подставляется.

`redis` (`REDIS_MAXMEMORY`, по умолчанию 256mb) хранит темы, персоны, FSM и лимиты. При упоре в потолок уходит ключ с самым коротким остатком TTL: сначала окна лимитов, потом давно не открытые темы. Активный чат продлевает TTL и освобождается последним.

## Наблюдаемость

Дашбордов и алертов нет. Остаются JSON-логи structlog и Sentry, если задан `SENTRY_DSN`. Секреты и пароль в Redis URL в логах не пишутся. Отказ по лимиту пишется как `rate_limit_denied`. Уход на запасной провайдер — `provider_fallback`.

## Чего нет в git

`.env` не коммитится. Каталог `app/docs/` тоже в `.gitignore`: локальные контракты Polza, заметки по приватности и короткий runbook остаются на машине, в клон репозитория не попадают. Поведение, от которого зависит запуск, описано здесь и в комментариях `.env.example`.

## Контакт

Telegram: [@OEShevchenko](https://t.me/OEShevchenko)  
Email: oeshevip@yandex.ru
