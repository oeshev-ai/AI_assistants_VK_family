#!/bin/sh
# Собирает REDIS_URL, когда compose задал REDIS_HOST.
# Пароль percent-encoding; пустой пароль — URL без userinfo.
set -e
if [ -n "${REDIS_HOST:-}" ]; then
  REDIS_URL="$(
    python -c 'import os; from app.infra.redis_url import compose_redis_url; print(compose_redis_url(os.environ.get("REDIS_HOST", "redis"), os.environ.get("REDIS_PASSWORD", "")))'
  )"
  export REDIS_URL
fi
# Память: URL собирается здесь, в логи пароль не попадает.
# Пустой пароль при production и MEMORY_ENABLED=1 — выход до процесса бота.
if [ -n "${POSTGRES_HOST:-}" ]; then
  MEMORY_DB_URL="$(
    python -c 'import os; from app.infra.db_url import compose_memory_db_url; print(compose_memory_db_url(os.environ.get("POSTGRES_HOST", "postgres"), os.environ.get("POSTGRES_PASSWORD", "")))'
  )"
  export MEMORY_DB_URL
fi
if ! python -c 'import os, sys; from app.infra.db_url import memory_db_url_has_password; flag=os.environ.get("MEMORY_ENABLED", "0").strip().casefold(); prod=os.environ.get("ENVIRONMENT", "").strip().casefold()=="production"; enabled=flag in {"1", "true", "yes", "on"}; sys.exit(0 if not (prod and enabled) or memory_db_url_has_password(os.environ.get("MEMORY_DB_URL", "")) else 1)'; then
  echo "memory_db_required_in_production" >&2
  exit 1
fi
exec "$@"
