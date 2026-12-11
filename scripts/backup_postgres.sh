#!/usr/bin/env sh
# Дамп Postgres (pg_dump -Fc) в BACKUP_DIR. Храним KEEP_DAYS суток.
# Пароль только в PGPASSWORD, не в аргументах процесса.
#   PGHOST=postgres PGPASSWORD=... ./scripts/backup_postgres.sh

set -eu

PGHOST="${PGHOST:-127.0.0.1}"
PGPORT="${PGPORT:-5432}"
PGUSER="${PGUSER:-postgres}"
PGDATABASE="${PGDATABASE:-memory}"
BACKUP_DIR="${BACKUP_DIR:-./backups/postgres}"
KEEP_DAYS="${KEEP_DAYS:-7}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TARGET="${BACKUP_DIR}/memory-${STAMP}.dump"

if [ -z "${PGPASSWORD:-}" ]; then
  echo "postgres password is empty" >&2
  exit 1
fi

mkdir -p "${BACKUP_DIR}"
export PGPASSWORD

pg_dump -Fc -h "${PGHOST}" -p "${PGPORT}" -U "${PGUSER}" -d "${PGDATABASE}" -f "${TARGET}"
echo "Saved ${TARGET}"

find "${BACKUP_DIR}" -type f -name 'memory-*.dump' -mtime "+${KEEP_DAYS}" -delete 2>/dev/null || true
echo "Backup complete: ${TARGET}"
ls -lh "${TARGET}"
