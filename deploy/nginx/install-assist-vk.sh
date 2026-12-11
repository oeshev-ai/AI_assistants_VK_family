#!/bin/bash
# Установка nginx-сайта VK-бота. Нужен sudo (пароль один раз).
#
# Чистый хост: HTTP bootstrap → certbot certonly --webroot → полный TLS-конфиг.
# Нельзя включать listen 443 / пути LE до появления сертификатов: nginx -t и
# certbot --nginx падают, а при set -e битый sites-enabled остаётся и валит
# весь nginx на следующем reload (logrotate, соседний renewal, reboot).
#
# При провале nginx -t откатывает symlink (и предыдущий available, если был).
set -euo pipefail

DOMAIN=assist-vk.miobot.ru
REPO_NGINX=/home/deploy/AI_assistants_VK/deploy/nginx
SRC_FULL="$REPO_NGINX/${DOMAIN}.conf"
SRC_BOOTSTRAP="$REPO_NGINX/${DOMAIN}.bootstrap.conf"
AVAILABLE="/etc/nginx/sites-available/${DOMAIN}.conf"
ENABLED="/etc/nginx/sites-enabled/${DOMAIN}.conf"
WEBROOT=/var/www/certbot
CERT_LIVE="/etc/letsencrypt/live/${DOMAIN}"
EMAIL=oeshevip@yandex.ru

PREV_AVAILABLE_BACKUP=

cleanup_backup() {
  if [[ -n "${PREV_AVAILABLE_BACKUP}" && -f "${PREV_AVAILABLE_BACKUP}" ]]; then
    rm -f "${PREV_AVAILABLE_BACKUP}"
  fi
  PREV_AVAILABLE_BACKUP=
}

rollback_site() {
  echo "nginx -t failed; rolling back ${ENABLED}" >&2
  sudo rm -f "$ENABLED"
  if [[ -n "${PREV_AVAILABLE_BACKUP}" && -f "${PREV_AVAILABLE_BACKUP}" ]]; then
    sudo cp "${PREV_AVAILABLE_BACKUP}" "$AVAILABLE"
    sudo ln -sf "$AVAILABLE" "$ENABLED"
    if ! sudo nginx -t; then
      sudo rm -f "$ENABLED"
    else
      sudo systemctl reload nginx || true
    fi
  fi
  cleanup_backup
  exit 1
}

# Копирует конфиг в sites-available, включает symlink, проверяет nginx -t, reload.
enable_config() {
  local src=$1
  if [[ ! -f "$src" ]]; then
    echo "missing config: $src" >&2
    exit 1
  fi

  cleanup_backup
  if [[ -f "$AVAILABLE" ]]; then
    PREV_AVAILABLE_BACKUP=$(mktemp)
    sudo cp "$AVAILABLE" "$PREV_AVAILABLE_BACKUP"
  fi

  sudo cp "$src" "$AVAILABLE"
  sudo ln -sf "$AVAILABLE" "$ENABLED"
  if ! sudo nginx -t; then
    rollback_site
  fi
  cleanup_backup
  sudo systemctl reload nginx
}

# options-ssl-nginx.conf / ssl-dhparams.pem появляются при первом прогоне
# nginx-плагина certbot, не при установке пакета. Для certonly --webroot
# создаём их сами, иначе полный конфиг не пройдёт nginx -t.
ensure_ssl_snippets() {
  sudo mkdir -p /etc/letsencrypt
  if [[ ! -f /etc/letsencrypt/options-ssl-nginx.conf ]]; then
    sudo tee /etc/letsencrypt/options-ssl-nginx.conf >/dev/null <<'EOF'
ssl_session_cache shared:le_nginx_SSL:10m;
ssl_session_timeout 1440m;
ssl_session_tickets off;

ssl_protocols TLSv1.2 TLSv1.3;
ssl_prefer_server_ciphers off;

ssl_ciphers "ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256:ECDHE-ECDSA-AES256-GCM-SHA384:ECDHE-RSA-AES256-GCM-SHA384:ECDHE-ECDSA-CHACHA20-POLY1305:ECDHE-RSA-CHACHA20-POLY1305:DHE-RSA-AES128-GCM-SHA256:DHE-RSA-AES256-GCM-SHA384";
EOF
  fi
  if [[ ! -f /etc/letsencrypt/ssl-dhparams.pem ]]; then
    local packaged=""
    packaged=$(dpkg -L python3-certbot-nginx 2>/dev/null | grep -E 'ssl-dhparams\.pem$' | head -n1 || true)
    if [[ -n "$packaged" && -f "$packaged" ]]; then
      sudo cp "$packaged" /etc/letsencrypt/ssl-dhparams.pem
    else
      echo "Generating /etc/letsencrypt/ssl-dhparams.pem (may take a minute)..."
      sudo openssl dhparam -out /etc/letsencrypt/ssl-dhparams.pem 2048
    fi
  fi
}

issue_cert_if_needed() {
  if [[ -f "$CERT_LIVE/fullchain.pem" && -f "$CERT_LIVE/privkey.pem" ]]; then
    return 0
  fi

  sudo mkdir -p "$WEBROOT"
  enable_config "$SRC_BOOTSTRAP"

  # webroot: не трогает 443 и не требует уже существующих PEM.
  # deploy-hook сохраняется в renewal-конфиге lineage.
  if ! sudo certbot certonly --webroot -w "$WEBROOT" -d "$DOMAIN" \
      --non-interactive --agree-tos --email "$EMAIL" \
      --deploy-hook 'systemctl reload nginx'; then
    sudo certbot certonly --webroot -w "$WEBROOT" -d "$DOMAIN" \
      --non-interactive --agree-tos --register-unsafely-without-email \
      --deploy-hook 'systemctl reload nginx'
  fi
}

issue_cert_if_needed
ensure_ssl_snippets
enable_config "$SRC_FULL"
echo "OK: https://${DOMAIN} -> 127.0.0.1:8086"
