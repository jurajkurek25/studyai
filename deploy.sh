#!/bin/bash
set -e

DOMAIN="studyai.research.webtova.ren"
APP_DIR="/home/webtova-studyai-research/htdocs/${DOMAIN}"
REPO="https://github.com/jurajkurek25/studyai.git"
BRANCH="claude/ai-tutoring-app-tq5zU"
SERVICE="studyai"
PORT=8091

RED='\033[0;31m'; GREEN='\033[0;32m'; YEL='\033[1;33m'; NC='\033[0m'
ok()  { echo -e "${GREEN}✓ $1${NC}"; }
inf() { echo -e "${YEL}▶ $1${NC}"; }
err() { echo -e "${RED}✗ $1${NC}"; exit 1; }

echo ""
echo "══════════════════════════════════════════"
echo "  StudyAI – Deploy na ${DOMAIN}"
echo "══════════════════════════════════════════"
echo ""

# ── Root check ────────────────────────────────
[[ "$EUID" -ne 0 ]] && err "Spusti ako root: sudo bash deploy.sh"

# ── Bezpečný working directory ────────────────
cd /root

# ── 1. API kľúč ───────────────────────────────
inf "Krok 1/6 – API kľúč"
if [[ -f "${APP_DIR}/.env" ]]; then
  ok "Existujúci .env nájdený, preskakujem."
else
  read -rp "  Zadaj ANTHROPIC_API_KEY (sk-ant-...): " APIKEY
  [[ -z "$APIKEY" ]] && err "API kľúč nesmie byť prázdny."
fi

# ── 2. Adresár a repo ─────────────────────────
inf "Krok 2/6 – Adresár a repo"
mkdir -p "${APP_DIR}"
cd "${APP_DIR}"

if [[ -d ".git" ]]; then
  inf "  Aktualizujem existujúce repo..."
  git fetch origin
  git checkout "${BRANCH}"
  git pull origin "${BRANCH}"
  ok "Repo aktualizované."
elif [[ -z "$(ls -A .)" ]]; then
  inf "  Klonem repo (prázdny adresár)..."
  git clone "${REPO}" .
  git checkout "${BRANCH}"
  ok "Repo naklonované."
else
  inf "  Adresár existuje bez .git – inicializujem repo..."
  git init
  git remote add origin "${REPO}"
  git fetch origin
  git checkout "${BRANCH}"
  ok "Repo inicializované."
fi

# ── 3. .env ───────────────────────────────────
inf "Krok 3/6 – Konfigurácia"
if [[ -n "$APIKEY" ]]; then
  echo "ANTHROPIC_API_KEY=${APIKEY}" > .env
  chmod 600 .env
  ok ".env vytvorený."
fi

# ── 4. Python závislosti ──────────────────────
inf "Krok 4/6 – Python závislosti"
pip3 install -q -r requirements.txt
ok "Závislosti nainštalované."

# ── 5. Systemd služba ─────────────────────────
inf "Krok 5/6 – Systemd služba"
cat > /etc/systemd/system/${SERVICE}.service << EOF
[Unit]
Description=StudyAI FastAPI
After=network.target

[Service]
User=root
WorkingDirectory=${APP_DIR}
EnvironmentFile=${APP_DIR}/.env
ExecStart=/usr/bin/python3 web_app.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable "${SERVICE}" --quiet
systemctl restart "${SERVICE}"
sleep 2
systemctl is-active --quiet "${SERVICE}" && ok "Služba beží." || err "Služba sa nespustila. Skontroluj: journalctl -u ${SERVICE} -n 30"

# ── 6. Nginx ──────────────────────────────────
inf "Krok 6/6 – Nginx"

# Zistiť či nginx používa sites-enabled alebo conf.d
if [[ -d /etc/nginx/sites-available ]]; then
  NGINX_CONF="/etc/nginx/sites-available/${DOMAIN}"
  NGINX_LINK="/etc/nginx/sites-enabled/${DOMAIN}"
else
  NGINX_CONF="/etc/nginx/conf.d/${DOMAIN}.conf"
  NGINX_LINK=""
fi

cat > "${NGINX_CONF}" << EOF
server {
    listen 80;
    server_name ${DOMAIN};

    location / {
        proxy_pass         http://127.0.0.1:${PORT};
        proxy_http_version 1.1;
        proxy_set_header   Host \$host;
        proxy_set_header   X-Real-IP \$remote_addr;
        proxy_set_header   Upgrade \$http_upgrade;
        proxy_set_header   Connection keep-alive;
        proxy_cache_bypass \$http_upgrade;
        # SSE – živý streaming odpovedí
        proxy_buffering    off;
        proxy_read_timeout 300s;
    }
}
EOF

if [[ -n "$NGINX_LINK" && ! -L "$NGINX_LINK" ]]; then
  ln -s "${NGINX_CONF}" "${NGINX_LINK}"
fi

nginx -t && systemctl reload nginx
ok "Nginx nakonfigurovaný."

# ── Hotovo ────────────────────────────────────
echo ""
echo -e "${GREEN}══════════════════════════════════════════${NC}"
echo -e "${GREEN}  Hotovo! Aplikácia beží na:${NC}"
echo -e "${GREEN}  http://${DOMAIN}${NC}"
echo -e "${GREEN}══════════════════════════════════════════${NC}"
echo ""
echo "  Užitočné príkazy:"
echo "  systemctl status ${SERVICE}     – stav služby"
echo "  journalctl -u ${SERVICE} -f     – live logy"
echo "  systemctl restart ${SERVICE}    – reštart"
echo "  bash deploy.sh                  – aktualizácia"
echo ""
