#!/usr/bin/env bash
# PlantIQ AI Brain - VPS Deployment Script
# Automatically configures Nginx, Systemd, Virtual Environments, and Permissions.

set -e

# Ensure script is run as root
if [ "$EUID" -ne 0 ]; then
  echo "[ERROR] Please run this script as root (sudo ./deploy.sh)"
  exit 1
fi

APP_DIR="/var/www/plantiq-ai-brain"
SERVICE_NAME="fastapi"

echo "=============================================="
echo "  PlantIQ AI Brain - VPS Deployment Automation"
echo "=============================================="

# 1. Install System Dependencies
echo "[*] Installing system dependencies..."
apt-get update
apt-get install -y nginx git python3 python3-venv python3-pip libgomp1

# 2. Setup Working Directory
if [ ! -d "$APP_DIR" ]; then
  echo "[*] Target directory $APP_DIR does not exist."
  echo "    Please clone your repository to $APP_DIR first:"
  echo "    sudo git clone https://github.com/httpsghsthakur/Plant-IQ-AI-Brain.git $APP_DIR"
  exit 1
fi

cd "$APP_DIR"

# 3. Setup Virtual Environment
echo "[*] Setting up virtual environment..."
if [ ! -d "venv" ]; then
  python3 -m venv venv
fi

source venv/bin/activate
pip install --upgrade pip
echo "[*] Installing Python dependencies from requirements.txt..."
pip install -r requirements.txt
pip install gunicorn uvicorn

# 4. Create local directories & placeholder database if needed
echo "[*] Ensuring static directory permissions..."
mkdir -p qr_codes
mkdir -p trained_models/disease_vision_tf
if [ ! -f "plants.json" ]; then
  echo "{}" > plants.json
fi

# Ensure correct permissions for Nginx/Gunicorn user (www-data)
chown -R www-data:www-data "$APP_DIR"
chmod -R 755 "$APP_DIR"

# 5. Configure Systemd Service
echo "[*] Configuring Systemd service..."
cp deployment/vps/fastapi.service /etc/systemd/system/fastapi.service
systemctl daemon-reload
systemctl enable "$SERVICE_NAME"
systemctl restart "$SERVICE_NAME"

# 6. Configure Nginx Reverse Proxy
echo "[*] Configuring Nginx..."
if [ -f "deployment/vps/nginx.conf" ]; then
  cp deployment/vps/nginx.conf /etc/nginx/sites-available/plantiq
  
  # Enable the site if not already enabled
  if [ ! -f "/etc/nginx/sites-enabled/plantiq" ]; then
    ln -s /etc/nginx/sites-available/plantiq /etc/nginx/sites-enabled/
  fi
  
  # Remove default Nginx site configuration to avoid conflicts on port 80
  if [ -f "/etc/nginx/sites-enabled/default" ]; then
    rm /etc/nginx/sites-enabled/default
  fi
  
  nginx -t
  systemctl restart nginx
fi

echo "=============================================="
echo "  [SUCCESS] Deployment complete!"
echo "  FastAPI Service status: $(systemctl is-active $SERVICE_NAME)"
echo "  Nginx Service status:   $(systemctl is-active nginx)"
echo "=============================================="
echo "  Next steps:"
echo "  1. Edit /etc/nginx/sites-available/plantiq to set your domain name."
echo "  2. Setup your database environment variables in $APP_DIR/.env"
echo "  3. Restart FastAPI service: sudo systemctl restart $SERVICE_NAME"
echo "=============================================="
