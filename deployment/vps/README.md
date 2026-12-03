# Hostinger VPS Deployment Guide

This guide details how to host your FastAPI backend application (`plantiq-ai-brain`) directly on a **Hostinger VPS** (Virtual Private Server) with auto-restarts, reverse-proxying, and simple updates.

---

## Step-by-Step Installation

### Step 1: SSH into your Hostinger VPS
Open your local terminal and log in as root using the IP address of your Hostinger VPS:
```bash
ssh root@YOUR_VPS_IP
```

### Step 2: Clone the Repository
Clone your project repository into the standard web server directory `/var/www/`:
```bash
# Create directory
mkdir -p /var/www
cd /var/www

# Clone the repository
git clone https://github.com/httpsghsthakur/Plant-IQ-AI-Brain.git plantiq-ai-brain
cd plantiq-ai-brain
```

### Step 3: Configure Environment Variables
Create a `.env` file in the root folder (`/var/www/plantiq-ai-brain/.env`) and add your database configuration:
```env
SUPABASE_URL=https://your-supabase-project.supabase.co
SUPABASE_KEY=your-supabase-anon-key
SUPABASE_SERVICE_ROLE_KEY=your-server-only-service-role-key
```

Protected routes validate user tokens against Supabase Auth and use the service-role key to read the user's PlantIQ profile. Keep that key in the server environment. Before enabling lifecycle writes, verify the external schema and apply [the lifecycle migration](../../docs/DATABASE_ARCHITECTURE.md) in staging.

### Step 4: Run the Deploy Script
Give execution permissions to the deploy script and run it as root:
```bash
chmod +x deployment/vps/deploy.sh
sudo ./deployment/vps/deploy.sh
```
The script will install Nginx, set up your Python virtual environment, install dependencies, load the model, copy the service files, and start the servers.

### Step 5: Configure your Domain Name
By default, the Nginx reverse proxy listens on Port 80 for any IP. To link it to your domain name:
1. Open the Nginx config:
   ```bash
   nano /etc/nginx/sites-available/plantiq
   ```
2. Replace `your_domain_or_ip` in `server_name your_domain_or_ip;` with your domain (e.g. `api.plantiq.ktwr.in`).
3. Save and close (Ctrl+O, Enter, Ctrl+X).
4. Verify config and reload Nginx:
   ```bash
   nginx -t
   systemctl reload nginx
   ```

---

## Managing the Service

Use standard systemctl commands to control your FastAPI backend service:
* **Restart the backend**: `sudo systemctl restart fastapi`
* **Stop the backend**: `sudo systemctl stop fastapi`
* **Check live logs (for debugging)**: `sudo journalctl -u fastapi -f`

## Updating Code (Subsequent Deployments)
Whenever you push new changes or models to GitHub, deploy them to your VPS in two commands:
```bash
cd /var/www/plantiq-ai-brain
git pull origin main
sudo ./deployment/vps/deploy.sh
```
