# Use official lightweight Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000

# Install system dependencies (libgomp1 is required for XGBoost/Scikit-Learn parallel computing)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /app/
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Create models directory
RUN mkdir -p /app/trained_models

# Copy the rest of the application code
COPY . /app/

# Expose the API port
EXPOSE 8000

# Run using Uvicorn directly in production to minimize memory overhead.
# This avoids Gunicorn worker overhead and keeps memory usage well under 512MB at boot.
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
