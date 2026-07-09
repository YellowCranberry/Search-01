# Use the official Python lightweight image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Set environment variables
# 1. Prevent Python from writing .pyc files
# 2. Ensure console output is not buffered by Docker
# 3. Tell HuggingFace (sentence-transformers) to store models inside /app so it doesn't try to write to restricted system folders
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

# Install system dependencies (required for building some Python packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file and install dependencies
# We do this BEFORE copying the rest of the code to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Expose the port FastAPI will run on
EXPOSE 8000

# Command to run the production server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
