# Meeting Transcriber Dockerfile
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama (optional - can be run separately)
# RUN curl -fsSL https://ollama.ai/install.sh | sh

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p data/raw_audio data/segments data/transcripts data/summaries data/cache logs

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV HF_AUTH_TOKEN=""

# Expose ports (if needed for API)
# EXPOSE 8000

# Default command
CMD ["python", "pipelines/run_meeting_transcriber.py", "--help"]
