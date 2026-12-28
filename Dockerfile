FROM python:3.14-slim

WORKDIR /app

# Set Indian Standard Time and unbuffered live stdout logs
ENV TZ=Asia/Kolkata \
    PYTHONUNBUFFERED=1

# Install Python dependencies first (maximizes Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy agent source code and skill prompts
COPY Agent/ ./Agent/
COPY skills/ ./skills/

# Run the trading agent CLI directly (reads WATCHLIST from .env when no args passed)
ENTRYPOINT ["python", "Agent/agent_assembler.py"]
CMD []
