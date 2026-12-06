FROM python:3.12.3-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY tests ./tests
COPY Makefile README.md ./
# Default: run the end-to-end demo on the sample evaluation workload (100k bonds, < 3 min)
CMD ["python", "-m", "yubi_bond", "run", "--out", "/app/out"]
