FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ADRIANSERVE_DATA_DIR=/data \
    ADRIANSERVE_AUTO_PASSWORD=1

RUN useradd --create-home --uid 10001 adrianserve && \
    mkdir -p /app /data && \
    chown -R adrianserve:adrianserve /app /data

WORKDIR /app

COPY pyproject.toml README.md LICENSE NOTICE THIRD_PARTY_NOTICES.md ./
COPY adrianserve ./adrianserve
COPY schema ./schema
COPY recipes ./recipes

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

USER adrianserve

EXPOSE 8088
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8088/api/v1/status', timeout=3)" || exit 1

ENTRYPOINT ["adrianserve"]
CMD ["up", "--host", "0.0.0.0", "--port", "8088", "--data-dir", "/data"]
