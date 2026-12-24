FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
WORKDIR /srv/pilot
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[platform]" && mkdir -p data/processed && chown 65532:65532 data/processed
USER 65532:65532
EXPOSE 8002
HEALTHCHECK --interval=15s --timeout=3s CMD ["python","-c","import urllib.request;urllib.request.urlopen('http://localhost:8002/healthz',timeout=2)"]
CMD ["python","-m","uvicorn","aislepilot.main:app","--host","0.0.0.0","--port","8002"]
