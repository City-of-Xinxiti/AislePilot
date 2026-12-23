FROM python:3.12-slim
WORKDIR /srv/pilot
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[platform]" && mkdir -p data/processed && chown 65532:65532 data/processed
USER 65532:65532
EXPOSE 8002
HEALTHCHECK --interval=15s --timeout=3s CMD ["python","-c","import urllib.request;urllib.request.urlopen('http://localhost:8002/healthz',timeout=2)"]
CMD ["python","-m","uvicorn","aislepilot.main:app","--host","0.0.0.0","--port","8002"]
