# CPU demo image: synthetic data, the rule and boosted-tree models, app and HTTP service.
# The optional neural models are not included.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app
ENV OMP_NUM_THREADS=2 UV_COMPILE_BYTECODE=1 UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY .streamlit ./.streamlit
RUN uv sync --locked

# Build the demo run into the image, so starting a container never trains a model.
RUN useradd --create-home app && mkdir artifacts && chown app artifacts
USER app
RUN .venv/bin/transaction-risk demo --no-serve

EXPOSE 8501 8001
# Healthy when either the application (the default command) or the HTTP service answers.
HEALTHCHECK --interval=10s --timeout=8s --start-period=30s --retries=3 CMD [".venv/bin/python", "-c", "\
import urllib.request as u\n\
for url in ('http://127.0.0.1:8501/_stcore/health', 'http://127.0.0.1:8001/health'):\n\
    try:\n\
        u.urlopen(url, timeout=3); raise SystemExit(0)\n\
    except OSError:\n\
        pass\n\
raise SystemExit(1)"]
# Neither the app nor the service authenticates anyone: publish to the host's loopback only,
# for example `docker run -p 127.0.0.1:8501:8501 transaction-risk-lab`.
CMD [".venv/bin/transaction-risk", "demo", "--host", "0.0.0.0"]
