FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
# The secret is optional, for networks with their own certificate authority.
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv sync --system-certs --locked --no-dev --no-install-project
COPY src src
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv sync --system-certs --locked --no-dev --no-editable

FROM python:3.12-slim
# LightGBM needs OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY configs configs
RUN useradd --uid 1000 app && mkdir -p data/processed artifacts && chown -R app data artifacts
USER app
ENV PATH=/app/.venv/bin:$PATH
# Any pipeline step runs in this image: `docker run IMAGE build ...`. Data and artifacts come as volumes.
ENTRYPOINT ["session-recommender"]
CMD ["serve", "--host", "0.0.0.0"]
