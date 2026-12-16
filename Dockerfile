FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN pip install --upgrade pip setuptools wheel

# Install CPU-only PyTorch first to avoid CUDA bloat
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install ".[serving]" --no-deps || pip install . --no-deps
RUN pip install \
    "numpy>=2.0,<3" \
    "pandas>=2.1,<3" \
    "scikit-learn>=1.5,<2" \
    "xarray>=2024.1" \
    "zarr>=2.17,<3" \
    "numcodecs>=0.12" \
    "pyarrow>=14" \
    "matplotlib>=3.8" \
    "statsmodels>=0.14.4" \
    "lightgbm>=4.5,<5" \
    "httpx>=0.27" \
    "fastapi>=0.115,<1" \
    "uvicorn[standard]>=0.30,<1" \
    "pydantic>=2.9,<3" \
    "prometheus-client>=0.21,<1"


FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

RUN groupadd --gid 10001 earthcast && \
    useradd --uid 10001 --gid earthcast --shell /usr/sbin/nologin --no-create-home earthcast

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin/uvicorn /usr/local/bin/uvicorn
COPY --from=builder /usr/local/bin/earthcast-serve /usr/local/bin/earthcast-serve
COPY src ./src

RUN mkdir -p /app/runtime/monitoring && chown -R earthcast:earthcast /app

USER earthcast

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3)" || exit 1

CMD ["uvicorn", "earthcast.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
