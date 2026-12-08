# One image for the pipeline, the Dagster UI and the Dagster daemon.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DAGSTER_HOME=/opt/dagster/home DBT_SEND_ANONYMOUS_USAGE_STATS=false

WORKDIR /app
COPY requirements.txt requirements-orchestration.txt ./
RUN pip install -r requirements-orchestration.txt

COPY pyproject.toml ./
COPY src ./src
COPY dbt ./dbt
COPY config ./config
COPY orchestration ./orchestration
RUN pip install --no-deps -e . && mkdir -p $DAGSTER_HOME
COPY docker/dagster.yaml docker/workspace.yaml $DAGSTER_HOME/

# /data is created here so the named volume starts out owned by the `lake` user.
RUN useradd --create-home --uid 1000 lake && mkdir -p /data && chown -R lake /app /data $DAGSTER_HOME
USER lake
