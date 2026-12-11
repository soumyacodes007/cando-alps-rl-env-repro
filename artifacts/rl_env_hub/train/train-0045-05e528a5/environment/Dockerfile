FROM python:3.13-slim

RUN pip install --no-cache-dir \
    "shapely==2.2.0" \
    "networkx==3.7" \
    "numpy==2.5.5" \
    "scipy==1.18.1" \
    "matplotlib==3.11.2" \
    "pydantic==2.14.4" \
    "tqdm==4.70.1"

# Non-root agent (task.toml: [agent] user = "agent"). /app and site-packages stay root-owned.
RUN useradd --create-home --uid 1000 --shell /bin/bash agent \
 && mkdir -p /workspace \
 && chown agent:agent /workspace

ENV PYTHONPATH="/app:/app/cando_src"
WORKDIR /workspace

COPY cando_src /app/cando_src
COPY cando_harness_lite /app/cando_harness
COPY instance.json /app/instance.json
RUN chmod -R a+rX,go-w /app
