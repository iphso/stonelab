FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# gmsh's wheel links X11/GL libraries even headless (the EM tests mesh with it)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglu1-mesa libgomp1 libxrender1 libxcursor1 libxft2 libxinerama1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
# cluster paths and pins (stonelab.cluster reads cluster/versions.sh)
COPY cluster ./cluster

RUN python -m pip install --upgrade pip \
    && python -m pip install -e ".[dev,ehd,em]"

EXPOSE 8000

CMD ["python", "-m", "http.server", "8000", "--directory", "artifacts"]

