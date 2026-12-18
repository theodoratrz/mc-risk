# One image for the shard workers and the coordinator: mcr_risk built from this
# repository, plus the mcrpipe package. Build from the repository root:
#   docker build -f pipeline/Dockerfile .
# Every worker and the merge must run the same build: shard files carry the
# build's FMA setting, and a merge refuses files from a build that rounds
# differently. The default (no -march=native) runs on any x86-64 or arm64 CPU.

FROM python:3.13-slim AS engine
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake make \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY cmake cmake
COPY include include
COPY src src
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMCR_BUILD_TESTS=OFF -DMCR_BUILD_BENCH=OFF \
    && cmake --build build -j "$(nproc)" --target mcr_risk

FROM python:3.13-slim
WORKDIR /app
COPY pipeline/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=engine /src/build/mcr_risk /usr/local/bin/mcr_risk
COPY pipeline/db db
COPY pipeline/mcrpipe mcrpipe
COPY pipeline/jobs jobs
# The price history the backtest runs on (coordinator backtest).
COPY data/fx data/fx
ENV PYTHONUNBUFFERED=1 MCR_RISK=/usr/local/bin/mcr_risk
CMD ["python", "-m", "mcrpipe.worker", "pull"]
