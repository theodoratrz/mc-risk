# mc-risk in a container: builds the library, runs the whole test suite, and
# installs the headers, the CMake package (find_package(mcr)) and the tools
# (mcr_risk, mcr_calibrate, mcr_cli) into an image with a compiler, ready to
# build against.
#
#   docker build -t mc-risk .
#   docker run --rm mc-risk                          # mcr_cli: MC vs Black-Scholes
#   docker run --rm mc-risk mcr_risk single /usr/local/share/mcr/examples/fx-book.job
#
# --build-arg OPENMP=ON builds the OpenMP backend too (GCC's libgomp).

FROM ubuntu:24.04 AS build
ARG OPENMP=OFF
RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ cmake ninja-build git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DMCR_BUILD_BENCH=OFF -DMCR_OPENMP=${OPENMP} \
    && cmake --build build \
    && ctest --test-dir build --output-on-failure \
    && cmake --install build --prefix /opt/mcr \
    && mkdir -p /opt/mcr/share/mcr \
    && cp -r examples data LICENSE CITATION.cff /opt/mcr/share/mcr/

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/mcr /usr/local
WORKDIR /work
CMD ["mcr_cli"]
