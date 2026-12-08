# GaleCFD v1.8 Headless GPU Worker & Batch CLI Container (Vulkan / Mesa lavapipe)
FROM rust:1.86-bookworm AS builder
WORKDIR /src
COPY . .
RUN cargo build --release -p galecfd-cli -p galecfd-ffi

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libvulkan1 mesa-vulkan-drivers ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/target/release/galecfd-cli /usr/local/bin/galecfd-cli
COPY --from=builder /src/target/release/libgalecfd_ffi.so /usr/local/lib/libgalecfd_ffi.so
RUN ldconfig
EXPOSE 8088
ENTRYPOINT ["galecfd-cli"]
CMD ["--serve-rpc", "0.0.0.0:8088"]
