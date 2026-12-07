# BuildKit. build_image.sh supplies a verified immutable NGC PyTorch or compatible base.
ARG BASE_IMAGE_REF
FROM ${BASE_IMAGE_REF}
ARG BASE_IMAGE_TAG
ARG BASE_IMAGE_DIGEST
LABEL org.opencontainers.image.base.name=${BASE_IMAGE_TAG} org.opencontainers.image.base.digest=${BASE_IMAGE_DIGEST}

# Tools are infrequently updated. The staged context includes no experiment code.
COPY tool/ /opt/llm/tool/
WORKDIR /opt/llm
# Bind-mount inputs so wheelhouse contents do not bloat runtime layers.
# All Python changes occur in this derived image using the base interpreter.
RUN --network=none --mount=type=bind,source=manifest,target=/inputs,readonly \
    --mount=type=bind,source=artifacts,target=/wheels,readonly \
    --mount=type=cache,target=/var/cache/llm-uv,sharing=locked \
    PYTHONNOUSERSITE=1 UV_CACHE_DIR=/var/cache/llm-uv python3 /opt/llm/tool/install_image.py

# Launchers can use the recorded training interpreter without environment resolution.
ENV PATH="/opt/llm/bin:${PATH}" UV_NO_SYNC=1 PYTHONNOUSERSITE=1
CMD ["/bin/bash"]
