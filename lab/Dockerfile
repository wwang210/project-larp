# Tesserack lab — GBA (mGBA) experiment environment.
#
# The `mgba` PyPI wheel is a thin cffi binding: it does NOT bundle the native
# library, so libmgba.so.0.10 must come from the distro. Wheels exist only for
# cp310/cp311 on Linux/macOS, which is why the lab runs in a container on Windows.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Native mGBA shared library (provides libmgba.so.0.10) + runtime deps.
RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends libmgba0.10t64 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# GBA emulator bindings. pygba pulls gymnasium/numpy/pygame.
RUN pip install --no-cache-dir mgba pygba

# Existing lab dependencies, minus pyboy (Game Boy only — replaced by mGBA).
COPY requirements.txt /tmp/lab-requirements.txt
RUN grep -viE '^\s*pyboy' /tmp/lab-requirements.txt > /tmp/reqs.txt \
    && pip install --no-cache-dir -r /tmp/reqs.txt

# WebSocket bridge to the browser app (RemoteLabView connects here).
EXPOSE 8765

CMD ["bash"]
