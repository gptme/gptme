# Build the modern web UI separately so the Python package serves it by default.
FROM node:20-slim AS webui-builder
WORKDIR /app/webui
COPY webui/package.json webui/package-lock.json ./
COPY scripts/check_npm_optional_deps.cjs /tmp/
# npm ci exits 0 when an optional native package fails to download, and the
# build then dies on a missing .node binary. Reinstall once if one is missing.
RUN npm ci && { node /tmp/check_npm_optional_deps.cjs \
    || { echo "Reinstalling after an incomplete npm ci" && npm ci \
         && node /tmp/check_npm_optional_deps.cjs; }; }
COPY webui/ ./
# audio.ts bundles the canonical chime from the repo's media/ dir (../media from webui/).
COPY media/chime.wav /app/media/chime.wav
RUN npm run build

# Build stage
FROM python:3.12-slim AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the resolver/build frontend (Hatchling is the build backend).
RUN pip install --no-cache-dir uv

# Copy files needed for building wheel
COPY pyproject.toml uv.lock README.md ./
COPY gptme gptme/
COPY --from=webui-builder /app/webui/dist gptme/server/webui-dist/

# Export locked dependencies without the local project: the runtime installs its wheel.
RUN uv export --frozen --no-hashes --no-dev --no-emit-project -o requirements.txt && \
    uv export --frozen --no-hashes --no-dev --no-emit-project --extra server -o requirements-server.txt && \
    uv export --frozen --no-hashes --no-dev --no-emit-project --extra browser -o requirements-browser.txt && \
    uv build

# Final stage
FROM python:3.12-slim

# Install runtime dependencies and GitHub CLI
# Note: gpg is only needed for keyring verification, removed after install
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    tmux \
    curl \
    pandoc \
    gpg \
    pipx \
    && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg | dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg \
    && chmod go+r /usr/share/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" | tee /etc/apt/sources.list.d/github-cli.list > /dev/null \
    && apt-get update \
    && apt-get install -y --no-install-recommends gh \
    && apt-get purge -y gpg \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Install Node.js 20 (Claude Code CLI requires >= 18; pin to 20.x for reproducibility)
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Install Claude Code CLI for cross-harness evaluation
# Uses ANTHROPIC_API_KEY env var (passed at runtime via -e flag)
RUN npm install -g @anthropic-ai/claude-code@2.1.80

WORKDIR /app

# Copy wheel and requirements, then install
COPY --from=builder /app/dist/gptme-*.whl /app/requirements*.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt /tmp/gptme-*.whl && rm /tmp/gptme-*.whl

# Create non-root user and workspace
RUN useradd -m appuser && \
    mkdir /workspace && \
    chown -R appuser:appuser /workspace

USER appuser
RUN pipx ensurepath

# pipx ensurepath is not working for the entrypoint which bypasses bash
# so if we want to extend Dockerfile with pipx-installed entrypoints,
# we need to manually add the pipx bin directory to PATH.
# Priority to the system PATH to avoid overriding of system commands/entrypoint.
ENV PATH="${PATH}:/home/appuser/.local/bin"

RUN git config --global user.name "gptme.ai"
RUN git config --global user.email "noreply@gptme.ai"

WORKDIR /workspace

ENTRYPOINT ["gptme"]
