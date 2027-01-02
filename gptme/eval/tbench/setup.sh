#!/bin/bash
# Setup script for gptme inside a Terminal-Bench container.
# Installs gptme into an isolated venv.
#
# Environment variables:
#   GPTME_VERSION  Pin to a specific git ref (branch, tag, or commit SHA).
#                  Defaults to "master". Set to a tagged release or commit SHA
#                  for reproducible benchmark runs, e.g. GPTME_VERSION=v0.22.0

# terminal-bench runs this as `source install-agent.sh || echo INSTALL_FAIL_STATUS`,
# in the shell that gptme is started from afterwards. Bash ignores `set -e` on the
# left of `||`, and it would stay on in that shell. So the work is done in a child
# bash, which stops at the first error and reports it.
bash -euo pipefail -c '
GPTME_VERSION="${GPTME_VERSION:-master}"

# Install system dependencies
apt-get update -q
apt-get install -y --no-install-recommends python3 python3-pip python3-venv git

# Create venv and install uv inside it (no system package changes required)
python3 -m venv /opt/gptme-venv
/opt/gptme-venv/bin/pip install --quiet uv

# Install gptme via uv (fast, reproducible). The venv is not activated, so name it.
/opt/gptme-venv/bin/uv pip install --python /opt/gptme-venv/bin/python \
    "gptme @ git+https://github.com/gptme/gptme.git@${GPTME_VERSION}"

# Make gptme available globally
ln -sf /opt/gptme-venv/bin/gptme /usr/local/bin/gptme

# Verify
gptme --version
echo "gptme setup complete."
'
