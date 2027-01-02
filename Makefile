.PHONY: test test-perf test-api docs build build-docker build-docker-computer run-docker-computer check-rst install-completions help tauri-dev tauri-build tauri-lint tauri-build-sidecar bundle-webui

# set default shell
SHELL := $(shell which bash)

# src dirs and files
SRCDIRS = gptme tests scripts
SRCFILES_RAW = $(shell find gptme tests -name '*.py' && find scripts -name '*.py' -not -path "scripts/Kokoro-82M/*" -not -path "*/Kokoro-82M/*")

# exclude files, such as uv scripts
EXCLUDES = tests/output scripts/build_changelog.py scripts/generate_sounds.py
SRCFILES = $(shell echo "${SRCFILES_RAW}" | tr ' ' '\n' | grep -v -f <(echo "${EXCLUDES}" | tr ' ' '\n') | tr '\n' ' ')

# radon args
RADON_ARGS = --exclude "scripts/Kokoro-82M/*" --exclude "*/Kokoro-82M/*"

build: ## Build the project (install dependencies)
	uv sync --all-extras

build-docker: ## Build Docker images
	docker build . -t gptme:latest -f scripts/Dockerfile
	docker build . -t gptme-server:latest -f scripts/Dockerfile.server --build-arg BASE=gptme:latest
	docker build . -t gptme-eval:latest -f scripts/Dockerfile.eval
	# docker build . -t gptme-eval:latest -f scripts/Dockerfile.eval --build-arg RUST=yes --build-arg BROWSER=yes

build-docker-computer: ## Build Docker image for gptme-computer
	docker build . -t gptme-computer:latest -f scripts/Dockerfile.computer

run-docker-computer: ## Run gptme-computer container (noVNC on :6080, gptme server on :8080)
	docker run --rm -it \
		-p 6080:6080 \
		-p 8080:8080 \
		-e ANTHROPIC_API_KEY \
		-e OPENAI_API_KEY \
		-e OPENROUTER_API_KEY \
		gptme-computer:latest

build-docker-dev: ## Build Docker image for development
	docker build . -t gptme-dev:latest -f scripts/Dockerfile.dev

build-docker-full: ## Build full Docker images with Rust and Playwright
	docker build . -t gptme:latest -f scripts/Dockerfile
	docker build . -t gptme-eval:latest -f scripts/Dockerfile.eval --build-arg RUST=yes --build-arg PLAYWRIGHT=no

build-server-exe: ## Build gptme-server executable with PyInstaller
	bash ./scripts/build_server_executable.sh

bundle-webui: ## Bundle the modern webui dist into the package (run after `cd webui && npm run build`)
	@if [ ! -d webui/dist ]; then echo "ERROR: webui/dist not found — run 'npm run build' in the webui/ dir first"; exit 1; fi
	mkdir -p gptme/server/webui-dist
	rsync -a --delete webui/dist/ gptme/server/webui-dist/
	@echo "Bundled webui/dist → gptme/server/webui-dist/ ($(ls gptme/server/webui-dist | wc -l) files at top level)"

validate-release-package: ## Verify built packages contain required runtime assets
	python3 scripts/validate_release_package.py dist/*.whl dist/*.tar.gz

# pytest-xdist workers. Every worker re-collects the whole suite (~90s of CPU on
# a GitHub runner), so more workers than cores mostly buys duplicated collection:
# `-n 16` on the 4-vCPU ubuntu-latest runner spent ~10 min collecting before the
# first test ran. `auto` = one worker per physical core if psutil is installed, so 2 on
# that runner, else one per CPU. Override: make test PYTEST_WORKERS=16
PYTEST_WORKERS ?= auto
# A worker that runs out of tests takes some from another one. With xdist's default
# (`load`), one worker got all the slow TUI dialog tests as its last batch, and the
# other sat idle for up to 3.5 minutes at the end of the longest CI shard.
PYTEST_DIST ?= worksteal
PYTEST_TARGETS ?= ${SRCDIRS}
# List of test files for a CI shard, one per line. The plugin that reads it is found
# through `python -m`: a PYTHONPATH would reach every process that a test starts.
PYTEST_SHARD_FILE ?=
JUNIT_XML ?= junit.xml

# Keep perf tests out of xdist because worker contention distorts timings.
test: ## Run fast tests
	@# if SLOW is not set, pass `-m "not slow"` to skip slow tests
	uv run $(if $(PYTEST_SHARD_FILE),python -m )pytest ${PYTEST_TARGETS} -v --log-level INFO --durations=5 \
		$(if $(PYTEST_SHARD_FILE),-p scripts.pytest_shard_filter --shard-file=$(PYTEST_SHARD_FILE)) \
		$(if $(NO_COVERAGE),,--cov=gptme $(if $(COV_CONFIG),--cov-config=$(COV_CONFIG),) $(if $(NO_COV_REPORT),--cov-report=,--cov-report=xml --cov-report=term-missing $(if $(CI),,--cov-report=html))) --junitxml=$(JUNIT_XML) \
		-n $(PYTEST_WORKERS) --dist $(PYTEST_DIST) \
		-m "$(if $(SLOW),$(if $(EVAL),not perf,not eval and not perf),not slow and not eval and not perf)" \
		--timeout 60 --retries 2 --retry-delay 5 \
		$(if $(PROFILE), --profile-svg)

test-perf: ## Run performance tests without xdist worker contention
	@perf_files=$$(python3 scripts/ci_shard_tests.py --perf-files --roots tests --format space); \
	uv run pytest $${perf_files:-tests} -v --log-level INFO --durations=5 --no-cov -n 0 \
		-m "perf$(if $(SLOW),, and not slow)" \
		--timeout 60 --retries 2 --retry-delay 5 --junitxml=junit-perf.xml \
		-o junit_family=legacy

test-api: ## Run only API-dependent tests (requires_api marker)
	@# Collect only the files that name the marker; collecting everything costs minutes
	@files=$$(grep -rl requires_api ${SRCDIRS} --include='test_*.py') || { \
		echo 'No test files containing requires_api found, or file search failed' >&2; exit 1; }; \
	set --; while IFS= read -r file; do set -- "$$@" "$$file"; done <<< "$$files"; \
	uv run pytest "$$@" -v --log-level INFO --durations=5 \
		--cov=gptme --cov-report=xml --cov-report=term-missing --cov-report=html --junitxml=junit.xml \
		-m "requires_api" \
		--timeout 60 --retries 2 --retry-delay 5

eval: ## Run evaluation suite
	uv run gptme-eval

typecheck: ## Run mypy type checking
	uv run mypy ${SRCDIRS} $(if $(EXCLUDES),$(foreach EXCLUDE,$(EXCLUDES),--exclude $(EXCLUDE)))

typecheck-coverage: ## Run mypy type checking with type coverage report (XML for CI + text imprecision summary)
	mkdir -p .mypy_coverage_report
	@status=0; \
	uv run mypy ${SRCDIRS} $(if $(EXCLUDES),$(foreach EXCLUDE,$(EXCLUDES),--exclude $(EXCLUDE))) --cobertura-xml-report .mypy_coverage_report --txt-report .mypy_coverage_report || status=$$?; \
	echo ""; \
	echo "=== Type Coverage Summary ==="; \
	cat .mypy_coverage_report/index.txt; \
	exit $$status

RUFF_ARGS=${SRCDIRS} $(foreach EXCLUDE,$(EXCLUDES),--exclude $(EXCLUDE))

pre-commit:  ## Run pre-commit hooks
	uv run pre-commit run --all-files

lint: ## Run linters
	@# check there is no `ToolUse("python"` in the code (should be `ToolUse("ipython"`)
	! grep -r 'ToolUse("python"' ${SRCDIRS}
	@# check that there are nu uses of tmp_path fixture (see https://github.com/gptme/gptme/issues/709)
	@#! grep -r 'def.*tmp_path[:,)]' ${SRCDIRS} tests/
	@# ruff
	uv run ruff check ${RUFF_ARGS}
	@# pylint (always pass, just output duplicates)
	uv run pylint --disable=all --enable=duplicate-code --exit-zero gptme/

format: ## Format code
	uv run ruff check --fix-only ${RUFF_ARGS}
	uv run ruff format ${RUFF_ARGS}

update-models:
	wayback_url=$$(curl "https://archive.org/wayback/available?url=openai.com/api/pricing/" | jq -r '.archived_snapshots.closest.url') && \
		gptme 'update the model metadata from this page' gptme/models.py gptme/llm_openai_models.py "$${wayback_url}" --non-interactive

precommit: format lint typecheck check-rst  ## Run all pre-commit checks

check-rst:
	@echo "Checking RST files for proper nested list formatting..."
	uv run python scripts/check_rst_formatting.py docs/

check-openapi: ## Validate OpenAPI specification
	@echo "Generating OpenAPI spec..."
	@mkdir -p build
	uv run gptme-server openapi -o build/openapi.json
	@echo "Validating OpenAPI spec..."
	uv run openapi-spec-validator build/openapi.json
	@echo "✅ OpenAPI spec is valid!"

docs/.clean: docs/conf.py
	uv run make -C docs clean
	touch docs/.clean

docs: docs/conf.py docs/*.rst docs/.clean check-rst
	if [ ! -e eval_results ]; then \
		if [ -e eval-results/eval_results ]; then \
			ln -s eval-results/eval_results .; \
		else \
			git fetch origin eval-results --depth=1 && git restore --source=origin/eval-results --worktree -- eval_results || echo "No eval results available; building docs without leaderboard data"; \
		fi \
	fi
	uv run make -C docs html SPHINXOPTS="-W --keep-going"
	uv run python scripts/docs_structure.py docs/_build/html --check
	uv run python scripts/check_docs_assets.py docs/_build/html
	uv run --with fonttools==4.66.1 --with brotli==1.2.1 python scripts/subset_docs_fonts.py --check docs/_build/html

docs-structure: ## Show the built docs' sidebar navigation with each page's headings
	uv run python scripts/docs_structure.py docs/_build/html --headings

docs-linkcheck: docs/conf.py docs/*.rst ## Check docs for dead links (see docs/conf.py linkcheck_ignore)
	python3 scripts/check_docs_repo_links.py
	uv run make -C docs linkcheck

docs-auto:
	make -C docs livehtml

.PHONY: site site-assemble site-check site-check-llms
site: site-assemble  ## Build gptme.org (new landing + Sphinx docs)
	$(MAKE) site-check

# Overlay the prerendered site/next tree, Sphinx HTML, badge, and
# the full media/ tree into site/dist. site/next/dist only ships logo.png and
# icon.svg under media/; README rewrite and existing /media/* URLs need the rest.
# Depend on the builds explicitly so `make -j site` cannot assemble early.
site-assemble: site-next docs
	test -f site/next/dist/index.html
	test -f docs/_build/html/index.html
	rm -rf site/dist
	mkdir -p site/dist
	cp -a site/next/dist/. site/dist/
	cp -a docs/_build/html site/dist/docs
	cp site/badge.svg site/dist/badge.svg
	# Agents look for llms.txt at the site root; Sphinx writes it with absolute links.
	cp docs/_build/html/llms.txt site/dist/llms.txt
	mkdir -p site/dist/media
	cp -a media/. site/dist/media/
	echo "gptme.org" > site/dist/CNAME
	touch site/dist/.nojekyll
	printf 'User-agent: *\nAllow: /\n\nSitemap: https://gptme.org/docs/sitemap.xml\n' > site/dist/robots.txt

site-check: site-check-llms  ## Verify the assembled gptme.org tree before deploy
	test -f site/dist/index.html
	grep -F -q "An AI agent that lives in your terminal" site/dist/index.html
	test -f site/dist/readme/index.html
	grep -F -q "https://gptme.org/media/" site/dist/readme/index.html
	test -f site/dist/stats/index.html
	test -f site/dist/docs/index.html
	test -f site/dist/CNAME
	grep -Fxq "gptme.org" site/dist/CNAME
	test -f site/dist/media/logo.png
	test -f site/dist/media/screenshots/tui.png
	test -f site/dist/downloads/index.html
	grep -F -q "pipx install gptme" site/dist/downloads/index.html
	test -f site/dist/badge.svg
	test -f site/dist/.nojekyll
	grep -Fxq "Sitemap: https://gptme.org/docs/sitemap.xml" site/dist/robots.txt
	# An incremental Sphinx rebuild once shrank the sitemap to one page (docs/conf.py).
	test $$(grep -o "<loc>" site/dist/docs/sitemap.xml | wc -l) -ge 50
	! grep -q 'name="generator" content="pandoc"' site/dist/index.html
	node site/next/scripts/check-assets.mjs site/dist

# Kept separate so the generated-link checks can be tested without building the site.
site-check-llms:
	grep -F -q "](https://gptme.org/docs/" site/dist/llms.txt
	# Every generated Markdown link must remain under the absolute docs URL.
	@if grep -o "]([^)]*" site/dist/llms.txt | grep -v "^](https://gptme[.]org/docs/"; then \
		echo "ERROR: llms.txt contains links outside https://gptme.org/docs/"; exit 1; \
	fi

.PHONY: site-next
site-next:  ## Build the gptme.org landing page (site/next, needs Node 22.12+)
	cd site/next && npm ci && npm run build

version:  ## Bump version using ./scripts/bump_version.sh (interactive)
	@./scripts/bump_version.sh

version-auto:  ## Non-interactive version bump (TYPE=dev|patch|minor)
	@./scripts/bump_version.sh --type $(or $(TYPE),patch)

release-dev:  ## Create a dev pre-release (.devYYYYMMDD) — same as CI scheduled release
	@./scripts/bump_version.sh --type dev
	@make dist/CHANGELOG.md
	@./scripts/publish_release.sh --notes-file dist/CHANGELOG.md

release-patch:  ## Create a stable patch release (x.y.Z+1)
	@./scripts/bump_version.sh --type patch
	@make dist/CHANGELOG.md
	@./scripts/publish_release.sh --notes-file dist/CHANGELOG.md

release-minor:  ## Create a stable minor release (x.Y+1.0)
	@./scripts/bump_version.sh --type minor
	@make dist/CHANGELOG.md
	@./scripts/publish_release.sh --notes-file dist/CHANGELOG.md

# build_changelog.py is vendored in scripts/ (no longer downloaded at build time)
# To update: wget -O scripts/build_changelog.py https://raw.githubusercontent.com/ActivityWatch/activitywatch/ade74fd7636abb2b675591682b4f753e289deb72/scripts/build_changelog.py

.PHONY: dist/CHANGELOG.md
dist/CHANGELOG.md: ./scripts/build_changelog.py
	@# Use clean version if on tagged commit, otherwise use descriptive version
	@UV_VERSION=v$$(uv version --short) && \
	GIT_VERSION=$$(git describe --tags) && \
	if [ "$$UV_VERSION" = "$$GIT_VERSION" ]; then \
		VERSION=$$UV_VERSION; \
	else \
		VERSION=$$GIT_VERSION; \
	fi && \
	make docs/releases/$${VERSION}.md && \
	tail -n +3 docs/releases/$${VERSION}.md > $@  # strip "# vX.Y.Z" page title — the GH release title already shows the version

docs/releases/%.md: ./scripts/build_changelog.py
	@mkdir -p docs/changelog
	# version is the % in the target
	# For stable releases (no .dev suffix), find the previous stable tag to get a cumulative changelog.
	# For dev releases, use the immediately preceding tag (incremental).
	VERSION=$* && \
	if echo "$$VERSION" | grep -qE '\.dev[0-9]+'; then \
		PREV_VERSION=$$(./scripts/get-last-version.sh $${VERSION}); \
	else \
		PREV_VERSION=$$(git tag --sort=-version:refname | grep -v '\.dev' | grep -A 1 "$$VERSION" | tail -n 1); \
	fi && \
		./scripts/build_changelog.py --range $${PREV_VERSION}...$${VERSION} --project-title gptme --org gptme --repo gptme --output $@ --add-version-header

release: version dist/CHANGELOG.md  ## Release new version (interactive)
	# Insert new version at top of changelog toctree
	# Stage changelog and release notes with version bump
	# Amend version commit to include changelog
	# Force-update tag to amended commit
	# Then use shared publish script for push + GH release
	@VERSION=v$$(uv version --short) && \
		echo "Releasing version $${VERSION}"; \
		grep $${VERSION} docs/changelog.rst || (awk '/^   releases\// && !done { \
			print "   releases/'"$${VERSION}"'.md"; \
			done=1; \
		} \
		{print}' docs/changelog.rst > docs/changelog.rst.tmp && \
		mv docs/changelog.rst.tmp docs/changelog.rst) && \
		git add docs/changelog.rst docs/releases/$${VERSION}.md && \
		git commit --amend --no-edit && \
		git tag -f $${VERSION} && \
		echo "✓ Updated commit and tag with changelog" && \
		read -p "Press enter to push and publish" && \
		./scripts/publish_release.sh --notes-file dist/CHANGELOG.md

install-completions: ## Install shell completions (detected shell; COMPLETION_SHELL overrides)
	uv run gptme-util completions $(if $(COMPLETION_SHELL),--shell $(COMPLETION_SHELL),)

clean: clean-docs clean-site clean-test clean-build  ## Clean all build artifacts
	@echo "Cleaned all build artifacts."

clean-site:  ## Clean generated site files
	rm -rf site/dist

clean-docs:  ## Clean generated documentation
	uv run make -C docs clean

clean-test:  ## Clean test logs and outputs
	echo $$HOME/.local/share/gptme/logs/*test-*-test_*
	rm -I $$HOME/.local/share/gptme/logs/*test-*-test_*/*.jsonl || true
	rm --dir $$HOME/.local/share/gptme/logs/*test-*-test_*/ || true

clean-eval:  ## Clean messy leftovers from evals
	rm -rf $$HOME/.local/share/gptme/logs/*/workspace/node_modules || true

clean-build: ## Clean PyInstaller build artifacts
	rm -rf build/ dist/ *.spec.bak

rename-logs:
	./scripts/auto_rename_logs.py $(if $(APPLY),--no-dry-run) --limit $(or $(LIMIT),10)

analyze-compression: ## Analyze compression ratios of conversation logs
	uv run python scripts/analyze_compression.py --limit $(or $(LIMIT),100) $(if $(VERBOSE),-v) $(if $(DETAILED),-d)

tiny:  ## Quick "are we tiny?" summary (LoC + complexity)
	@echo "=== Are we tiny? ==="
	@echo
	@echo "LoC by area:"
	@printf "  Core:    %5d\n" $$(cloc $(FILES_CORE) --csv --quiet | tail -1 | cut -d, -f5)
	@printf "  Tools:   %5d\n" $$(cloc $(FILES_TOOLS) --csv --quiet | tail -1 | cut -d, -f5)
	@printf "  Server:  %5d\n" $$(cloc gptme/server --csv --quiet | tail -1 | cut -d, -f5)
	@printf "  Tests:   %5d\n" $$(cloc tests --csv --quiet | tail -1 | cut -d, -f5)
	@printf "  Total:   %5d\n" $$(cloc ${SRCFILES} --csv --quiet | tail -1 | cut -d, -f5)
	@echo
	@echo "Complexity:"
	@printf "  Avg: %s\n" "$$(uv run radon cc ${SRCFILES} --average --total-average | grep 'Average complexity' | cut -d'(' -f2 | cut -d')' -f1)"
	@printf "  D+ functions: %d\n" $$(uv run radon cc ${SRCFILES} --min D | grep -cE "    [FCM]" || true)
	@printf "  Files >300 SLOC: %d\n" $$(uv run radon raw ${SRCFILES} | awk '/^[^ ]/ {file=$$0} /SLOC:/ {if ($$2 > 300) count++} END {print count+0}')

cloc: cloc-core cloc-tools cloc-server cloc-tests  ## Run cloc to count lines of code

FILES_LLM=gptme/llm/*.py
FILES_TOOLS=gptme/tools/*.py gptme/hooks/*.py gptme/plugins/*.py
FILES_TOOLS_CORE=gptme/tools/base.py gptme/tools/__init__.py gptme/hooks/__init__.py gptme/plugins/__init__.py
FILES_CORE=gptme/*.py $(FILES_LLM) gptme/util/*.py $(FILES_TOOLS_CORE) gptme/lessons/*.py
cloc-core:
	cloc $(FILES_CORE) --by-file --hide-rate --quiet | tail -n +2

cloc-llm:
	cloc $(FILES_LLM) --by-file --hide-rate --quiet | tail -n +2

cloc-tools:
	cloc $(FILES_TOOLS) --by-file --hide-rate --quiet | tail -n +2

cloc-server:
	cloc gptme/server --by-file --hide-rate --quiet | tail -n +2

cloc-tests:
	cloc tests --by-file --hide-rate --quiet | tail -n +2

cloc-eval:
	cloc gptme/eval/**.py --by-file --hide-rate --quiet | tail -n +2

cloc-total:
	cloc ${SRCFILES} --by-file --hide-rate --quiet | tail -n +2

# Code metrics
.PHONY: metrics

metrics:  ## Generate code metrics report
	@echo "=== Code Metrics Summary ==="
	@echo
	@echo "Project Overview:"
	@echo "  Files: $$(find ${SRCDIRS} -name '*.py' | wc -l)"
	@echo "  Total blocks: $$(uv run radon cc ${SRCFILES} --total-average | grep "blocks" | cut -d' ' -f1 | tr -d '\n')"
	@echo "  Average complexity: $$(uv run radon cc ${SRCFILES} --average --total-average | grep "Average complexity" | cut -d'(' -f2 | cut -d')' -f1)"
	@echo
	@echo "Most Complex Functions (D+):"
	@uv run radon cc ${SRCFILES} --min D | grep -v "^$$" | grep -E "^[^ ]|    [FCM].*[DE]" | sed 's/^/  /'
	@echo
	@echo "Largest Files (>300 SLOC):"
	@uv run radon raw ${SRCFILES} | awk '/^[^ ]/ {file=$$0} /SLOC:/ {if ($$2 > 300) printf "  %4d %s\n", $$2, file}' | sort -nr
	@echo
	@make metrics-duplicates

metrics-duplicates:  ## Find duplicated code using jscpd
	@echo "Most Duplicated Files:"
	@npx jscpd gptme/** docs/**.{md,rst} scripts/**.{sh,py} | perl -pe 's/\e\[[0-9;]*m//g'

bench-import:  ## Benchmark import time
	@echo "Benchmarking import time for gptme"
	time uv run python -X importtime -m gptme --model openai --non-interactive 2>&1 | grep "import time" | cut -d'|' -f 2- | sort -n | tail -n 10
	@#time uv run python -X importtime -m gptme --model openrouter --non-interactive 2>&1 | grep "import time" | cut -d'|' -f 2- | sort -n
	@#time uv run python -X importtime -m gptme --model anthropic --non-interactive 2>&1 | grep "import time" | cut -d'|' -f 2- | sort -n

bench-startup:  ## Benchmark startup time (import + full start/exit cycle)
	@# Invoke the venv binaries directly: `uv run` adds wrapper overhead; use
	@# the venv directly for accurate startup measurements.
	@# `< /dev/null` closes stdin so the piped-stdin grace period isn't hit.
	@echo "Benchmarking startup time for gptme"
	@VENV=$$(uv run python -c "import sys, os; print(os.path.dirname(os.path.dirname(sys.executable)))") && \
	hyperfine --warmup 2 -M 10 \
		-n "import gptme.cli.main" "$$VENV/bin/python -c 'from gptme.cli.main import main'" \
		-n "gptme --help" "$$VENV/bin/gptme --help" \
		-n "full start/exit cycle" "$$VENV/bin/gptme '/exit' < /dev/null" \
	|| "$$VENV/bin/gptme" '/exit' < /dev/null || exit 1

bench-headless:  ## Benchmark a headless tool turn against a local streaming stub
	@VENV=$$(uv run python -c "import sys, os; print(os.path.dirname(os.path.dirname(sys.executable)))") && \
	"$$VENV/bin/python" scripts/bench_headless_tool_turn.py --samples 5 --output headless.json

help:  ## Show this help message
	@echo $(MAKEFILE_LIST)
	@echo "gptme Makefile commands:"
	@echo
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'
	@echo
	@echo "Run 'make <command>' to execute a command."

tauri-dev: ## Run gptme-tauri in development mode (hot-reload webui + Tauri window)
	@mkdir -p tauri/bins && TRIPLE=$$(rustc -Vv | grep host | cut -f2 -d' ') && touch "tauri/bins/gptme-server-$${TRIPLE}"
	cd webui && npm install
	cd tauri && npm install && npm run tauri dev

tauri-build: ## Build the gptme-tauri desktop app
	cd webui && npm install && npm run build
	cd tauri && npm install && \
	if [ "$$(uname)" = "Linux" ]; then \
		./scripts/build-appimage.sh; \
	else \
		npm run tauri build; \
	fi

tauri-lint: ## Run Rust fmt + clippy on tauri/src-tauri
	cd tauri/src-tauri && cargo fmt -- --check && cargo clippy -- -D warnings

tauri-build-sidecar: ## Build the gptme-server sidecar binary for bundling
	bash tauri/scripts/build-sidecar.sh

build-docker-github-bot: ## Build Docker image for GitHub bot
	docker build . -t gptme-github-bot:latest -f scripts/Dockerfile.github-bot

test-github-bot: build-docker-github-bot ## Test GitHub bot with dry run
	@echo "Testing GitHub bot (dry run mode)..."
	docker run --rm \
		-e GITHUB_TOKEN="${GITHUB_TOKEN}" \
		-e GITHUB_REPOSITORY="gptme/gptme" \
		-e DRY_RUN=1 \
		gptme-github-bot:latest \
		--issue 1 --comment-body "@gptme What is gptme?" --dry-run
