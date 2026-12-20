# =============================================================================
# Makefile: one short command for every common task.
#   make help    -> list all commands
#
# Each block is a TARGET:
#   name: ## description
#   <TAB>command to run          (must be a TAB, not spaces!)
#
# We add targets as the days go: data (Day 2), train (Day 5),
# pipeline (Day 7), api (Day 15), eval (Day 11/14) ...
# =============================================================================

# NOTE: .PHONY = "these names are commands, not files".
# Without it, if a file called "test" ever existed, `make test` would
# think "test is already built" and do NOTHING.
.PHONY: help install hooks lint format test check up down logs clean data train

# The first target is the default: plain `make` runs `make help`.
# It finds every line with "##" in this file and prints a neat list.
help: ## Show all commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'
# "@" at the start = don't print the command itself, only its output.
# "$$1" = a literal $1 for awk ($ alone means a Make variable).

# --- Setup -------------------------------------------------------------------
install: ## Install all dependencies (incl. dev tools) from uv.lock
	uv sync

hooks: ## Install the git pre-commit hooks (run once per clone)
	uv run pre-commit install

# --- Code quality ------------------------------------------------------------
lint: ## Check code style and common bugs (does not change files)
	uv run ruff check src tests
	uv run ruff format --check src tests

format: ## Auto-fix style and formatting
	uv run ruff check --fix src tests
	uv run ruff format src tests

test: ## Run the test suite
	uv run pytest

# NOTE: one command that CI also runs. If `make check` passes on your
# laptop, it should pass in CI too: same commands, same lockfile.
# "check: lint test" = run lint first, then test. If lint fails, make stops.
check: lint test ## Lint + test (what CI runs)

# --- Services (Postgres + MLflow in Docker) ---------------------------------
up: ## Start Postgres + MLflow in the background
	docker compose up -d
	@echo "MLflow:   http://localhost:5001"
	@echo "Postgres: localhost:5434"

down: ## Stop services (data is kept in volumes)
	docker compose down

logs: ## Follow service logs (Ctrl+C to exit)
	docker compose logs -f

# --- Cleanup -----------------------------------------------------------------
clean: ## Remove caches (safe: never touches data/ or .venv)
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +

data: ## Rebuild bronze + silver + gold from the raw CSVs (~5 min)
	uv run python -m discom_ai.data.ingest
	uv run python -m discom_ai.data.clean
	uv run python -m discom_ai.data.hierarchy
	uv run python -m discom_ai.data.inject_theft
	uv run python -m discom_ai.data.build_gold

train: ## Train both models, forecast the next 7 days, rank homes by theft risk (needs: make up)
	uv run python -m discom_ai.models.forecast.train
	uv run python -m discom_ai.models.forecast.predict
	uv run python -m discom_ai.models.anomaly.train
	uv run python -m discom_ai.models.anomaly.score
