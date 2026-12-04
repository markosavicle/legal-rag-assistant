# Shortcuts for the safety net. On Windows without make, run the commands after each colon line.
.PHONY: test up preflight check

test:
	python -m pytest -q

up:
	docker compose up -d --build

# Runs inside the API container, so it uses the same DATABASE_URL and API_KEY as the API.
preflight:
	docker compose exec api python -m scripts.preflight_check

check: test up preflight
