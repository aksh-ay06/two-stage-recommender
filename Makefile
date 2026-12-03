# Common tasks. Python commands assume an activated virtualenv (see README).
.PHONY: install lint test artifacts eval serve loadtest image compose

install:
	pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements.txt -r requirements-dev.txt

lint:
	ruff check .

test:
	pytest -q

# Needs data/ (auto-downloaded) and the seed-44 two-tower weights: `python run_pipeline.py --seed 44`.
artifacts:
	python -m serving.build_artifacts --run last_k_minr1_seed44 --out artifacts

eval:
	python -m serving.evaluate_served

serve:
	uvicorn serving.app:app --port 8000 --workers 2

loadtest:
	python loadtest/run.py --host http://localhost:8000 --levels 1 4 16 32 --duration 40

image:
	docker build -t recommender .

compose:
	docker compose up --build
