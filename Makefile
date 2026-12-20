.PHONY: install test lint format run docker

install:
	python -m pip install "requests>=2.31,<3" "scikit-learn>=1.3,<2" "pytest>=7.4,<9" "jsonschema>=4.20,<5" -r requirements-dev.txt
	python -m pip install -e .

test:
	python -m pytest -q

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

run:
	pigeonbench --help

docker:
	docker build -t archive-ocr-evidence-retrieval .
	docker run --rm archive-ocr-evidence-retrieval
