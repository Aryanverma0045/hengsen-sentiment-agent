.PHONY: help setup run test clean lint figures

help:
	@echo "make setup   install dependencies"
	@echo "make run     run the pipeline on the cached sample (mock mode, no keys)"
	@echo "make test    run the test suite"
	@echo "make clean   remove generated artefacts"

setup:
	python3 -m pip install -r requirements.txt

run:
	python3 -m src.pipeline --mode mock

test:
	python3 -m unittest discover -s tests -v

clean:
	rm -rf reports/*.html reports/*.json reports/*.csv reports/figures/*.png data/processed data/cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
