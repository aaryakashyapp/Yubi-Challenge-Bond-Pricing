DOCKER_PATH := $(PATH):/Applications/Docker.app/Contents/Resources/bin
DOCKER := $(shell PATH="$(DOCKER_PATH)" command -v docker)

IMAGE_RUNTIME := bondengine:runtime
IMAGE_TEST := bondengine:test
DATA_DIR ?= data/sample
ABS_DATA_DIR := $(abspath $(DATA_DIR))

.PHONY: build build-test run test bench local-run clean

build:
	PATH="$(DOCKER_PATH)" $(DOCKER) build --target runtime -t $(IMAGE_RUNTIME) .

build-test:
	PATH="$(DOCKER_PATH)" $(DOCKER) build --target test -t $(IMAGE_TEST) .

run: build
	PATH="$(DOCKER_PATH)" $(DOCKER) run --rm -v "$(ABS_DATA_DIR)":/input:ro $(IMAGE_RUNTIME) python -m bondengine.cli --data-dir /input

test: build-test
	PATH="$(DOCKER_PATH)" $(DOCKER) run --rm $(IMAGE_TEST)

bench: build
	PATH="$(DOCKER_PATH)" $(DOCKER) run --rm $(IMAGE_RUNTIME) python scripts/benchmark.py

local-run:
	PYTHONPATH=src python3 -m bondengine.cli --data-dir "$(DATA_DIR)"

clean:
	rm -rf __pycache__ .pytest_cache .hypothesis out
	find src tests -name "__pycache__" -type d -exec rm -rf {} +
