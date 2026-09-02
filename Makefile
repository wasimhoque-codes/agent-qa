.PHONY: install benchmark runner test prepare analyse

install:
	python3.11 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements.lock
	.venv/bin/python -m pip install --no-build-isolation --no-deps -e .

benchmark:
	git clone --depth 1 https://github.com/jkoppel/QuixBugs.git data/QuixBugs

runner:
	docker build -f docker/Dockerfile.runner -t agentqa-lite-runner:py311 .

test:
	.venv/bin/python -m pytest

prepare:
	.venv/bin/agentqa-lite prepare

analyse:
	.venv/bin/agentqa-lite analyse
