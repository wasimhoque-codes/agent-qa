# AgentQA

In the dissertation this system is referred to as AgentQA; the implementation retains the historical identifier `agentqa_lite`, which is hash-frozen.


## Install

Prerequisites are Python 3.11.14, Git, and Docker with a running daemon.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
git clone --depth 1 https://github.com/jkoppel/QuixBugs.git data/QuixBugs
docker build -f docker/Dockerfile.runner -t agentqa-lite-runner:py311 .
```


```bash
export OPENAI_API_KEY='...'
```

## Commands

### 1. Prepare the benchmark

```bash
.venv/bin/agentqa-lite prepare \
  --quixbugs-dir data/QuixBugs \
  --output data/task_manifest.json
```


### 2. Run or resume the experiment

```bash
.venv/bin/agentqa-lite run \
  --manifest data/task_manifest.json \
  --quixbugs-dir data/QuixBugs \
  --replicates 3 \
  --budget-usd 15 \
  --project-calls data/project_calls.jsonl
```

## Verification

```bash
.venv/bin/python -m pytest
.venv/bin/python -m coverage run -m pytest
.venv/bin/python -m coverage report
```