PYTHON := .venv/bin/python

.PHONY: install model api ui test eval

install:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

model:
	ollama pull qwen2.5-coder:7b
	ollama pull mistral:7b

api:
	$(PYTHON) -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

ui:
	$(PYTHON) -m streamlit run frontend/app.py

test:
	$(PYTHON) -m pytest tests/ -v

eval:
	$(PYTHON) scripts/eval_codegen.py mistral:7b qwen2.5-coder:7b
