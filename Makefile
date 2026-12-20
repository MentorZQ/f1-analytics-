# Everything here is free: no API key, no network, no model call.
#
#   make setup     create .venv and install the dependencies
#   make eval-free run the test suite and the answer checks over the saved examples
#   make preview Q="why did russell beat hamilton at barcelona"   show what the model would be given
#
# Tests and previews work on a copy of the Chroma store, so your git tree stays clean.

VENV   ?= .venv
PY     := $(VENV)/bin/python
STORE  := RAG_data_layers/chroma_store

.PHONY: setup eval-free test checks preview

setup: $(VENV)/.installed

$(VENV)/.installed: requirements_core.txt requirements_evals.txt
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -q -r requirements_core.txt -r requirements_evals.txt
	touch $@

eval-free: test checks

# The unit and integration tests (no ANTHROPIC_API_KEY needed). CHROMA_PATH points at a throwaway copy of the store.
test: setup
	@tmp=$$(mktemp -d) && cp -R $(STORE) $$tmp/store && \
	env -u ANTHROPIC_API_KEY CHROMA_PATH=$$tmp/store $(PY) -m pytest -q tests; \
	status=$$?; rm -rf $$tmp; exit $$status

# The code checks (number grounding, reversed winners, overclaiming, ...) run over the saved example answers.
checks: setup
	env -u ANTHROPIC_API_KEY $(PY) -m evals.run_checks

preview: setup
	@test -n "$(Q)" || (echo 'usage: make preview Q="your question"'; exit 1)
	env -u ANTHROPIC_API_KEY $(PY) scripts/preview_context.py "$(Q)"
