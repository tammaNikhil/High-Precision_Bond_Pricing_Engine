PY ?= python3
VENV := .venv
VPY := $(VENV)/bin/python
export PYTHONPATH := src

.PHONY: run test quote docker-run clean

# self-bootstrapping: creates a private virtualenv and installs the pinned requirements once
$(VENV)/.ready: requirements.txt
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install --quiet --disable-pip-version-check -r requirements.txt
	touch $@

run: $(VENV)/.ready   ## full end-to-end demo (100k synthetic bonds) -> out/results.json
	$(VPY) -m yubi_bond run --out out

test: $(VENV)/.ready  ## full automated suite (unit, edge-case, invariant)
	$(VPY) -m unittest discover -s tests -t . -v

quote: $(VENV)/.ready ## price one bond from the CLI
	$(VPY) -m yubi_bond quote --coupon 8 --freq 2 --issue 2023-01-15 --maturity 2030-01-15 \
	  --settle 2026-06-30 --yield 7.5 --daycount ACT/ACT-ICMA

docker-run: ## containerised one-command run (needs only Docker)
	docker build -t yubi-bond . && docker run --rm yubi-bond

clean:
	rm -rf $(VENV) out
