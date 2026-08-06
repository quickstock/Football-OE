PYTHON := /opt/homebrew/bin/python3.11
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: venv test data backbone backbone-compare paoe daoe validation export clean-processed help

help:
	@grep -E '^[a-z-]+:.*?##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

venv: ## create the pinned virtualenv
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet -r requirements.txt
	$(PY) -c "import socceraction.spadl; print('socceraction OK')"

test: ## run the offline test suite
	$(VENV)/bin/pytest

data: ## fetch raw data and build all processed tables
	$(PY) data/fetch_statsbomb.py
	$(PY) data/fetch_wyscout.py
	$(PY) models/build_spadl.py
	$(PY) models/build_team_style.py
	$(PY) models/build_player_base.py

backbone: ## fit the possession-value backbone (xT + VAEP) and score the corpus
	$(PY) data/fetch_reference.py
	$(PY) models/train_xt.py
	$(PY) models/build_vaep_features.py
	$(PY) models/train_vaep.py
	$(PY) models/score_actions.py
	$(PY) models/backbone_drift.py

backbone-compare: ## measure whether holding off-distribution matches out of the fit helps
	$(PY) models/backbone_compare.py

paoe: ## build the PAOE layer (progression aggregates, model, player-season table)
	$(PY) models/build_progression.py
	$(PY) models/build_wyscout_player_base.py
	$(PY) models/train_paoe.py
	$(PY) models/build_paoe.py

daoe: ## build the DAOE layer (defensive actions over expected)
	$(PY) models/build_defensive_events.py
	$(PY) models/build_defensive.py
	$(PY) models/train_daoe.py
	$(PY) models/build_daoe.py

validation: ## persist the validation figures the papers and the site quote
	$(PY) models/validation_metrics.py
	$(PY) models/independence_metrics.py

export: ## export static JSON for the Next.js frontend into app/data/
	$(PY) models/export_app_data.py

figures: ## regenerate the manuscript figures from committed artifacts
	$(PY) paper/make_figures.py

clean-processed: ## delete derived tables, keep raw downloads
	rm -rf data/processed
