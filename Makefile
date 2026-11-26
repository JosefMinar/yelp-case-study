.PHONY: setup lint format test pipeline report lab
RUN = mise exec -- uv run

setup:      ## install Python 3.12 and all dependencies into .venv
	mise install && mise exec -- uv sync

lint:       ## check style and common mistakes
	$(RUN) ruff check . && $(RUN) ruff format --check .

format:     ## fix style automatically
	$(RUN) ruff check --fix . && $(RUN) ruff format .

test:       ## run the unit tests on small in-memory data
	$(RUN) pytest -q

pipeline:   ## raw JSON -> bronze -> silver -> gold
	$(RUN) python -m yelp_case.pipeline.run

report:     ## data statistics and data quality report -> reports/data_report.html
	$(RUN) python -m yelp_case.report.build

lab:        ## open Jupyter Lab in this project
	$(RUN) --with jupyterlab jupyter lab
