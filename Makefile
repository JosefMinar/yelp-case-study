.PHONY: setup lint format test pipeline report train evaluate all lab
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

train:      ## fit the baseline and the text model -> models/sentiment.joblib
	$(RUN) python -m yelp_case.model.train

evaluate:   ## score on validation and test -> reports/model_card.md, metrics.json, errors.csv
	$(RUN) python -m yelp_case.model.evaluate

all: pipeline report train evaluate

lab:        ## open Jupyter Lab in this project
	$(RUN) --with jupyterlab jupyter lab

# ---- Part 3: Kubernetes (needs Docker; kind and kubectl come from mise) ----
.PHONY: images cluster deploy rollout-demo cluster-down
K = mise exec --

images:        ## build both images; the model image needs models/sentiment.joblib (make train)
	docker build -f apps/model/Dockerfile -t sentiment-model:v1 .
	docker build -f apps/web/Dockerfile -t sentiment-web:v1 .

cluster:       ## create the 3-node cluster (1 control plane + 2 workers)
	$(K) kind create cluster --config k8s/kind-cluster.yaml
	$(K) kubectl get nodes

deploy: images ## load the images into the cluster and apply the manifests
	$(K) kind load docker-image sentiment-model:v1 sentiment-web:v1 --name yelp
	$(K) kubectl apply -f k8s/model.yaml -f k8s/web.yaml
	$(K) kubectl rollout status deployment/model deployment/web --timeout=120s
	$(K) kubectl get pods -o wide

rollout-demo:  ## update model to v2 under load, then roll back
	$(K) ./k8s/rollout-demo.sh

cluster-down:  ## delete the cluster
	$(K) kind delete cluster --name yelp
