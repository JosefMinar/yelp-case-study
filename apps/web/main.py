"""Web service: a small page where you type a review and see the prediction.

It has no model of its own. It calls the model service by its Kubernetes
Service name, which the cluster DNS resolves to one of the model pods.
"""

import html
import os
import socket

import httpx
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse

VERSION = os.environ.get("APP_VERSION", "dev")
MODEL_URL = os.environ.get("MODEL_URL", "http://model:8000")

app = FastAPI(title="sentiment-web")

PAGE = """<!doctype html><meta charset="utf-8"><title>Review sentiment</title>
<body style="font: 16px system-ui; max-width: 640px; margin: 3rem auto">
<h1>Is this review positive?</h1>
<form method="post"><textarea name="text" rows="5" style="width:100%">{text}</textarea>
<p><button>Predict</button></p></form>
{result}
<p style="color:#666">web {version} on pod {pod}, node {node}</p></body>"""


def me() -> dict:
    """Identify this pod, to show that web and model run on different nodes."""
    return {
        "service": "web",
        "version": VERSION,
        "pod": socket.gethostname(),
        "node": os.environ.get("NODE_NAME", "unknown"),
    }


def render(text: str = "", result: str = "") -> str:
    """Fill the page template."""
    return PAGE.format(text=html.escape(text), result=result, **me())


@app.get("/healthz")
def healthz() -> dict:
    """Liveness and readiness probe target."""
    return {"status": "ok"}


@app.get("/api/predict")
def api_predict(text: str) -> dict:
    """JSON endpoint used by the demo scripts: web answer plus model answer."""
    response = httpx.post(f"{MODEL_URL}/predict", json={"text": text}, timeout=5)
    response.raise_for_status()
    return {"web": me(), "model": response.json()}


@app.get("/", response_class=HTMLResponse)
def form() -> str:
    """Show the empty form."""
    return render()


@app.post("/", response_class=HTMLResponse)
def submit(text: str = Form(...)) -> str:
    """Ask the model service and show its answer."""
    answer = api_predict(text)["model"]
    served = answer["served_by"]
    result = (
        f"<p><b>{answer['sentiment']}</b> (probability of positive: "
        f"{answer['probability_positive']:.2f})</p>"
        f"<p style='color:#666'>answered by model {served['version']} "
        f"on pod {served['pod']}, node {served['node']}</p>"
    )
    return render(text, result)
