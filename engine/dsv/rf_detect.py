"""Roboflow detector backend (model "soccer-players-xy9vk/2" by default).

Two ways to run it:
  - "roboflow-local": the `inference` package downloads the model once and runs it on your own PC.
    Free per frame, works offline after the first download. Recommended for full matches.
  - "roboflow-cloud": every frame is sent to Roboflow's Serverless API. Needs internet and uses your
    Roboflow credits per image, so keep it for single images and short tests.

The API key is read from the ROBOFLOW_API_KEY environment variable. Never put it in code or config.
"""
import os

import cv2
import numpy as np

DEFAULT_MODEL = "soccer-players-xy9vk/2"


def _api_key():
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set your Roboflow key first, e.g. in PowerShell:  $env:ROBOFLOW_API_KEY = \"your-key\"")
    return key


def role_of(name):
    """Map a model's class name to our roles: ball, player, goalkeeper, referee, or "ignore".

    Some datasets also label the scoreboard (score, gametime, team_name, playername), goalposts and
    unnamed classes: those are ignored, never treated as people."""
    n = str(name).lower().strip()
    if n == "ball" or n.startswith("ball") or n in ("football", "sports ball"):
        return "ball"
    if "ref" in n or "linesman" in n or "lineman" in n or "official" in n or "assistant" in n:
        return "referee"
    if n.startswith("goalkeeper") or n.startswith("goalie") or n in ("gk", "keeper"):
        return "goalkeeper"
    if (n.startswith("player") and n != "playername") or n in ("person", "people"):
        return "player"
    return "ignore"


def _preds_to_list(result):
    """Accept the JSON dict from the cloud SDK or the response object from the local package."""
    if isinstance(result, list):
        result = result[0]
    preds = result["predictions"] if isinstance(result, dict) else result.predictions
    out = []
    for p in preds:
        g = (lambda k: p[k]) if isinstance(p, dict) else (lambda k: getattr(p, k))
        x, y, w, h = g("x"), g("y"), g("width"), g("height")
        cls = g("class") if isinstance(p, dict) else getattr(p, "class_name", None)
        out.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2, float(g("confidence")), cls))
    return out


class RoboflowDetector:
    """Same interface as detect.Detector, plus .last_roles (role of each person box)."""
    last_extras = []  # Roboflow path does not keep extras yet

    def __init__(self, cfg, model_id=None, backend="roboflow-local"):
        self.cfg, self.model_id, self.backend = cfg, model_id or DEFAULT_MODEL, backend
        key = _api_key()
        if backend == "roboflow-cloud":
            from inference_sdk import InferenceConfiguration, InferenceHTTPClient
            self.client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=key).configure(
                InferenceConfiguration(api_key_transport="header", confidence_threshold=min(cfg.conf, 0.1)))
            self._infer = lambda img: self.client.infer(img, model_id=self.model_id)
        else:
            from inference import get_model  # pip install inference
            self.model = get_model(model_id=self.model_id, api_key=key)
            self._infer = lambda img: self.model.infer(img, confidence=min(self.cfg.conf, 0.1))
        self.last_roles = []

    def raw(self, image):
        """Predictions for one image (numpy BGR frame or file path): list of (x1,y1,x2,y2,conf,class_name)."""
        if isinstance(image, str):
            image = cv2.imread(image)
        return _preds_to_list(self._infer(image))

    def __call__(self, frame):
        pb, pc, roles, bb, bc = [], [], [], [], []
        for x1, y1, x2, y2, c, cls in self.raw(frame):
            r = role_of(cls)
            if r == "ignore":
                continue
            if r == "ball":
                bb.append((x1, y1, x2, y2)); bc.append(c)
            elif c >= self.cfg.conf:
                pb.append((x1, y1, x2, y2)); pc.append(c); roles.append(r)
        self.last_roles = roles
        return (np.array(pb, float).reshape(-1, 4), np.array(pc), np.array(bb, float).reshape(-1, 4), np.array(bc))
