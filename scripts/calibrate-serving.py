"""Fit the serving-path temperature — llama.cpp logits, two-pass scoring.

calibrate-lm-head.py fits against HuggingFace transformers logits, which is
NOT the distribution decide-server serves: GGUF quantization moves the letter
priors, and decide-server subtracts a letter-bias correction from the answer-
position log-probs. This script fits the same single scalar (NLL via LBFGS on
log T) but collects option log-probs through decide-server's own scoring
function (``decision_log_probs``) against a running llama.cpp server, so the
scalar calibrates the pipeline that actually answers /decide.

Run from the repo root, on the machine serving llama.cpp:

    .venv/Scripts/python.exe scripts/calibrate-serving.py --limit 600 \
        --server http://127.0.0.1:8180

Writes ``checkpoint/temperature.json`` (the file decide-server loads).
"""

import argparse
import importlib.util
import json
import os
import sys

import torch
from torch import nn
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # decide-server.py imports llamacpp from here
_spec = importlib.util.spec_from_file_location(
    "decide_server", os.path.join(HERE, "decide-server.py")
)
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="dataset/validation.jsonl")
parser.add_argument("--limit", type=int, default=600)
parser.add_argument("--server", default="http://127.0.0.1:8080")
parser.add_argument("--checkpoint", default="checkpoint")
args = parser.parse_args()


def rows(path, limit):
    """CommonsenseQA items whose options are letter-labelled A..E.

    The dataset mixes letter-labelled and number-labelled questions; the
    serving scorer takes an ordered option list, so we keep the letter rows
    and use their own option order (the scorer shuffles it anyway).
    """
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            letters = [L for L in ds.OPTIONS if L in item]
            if item.get("answer") not in letters:
                continue
            texts = [item[L] for L in letters]
            out.append((item["question"], texts, letters.index(item["answer"])))
            if limit and len(out) >= limit:
                break
    return out


def expected_calibration_error(probs, labels, bins=15):
    confidences, predictions = probs.max(dim=-1)
    correct = (predictions == labels).float()
    edges = torch.linspace(0, 1, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidences > low) & (confidences <= high)
        if in_bin.any():
            gap = (confidences[in_bin].mean() - correct[in_bin].mean()).abs()
            ece += in_bin.float().mean() * gap
    return float(ece)


data = rows(args.data, args.limit)
print(f"scoring {len(data)} items against {args.server} (2 passes each)")
log_rows = [ds.decision_log_probs(q, t, base_url=args.server)[0] for q, t, _ in tqdm(data, unit="item")]
labels = torch.tensor([gold for _, _, gold in data])
logits = torch.tensor(log_rows)

# fit one scalar temperature by minimizing NLL, parameterized as log(T)
loss_fn = nn.CrossEntropyLoss()
log_temperature = torch.zeros(1, requires_grad=True)
optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=200)


def closure():
    optimizer.zero_grad()
    loss = loss_fn(logits / log_temperature.exp(), labels)
    loss.backward()
    return loss


optimizer.step(closure)
temperature = log_temperature.exp().item()
accuracy = (logits.argmax(dim=-1) == labels).float().mean().item()
print(f"accuracy: {accuracy:.4f}")
for name, t in [("before", 1.0), ("after", temperature)]:
    scaled = logits / t
    probs = torch.softmax(scaled, dim=-1)
    nll = loss_fn(scaled, labels).item()
    ece = expected_calibration_error(probs, labels)
    print(f"{name}: temperature {t:.4f}, NLL {nll:.4f}, ECE {ece:.4f}")

os.makedirs(args.checkpoint, exist_ok=True)
output = os.path.join(args.checkpoint, "temperature.json")
with open(output, "w") as f:
    json.dump({"temperature": temperature}, f)
print(f"saved temperature to {output}")
