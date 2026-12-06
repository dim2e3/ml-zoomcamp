"""Homework 9 (Serverless): answers for Q1-Q4.

Run from this directory: .venv/bin/python homework9.py
"""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort
from PIL import Image

from lambda_function import prepare_image

HERE = Path(__file__).parent

session = ort.InferenceSession(
    str(HERE / "hair_classifier_v1.onnx"),
    providers=["CPUExecutionProvider"],
)

# Q1: graph interface
for i in session.get_inputs():
    print("input :", i.name, i.shape, i.type)
for o in session.get_outputs():
    print("output:", o.name, o.shape, o.type)
print("Q1 output node name:", session.get_outputs()[0].name)

# Q2/Q3: preprocessing of the checksummed local sample image
image = Image.open(HERE / "sample.jpeg").convert("RGB")
print("sample image:", image.size, image.mode)
tensor = prepare_image(image)
print("Q2 tensor shape:", tensor.shape, tensor.dtype)
print(f"Q3 tensor[0, 0, 0, 0] = {tensor[0, 0, 0, 0]:.6f} -> {tensor[0, 0, 0, 0]:.3f}")

# Q4: local ONNX inference
output = session.run(["output"], {"input": tensor})[0]
prob = float(output.reshape(-1)[0])
print(f"Q4 straight probability = {prob:.6f} -> {prob:.3f}")
