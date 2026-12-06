# Homework 9: Serverless Deep Learning — answers

All asset checksums match `asset_manifest.json`.

| Q | Question | Answer |
|---|----------|--------|
| 1 | ONNX output node name | `output` |
| 2 | `prepare_image` target size | `200x200` |
| 3 | `tensor[0, 0, 0, 0]` (R channel) | **-1.056** (-1.056169) |
| 4 | Local ONNX probability | **0.728** (0.727697) |
| 5 | Dockerfile base image | `public.ecr.aws/lambda/python:3.13` |
| 6 | Container `straight_probability` | **0.728** (0.727697) |

## How to reproduce

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python homework9.py     # Q1-Q4
.venv/bin/python smoke_test.py    # {'straight_probability': 0.727697, 'straight': True}

docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
curl -s -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
# {"statusCode": 200, ..., "body": "{\"straight_probability\": 0.727697, \"straight\": true}"}
```

The API Gateway-style event (`{"body": "{\"image_url\": ...}"}`) returns the same result.
