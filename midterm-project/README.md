# Fake Job Posting Detector

ML Zoomcamp 2026 — Midterm Project

## Problem

Online job boards are a popular channel for employment scams. Fake postings are used to harvest
personal data (ID scans, bank details), charge "training" or "equipment" fees, or recruit people as
money mules. Job seekers, often in a vulnerable position, can't easily tell a scam from a real
offer, and moderators can't manually review every new posting.

This project builds a model that reads a job posting (title, company profile, description,
requirements, benefits, and structured fields like industry and employment type) and returns the
**probability that it is fraudulent**. A job board can use it as a moderation filter: postings
above the threshold are held for manual review before they are published, and low-risk postings go
live immediately.

Because only ~5% of postings are fraudulent, accuracy is misleading (always predicting "real" gives
95%). The main metric is **average precision (area under the precision-recall curve)**, with ROC AUC
reported alongside.

## Data

[EMSCAD — Employment Scam Aegean Dataset](http://emscad.samos.aegean.gr/), published by the
University of the Aegean (license CC0). 17,880 real job postings from 2012–2014, of which 866
(4.8%) are labelled fraudulent.

| field type | columns |
|---|---|
| text | `title`, `company_profile`, `description`, `requirements`, `benefits` |
| categorical | `location`, `department`, `salary_range`, `employment_type`, `required_experience`, `required_education`, `industry`, `function` |
| binary | `telecommuting`, `has_company_logo`, `has_questions` |
| target | `fraudulent` (0/1) |

The dataset is not committed (50 MB). `download_data.py` fetches it from a public
[Hugging Face mirror](https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction)
into `data/fake_job_postings.csv`; no account is needed. The notebook and `train.py` call it
automatically. To download it manually:

```bash
curl -L -o data/fake_job_postings.csv \
  https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv
```

## Results

EDA highlights (details in [`notebook.ipynb`](notebook.ipynb)):

* A **missing company profile** is the strongest structured signal: 17.7% of postings without one are fake, vs 1.9% with one.
* **Industry** matters most among categoricals: Oil & Energy (38% fake) and Accounting (36%) stand out. **Administrative** roles have a 19% fraud rate.
* Fake postings more often include **email addresses or phone numbers** in the text, and more often **state a salary**.
* Top fraud words in the linear model include *earn*, *money*, *wages*, *data entry*.

| | | |
|---|---|---|
| ![missing](images/missing_values.png) | ![categories](images/fraud_by_category.png) | ![corr](images/numeric_correlation.png) |

Models (tuned on the validation set, 60/20/20 stratified split):

| model | tuned parameters | val ROC AUC | val avg precision |
|---|---|---|---|
| Logistic regression | `C` ∈ {0.1 … 30} → 30, class-balanced | 0.994 | 0.920 |
| Random forest | `max_depth`, `min_samples_leaf`, `n_estimators` → None / 1 / 800 | 0.993 | 0.917 |
| **XGBoost** | `max_depth`, `eta`, trees via early stopping → 8 / 0.1 / 419 | 0.994 | **0.944** |

Features: TF-IDF (unigrams and bigrams) on the combined text, one-hot encoded categoricals
(country extracted from location), missing-field flags, log text lengths, and counts of
URLs/emails/phones. See [`features.py`](features.py).

**Final model (XGBoost, retrained on train+val) on the held-out test set:**

| ROC AUC | avg precision | precision | recall | F1 |
|---|---|---|---|---|
| 0.992 | 0.936 | 0.898 | 0.815 | 0.855 |

The decision threshold (0.13) maximizes F1 on the validation set. At this threshold the model
catches about 4 out of 5 scams, and about 9 out of 10 flagged postings really are fake.

![PR curves](images/pr_curves.png)

## Project structure

```
├── README.md
├── notebook.ipynb       # data cleaning, EDA, feature importance, model selection & tuning
├── features.py          # feature engineering shared by notebook, train.py and predict.py
├── download_data.py     # fetches the dataset into data/
├── train.py             # trains the final model -> model.bin
├── predict.py           # FastAPI web service
├── test_service.py      # sends sample requests to the service
├── model.bin            # trained model (pipeline + threshold)
├── pyproject.toml       # dependencies (uv)
├── uv.lock
├── .python-version
├── Dockerfile
└── images/              # plots and screenshots used in this README
```

## How to run

### 1. Environment

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
# install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

cd midterm-project
uv sync            # creates .venv with runtime + dev (notebook) dependencies
```

### 2. Train the model

```bash
uv run python train.py
```

This downloads the data if needed, picks the decision threshold on the validation set, retrains
on train+val, prints the test metrics, and writes `model.bin` (takes about 3–4 minutes).

To re-run the notebook: `uv run jupyter notebook notebook.ipynb`. Running all cells takes about
20 minutes on 12 cores, mostly the random forest and XGBoost tuning.

### 3. Run the service locally

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
```

### 4. Run the service with Docker

```bash
docker build -t fake-job-detector .
docker run -it --rm -p 9696:9696 fake-job-detector
```

The image installs only runtime dependencies (`uv sync --locked --no-dev`) and copies `model.bin`.
Run `train.py` before building if `model.bin` is missing.

### 5. Test it

```bash
uv run python test_service.py                      # default: http://localhost:9696
# suspicious: {'fraud_probability': 0.973, 'is_fraudulent': True, 'threshold': 0.132...}
#      legit: {'fraud_probability': 0.0, 'is_fraudulent': False, 'threshold': 0.132...}
```

Or with curl:

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
        "title": "Data Entry Clerk - Work From Home",
        "location": "US, TX, Houston",
        "description": "Earn $5000 weekly from home! No experience needed. Contact us at #PHONE_1#.",
        "telecommuting": 1,
        "has_company_logo": 0,
        "industry": "Oil & Energy",
        "function": "Administrative"
      }'
```

All fields are optional; missing ones are treated as empty. Interactive API docs are available at
<http://localhost:9696/docs>:

![API docs](images/api_docs.png)

### 6. Cloud deployment (AWS EC2)

The service runs on an EC2 instance as the same Docker container used locally. The image is built
on the instance from this repository, so `model.bin` must be committed and pushed, and the repo
must be public (or use a deploy key / personal access token for cloning).

#### 6.1 Launch the instance (AWS console → EC2 → Launch instance)

| setting | value |
|---|---|
| Name | `fake-job-detector` |
| AMI | Amazon Linux 2023 (64-bit x86) |
| Instance type | `t3.micro` (free tier eligible; use `t3.small` if the Docker build runs out of memory) |
| Key pair | create a new one, e.g. `mlzoomcamp`, type RSA, format `.pem`, and download it |
| Network / security group | create a new one with two inbound rules: **SSH, TCP 22, source My IP** and **Custom TCP 9696, source 0.0.0.0/0** (or My IP to keep it private) |
| Storage | 16 GiB gp3 (the default 8 GiB is tight for the ~850 MB image plus build cache) |

Click **Launch instance**, wait until the state is *Running*, and copy its **Public IPv4 address**.

#### 6.2 Connect via SSH

```bash
chmod 400 ~/Downloads/mlzoomcamp.pem
ssh -i ~/Downloads/mlzoomcamp.pem ec2-user@<PUBLIC_IP>
```

(Alternatively use **EC2 Instance Connect** from the console: select the instance → Connect.)

#### 6.3 Install Docker and Git (on the instance)

```bash
sudo dnf update -y
sudo dnf install -y docker git
sudo systemctl enable --now docker
sudo usermod -aG docker ec2-user
exit    # log out and SSH in again so the docker group applies
```

After reconnecting, check that Docker works without sudo:

```bash
docker run --rm hello-world
```

#### 6.4 Build and run the service (on the instance)

```bash
git clone https://github.com/dim2e3/ml-zoomcamp.git
cd ml-zoomcamp/midterm-project
docker build -t fake-job-detector .
docker run -d --name fake-job-detector --restart unless-stopped -p 9696:9696 fake-job-detector

curl localhost:9696/health
# {"status":"ok","model":"xgboost","threshold":0.132...}
```

`--restart unless-stopped` brings the container back after an instance reboot.

#### 6.5 Test from your own machine

```bash
curl http://<PUBLIC_IP>:9696/health
uv run python test_service.py http://<PUBLIC_IP>:9696
```

Open `http://<PUBLIC_IP>:9696/docs` in a browser, run **POST /predict → Try it out → Execute**,
and save a screenshot to `images/ec2_deployment.png` as deployment evidence:

![EC2 deployment](images/ec2_deployment.png)

#### 6.6 Updating and debugging

```bash
docker logs -f fake-job-detector                # service logs
git pull && docker build -t fake-job-detector . \
  && docker rm -f fake-job-detector \
  && docker run -d --name fake-job-detector --restart unless-stopped -p 9696:9696 fake-job-detector
```

If the URL doesn't respond from outside but `curl localhost:9696/health` works on the instance,
check that the security group allows inbound TCP 9696 and that you're using `http://`, not `https://`.

#### 6.7 Clean up

The instance (and its public IPv4 address) are billed while it exists. When the service is no
longer needed: EC2 → Instances → select → **Instance state → Terminate**, then delete the security
group and key pair if they aren't used elsewhere. Note that **stopping** and starting the instance
changes its public IP unless you attach an Elastic IP.

### API

| method | path | description |
|---|---|---|
| GET | `/health` | status, model name, decision threshold |
| POST | `/predict` | body: a job posting (fields as in the dataset) → `{fraud_probability, is_fraudulent, threshold}` |

## Limitations

* The postings are from 2012–2014; scam patterns change over time, so a production model would need regular retraining on fresh moderation labels.
* The data comes mostly from one job board and is about 60% US-based; country-level effects may not generalize.
* URLs, emails, and phone numbers are masked in the source data (`#URL_…#`, `#EMAIL_…#`, `#PHONE_…#`). `features.py` also counts raw `http(s)://` links and email addresses, but not raw phone numbers. To get comparable scores on live postings, mask contact details the same way before sending them to the API.
