# Chicago Accident Risk Assessment System

This repository contains a leak-free reconstruction of a Chicago accident-risk
classification pipeline. The original work was a three-person SDSC6004 Data
Analytics for Smart Cities (Transportation) course project completed in
2025.10–2025.12. In 2026, the modeling experiment was reconstructed with a
single outer holdout and train-fold-only preprocessing and model selection.

## Data acquisition

Download the external US Accidents (March 2023) dataset from the
[Kaggle US Accidents dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents/data).
Prepare the Chicago subset using the course data-cleaning workflow and save it
locally as `data/Chicago_Final_Dataset.csv`. The pipeline validates the expected
SHA-256 digest before reading the file; the downloaded data is intentionally not
part of this repository.

## Install and run

Create a Python environment, then install the pinned dependency ranges:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
```

Run the public leak-free entrypoint after placing the prepared dataset at the
path above:

```bash
python code/04_leak_free_modeling.py
```

Run the test suite with:

```bash
python -m unittest discover -s code/tests -v
```

## Method

The 2026 reconstruction performs one stratified 80/20 outer holdout, fits
spatial clustering, weather encoding, missing-value statistics, and scaling on
training folds only, and performs five-fold model selection inside the training
partition. The selected model is evaluated once on the untouched holdout.

The public entrypoint is `code/04_leak_free_modeling.py`; its implementation is
in `code/leak_free/`, with focused unit tests in `code/tests/`.

## Scope and limitations

The features describe accident-time environmental and road conditions, not
driver or vehicle-level factors. The binary target simplifies the original
four-level severity label, and results trained on Chicago data require fresh
validation before transfer to another city.
