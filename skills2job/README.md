# Skills2Job: Zindi Competition Solution

This repository contains a modular, production-quality solution for the Zindi Skills2Job competition. It includes four independent model pipelines (SBERT, LightGBM, LightGBM Ranker, NCF), a common utilities module, and an ensemble module. Each model is fully reproducible and competition-compliant.

## Structure

- `data/`: Data storage (raw, processed, submissions)
- `common/`: Shared utilities, config, preprocessing, metrics (including mAP@5)
- `sbert_model/`, `lightgbm_model/`, `ranker_model/`, `ncf_model/`: Independent model pipelines
- `ensemble/`: Model ensembling

## Usage

Each model folder contains a notebook that runs the full pipeline end-to-end. See the README in each folder for details.

## Requirements

See `requirements.txt` for dependencies.

## Competition Compliance

- Only open-source tools and provided datasets are used
- All randomness is controlled for reproducibility
- No external/private data or automl tools
- Code is modular, clean, and ready for code review
