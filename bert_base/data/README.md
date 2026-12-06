# Dataset availability

The large review datasets were not present on this local machine. This folder documents their source rather than containing placeholder data.

Published prepared splits used by the project:
https://github.com/devanshmayatra/revvue/releases/download/data-v1/train.parquet
https://github.com/devanshmayatra/revvue/releases/download/data-v1/val.parquet
https://github.com/devanshmayatra/revvue/releases/download/data-v1/test.parquet

From the consolidated package folder run:

    python prepare_data.py --splits train val test

Files are saved under data/prepared_data/. Observed split sizes: train 1,012,342; validation 216,930; test 216,931. Labels: 0 Negative (1–2 stars), 1 Neutral (3–4 stars), 2 Positive (5 stars). Original preparation is documented in notebooks/experiments.ipynb.

The original Amazon Digital Music Purchase TSV is not bundled. The original repository README in project_documentation describes its source.
