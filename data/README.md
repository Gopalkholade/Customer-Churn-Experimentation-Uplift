# Dataset

## Source

**REES46 eCommerce events history in a cosmetics shop** (also published on Kaggle as
`eCommerce events history in cosmetics shop`).

- Download base: <https://data.rees46.com/datasets/cosmetics/>
- Monthly files: `2019-Oct.csv.gz`, `2019-Nov.csv.gz`, `2019-Dec.csv.gz`,
  `2020-Jan.csv.gz`, `2020-Feb.csv.gz`
- Publisher: REES46 / Retail Rocket
- Access: direct HTTPS, no authentication, no API key.
- License: REES46 open datasets are distributed free of charge **with attribution**.
  The Kaggle mirror of this dataset is listed as **CC BY-NC-SA 4.0**. Attribution:
  "REES46 eCommerce events history in a cosmetics shop". Confirm the current license
  terms at the publisher/Kaggle page before commercial reuse. This repository does not
  redistribute the raw data.

The raw files are **not committed** (`data/raw/` is gitignored). `pipelines/ingest.py`
downloads and verifies every file by SHA-256 before use.

## Size and checksums

Recorded by a real download on 2026-12-05. The five months contain roughly 20 million
source events; October 2019 alone has 4,102,283 rows. The ingested total after schema
and validity filtering is recorded in `data/processed/events/_manifest.json`.

| Month | File | Bytes | SHA-256 |
|---|---|---:|---|
| 2019-10 | `2019-Oct.csv.gz` | 87,330,634 | `C6B2C2871F8B800157E173CFEEDD146483305C7D8A4E6D3395FB88AEFF767D16` |
| 2019-11 | `2019-Nov.csv.gz` | 101,852,773 | `05DC46BF7DA6E3BACBA66F406A80AD538A7304A38159EC126C29EA78387A3137` |
| 2019-12 | `2019-Dec.csv.gz` | 77,445,641 | `F1BE98B6D204C6500A873C0889EFC05A063D8804E3E096309305F1B609AA2665` |
| 2020-01 | `2020-Jan.csv.gz` | 94,262,251 | `21C81F5405CC9A8B5B07A35E14640BD799107832076216DCC835D18B057DE055` |
| 2020-02 | `2020-Feb.csv.gz` | 90,699,786 | `C87FB67BBA9A4FE9937267D1D9FEA83696C1106954A47EFC684C866ACEC10B67` |

Exact row/user counts for the ingested table are written to
`data/processed/events/_manifest.json` after a run.

## Schema

| Column | Type | Description |
|---|---|---|
| `event_time` | timestamp (UTC) | Event timestamp, e.g. `2019-10-01 00:00:00 UTC` |
| `event_type` | string | `view`, `cart`, `remove_from_cart`, `purchase` |
| `product_id` | int64 | Product identifier |
| `category_id` | int64 | Category identifier (nullable) |
| `category_code` | string | Human-readable category path (nullable) |
| `brand` | string | Brand name, lower-cased during ingest (nullable) |
| `price` | float64 | Price in the store currency (nullable for some views) |
| `user_id` | int64 | Customer identifier; rows without it are dropped |
| `user_session` | string | Session identifier; nullable |

Ingest drops rows with unparseable timestamps, missing `user_id`, unknown event types,
or negative prices. It lower-cases `event_type`/`brand`, parses `event_time` to a
timestamp, casts ids/price, and writes Parquet partitioned by `event_month=YYYY-MM`.

## Churn definition (no leakage)

- **Observation point (snapshot)** `T`: a monthly or mid-month boundary, e.g.
  `2019-12-01`, `2019-12-15`, `2020-01-01`, `2020-01-15`.
- **Feature history**: all events with `event_time < T`.
- **Eligibility**: at least one purchase in the 60 days before `T`
  (`min_purchases_in_window = 1`). This focuses the model on customers who could
  plausibly churn rather than one-off visitors.
- **Label window**: `T <= event_time < T + 30 days`.
- **Label**: `label_churn = 1` if the customer has **no purchase** in the label window,
  else `0` (retained).
- **Horizon**: 30 days (`CHURN_HORIZON_DAYS=30`).

The history and label windows are disjoint by construction. Point-in-time correctness is
covered by `tests/test_features.py::test_future_events_do_not_change_features`, which
rewrites future events and asserts that every feature value is unchanged.

Splits are temporal, not random:

| Split | Snapshots |
|---|---|
| train | `2019-12-01`, `2019-12-15` |
| valid | `2020-01-01` |
| test | `2020-01-15` |

Training data comes from earlier snapshots; validation and test snapshots are strictly
later in time, so the reported test metrics measure forward-in-time generalisation.

## Reproducing the download

```bash
# inside Docker (see README)
python pipelines/ingest.py            # downloads + checksum-verifies + ingests
python pipelines/ingest.py --skip-download   # reuse files already in data/raw
```

Raw files land in `data/raw/cosmetics-<month>.csv.gz`; processed Parquet lands in
`data/processed/events/`. Both directories are gitignored.
