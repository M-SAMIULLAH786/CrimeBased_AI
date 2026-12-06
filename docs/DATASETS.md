# Dataset notes

No public or operational dataset is bundled or fetched by this repository. This avoids silently mixing unrelated jurisdictions or redistributing data without license review.

The script `scripts/generate_synthetic_data.py` creates deterministic fictional incident rows in `data/synthetic/`. These are clearly marked synthetic and are suitable only for testing the loader and training pipeline. The artificial values are not real crime records and should not be used to guide real-world patrol, resource allocation, or public-safety decisions.

For a locally supplied CSV, required fields are `timestamp`, `area_id`, `latitude`, and `longitude`. The loader parses timestamps as UTC, validates coordinate ranges, removes exact duplicate records, and drops rows missing required data. No target label, person identity, or demographic feature is used. It counts events by area and day.

Before using any external data, document its official source URL, license/terms, covered dates, geographic scope, collection and reporting bias, and approved purpose. Do not treat predictions trained on one jurisdiction as valid for another.

## Candidate acquisition sources (not downloaded or validated in this repository)

- Chicago Data Portal, Crimes dataset: https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2
- UCF-Crime research dataset: https://www.crcv.ucf.edu/projects/real-world/

The source terms and availability must be checked at acquisition time. UCF-Crime is not bundled and no video detector was trained from it.

## Local public incident ingestion

Use `scripts/ingest_dataset.py` to transform a CSV you have already obtained lawfully. The script never downloads data. Place the source under `data/raw/` and supply a study-area bounding box:

```bash
python scripts/ingest_dataset.py --input data/raw/incidents.csv --output data/processed/area_incidents.csv --bounds 31.2 74.0 31.8 74.6 --cell-size-km 1 --frequency D
```

Input schema (column names are case-sensitive):

| Column | Required | Meaning |
|---|---|---|
| `timestamp` | yes | Event timestamp; parsed and normalized to UTC |
| `lat` | yes | Event latitude, decimal degrees |
| `lon` | yes | Event longitude, decimal degrees |
| `category` | yes | Broad event category; missing values become `unknown` |

Rows with missing/unparseable timestamps or coordinates, invalid coordinates, or coordinates outside the configured study area are dropped. Exact duplicates across timestamp, coordinates, and category are removed. Extra source columns (including possible names, addresses, and identifiers) are discarded. The output contains only timestamp, generated area-cell ID, cell-centroid coordinates, category, and `synthetic=false`. Fixed latitude/longitude cells are used as a dependency-free grid fallback; they are not administrative boundaries. `--frequency D` floors events to UTC days; `--frequency h` floors to UTC hours.

### License and lawful-use checklist

Before copying a dataset into `data/raw/`, record and review:

- [ ] Official publisher and canonical source URL.
- [ ] Exact license name/version and a copy/link to its terms.
- [ ] Whether commercial use, modification, redistribution, and derived model training are permitted.
- [ ] Attribution, share-alike, notice, and other obligations.
- [ ] Geographic scope, date coverage, event definitions, and update cadence.
- [ ] Whether the source includes personal or sensitive data; remove it before processing and confirm a lawful basis.
- [ ] Known under-reporting, changes in reporting practice, missing periods, and area-level coverage differences.
- [ ] Approved study area, intended research/operations purpose, retention period, and responsible reviewer.
- [ ] Whether the source is synthetic, and if so preserve the synthetic label end-to-end.

Do not treat public availability as permission to reuse. Do not infer that zero reported events means zero underlying events. Reporting rates can differ by neighborhood and population; all model cards must state this limitation. The ingestion script is an initial schema/grid utility, not a substitute for legal, privacy, or data-quality review.
