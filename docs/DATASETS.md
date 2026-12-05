# Dataset notes

No public or operational dataset is bundled or fetched by this repository. This avoids silently mixing unrelated jurisdictions or redistributing data without license review.

The script `scripts/generate_synthetic_data.py` creates deterministic fictional incident rows in `data/synthetic/`. These are clearly marked synthetic and are suitable only for testing the loader and training pipeline. The artificial values are not real crime records and should not be used to guide real-world patrol, resource allocation, or public-safety decisions.

For a locally supplied CSV, required fields are `timestamp`, `area_id`, `latitude`, and `longitude`. The loader parses timestamps as UTC, validates coordinate ranges, removes exact duplicate records, and drops rows missing required data. No target label, person identity, or demographic feature is used. It counts events by area and day.

Before using any external data, document its official source URL, license/terms, covered dates, geographic scope, collection and reporting bias, and approved purpose. Do not treat predictions trained on one jurisdiction as valid for another.

## Candidate acquisition sources (not downloaded or validated in this repository)

- Chicago Data Portal, Crimes dataset: https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2
- UCF-Crime research dataset: https://www.crcv.ucf.edu/projects/real-world/

The source terms and availability must be checked at acquisition time. UCF-Crime is not bundled and no video detector was trained from it.
