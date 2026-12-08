# Data inputs

Prepared datasets are stored in `processed/`, with source spreadsheets in `raw/`.

| Input | Use |
|---|---|
| `frozen_sample.parquet` | Building recovery classifications and model covariates. |
| `building_inventory.parquet` | Building inventory, attributes and geographical information. |
| `legacy_analysis_frame.parquet` | Building characteristics and property-transaction records. |
| `label_records.csv` | Building recovery labels. |
| Vegetation measurements | Image-level and building-level SegFormer and HSV measurements. |
| Policy and tract inputs | Insurance, mortgage-credit, assistance and census indicators. |
| `geography/` | Boundary files used by the maps. |

Field definitions are provided in [DATA_DICTIONARY.csv](../DATA_DICTIONARY.csv).
File checksums are recorded in [data_provenance.json](../reference/data_provenance.json).
Boundary sources are listed in [source_manifest.json](geography/source_manifest.json).
