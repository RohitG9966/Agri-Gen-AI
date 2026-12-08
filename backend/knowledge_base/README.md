# AgriGen AI Agricultural Knowledge Base

This directory stores source documents (`.pdf`, `.txt`, `.md`) used by the Stage 3 LangChain + FAISS Retrieval-Augmented Generation (RAG) pipeline.

## Directory Categories

Documents under `documents/` are organized into 10 agricultural categories:

1. `01_crop_information/` — Crop Information
2. `02_seed_selection/` — Seed Selection
3. `03_soil_management/` — Soil Management
4. `04_fertilizer_management/` — Fertilizer Management
5. `05_irrigation_management/` — Irrigation Management
6. `06_crop_diseases/` — Crop Diseases
7. `07_pest_management/` — Pest Management
8. `08_farming_practices/` — Farming Practices
9. `09_seasonal_recommendations/` — Seasonal Recommendations
10. `10_harvesting_information/` — Harvesting Information

## Adding Verified Agricultural References

1. Place verified `.pdf`, `.txt`, or `.md` extension bulletins, university manuals, or government agronomy guides inside the appropriate category directory under `documents/`.
2. Register the document's bibliographic details in `metadata.json` (`title`, `category`, `source`, `publication`, `year`, `is_illustrative: false`).
3. Re-ingest via `POST /api/knowledge/ingest`.

> **Important Note on Sample Files:** No verified external agricultural publications are bundled in this repository by default. Any sample `.txt` files included in `documents/` are explicitly marked as **illustrative non-authoritative samples** (`is_illustrative: true`) solely to demonstrate ingestion, chunking, embedding, and FAISS retrieval.
