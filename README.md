# AgriGen AI – Intelligent Agricultural Advisory and Crop Information Assistant

AgriGen AI is a full-stack agricultural decision-support platform combining conversational AI crop advisory (Google Gemini), Retrieval-Augmented Generation (LangChain + FAISS), leaf disease computer vision (TensorFlow / Keras MobileNetV2 on PlantVillage), and optional history persistence (MongoDB).

> [!IMPORTANT]
> - **MongoDB persistence is optional and requires configuration:** You must configure a reachable `MONGODB_URI` in `backend/.env` to persist advisory chats and disease scans. If MongoDB is unconfigured or unavailable, AI Advisory, RAG, and CNN Disease Detection still operate normally without saving history.
> - **Default Knowledge Base documents are illustrative:** The sample `.txt` files shipped under `backend/knowledge_base/documents/` are non-authoritative illustrative placeholders for demonstrating the Stage 3 RAG pipeline. Replace or supplement them with verified agronomic publications before relying on retrieved citations in practice.

---

## Features and Modules

1. **AI Agricultural Advisory (`#advisory`)**
   - Multi-parameter crop query form (crop name, soil type, location, season, fertilizer, irrigation method, preferred language, and user question).
   - Structured 6-section responses generated via Google Gemini (`google-genai`) with bounded retries and ordered fallback models.
2. **Agricultural Knowledge Base & RAG (`backend/knowledge_base/`, `/api/knowledge/*`)**
   - Organizes reference documents across 10 agricultural categories (`Crop Information`, `Seed Selection`, `Soil Management`, `Fertilizer Management`, `Irrigation Management`, `Crop Diseases`, `Pest Management`, `Farming Practices`, `Seasonal Recommendations`, `Harvesting Information`).
   - Uses LangChain recursive text splitting, `gemini-embedding-001` normalized embeddings, and FAISS cosine-similarity search with similarity scores and explicit illustrative-source labeling.
3. **CNN Crop Disease Detection (`#disease`)**
   - Runs a MobileNetV2 transfer-learning model trained on `224 × 224` RGB PlantVillage leaf images (`38` crop/disease classes).
   - Validates uploads in memory (no raw leaf images are saved to disk or MongoDB), predicts top disease candidates with confidence scores, generates tailored Gemini disease guidance, and offers one-click contextual handoff to AI Advisory.
4. **Query & Prediction History (`#history`)**
   - Persists `advisory_sessions`, `advisory_messages` (ordered by integer `sequence`), and `disease_predictions` metadata in MongoDB, scoped per browser workspace via `X-Client-ID`.
5. **Diagnostics & System Overview (`#home`, `#about`)**
   - Displays live backend health (`/api/health`), FAISS KB index status, trained CNN readiness/metrics, and MongoDB connection health.

---

## Technology Stack

- **Frontend:** React 18, Vite 6, Vanilla CSS (responsive green/mint UI)
- **Backend:** Python, Flask 3, Flask-CORS, `python-dotenv`
- **Generative AI:** Google Gemini API (`google-genai`)
- **RAG & Vector Search:** LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-community`), FAISS (`faiss-cpu`), PyPDF
- **Computer Vision / ML:** TensorFlow, Keras, MobileNetV2 (ImageNet transfer learning), Pillow, scikit-learn, NumPy
- **Database:** MongoDB (`pymongo`)

---

## Project Architecture

```text
GEN-AI/
├── .gitignore
├── .vercelignore
├── vercel.json                          # Vercel Services config (frontend + backend in one project)
├── README.md
├── frontend/
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.js                   # Dev proxy for /api -> http://127.0.0.1:5000
│   └── src/
│       ├── App.jsx                      # Hash router (#home, #advisory, #disease, #history, #about)
│       ├── App.css
│       ├── index.css
│       ├── main.jsx
│       ├── utils/
│       │   └── clientIdentity.js        # Local X-Client-ID workspace header generator
│       └── components/
│           ├── HomePage.jsx
│           ├── AdvisoryPage.jsx
│           ├── DiseasePage.jsx
│           ├── HistoryPage.jsx
│           ├── AboutPage.jsx
│           └── FormattedAdvice.jsx
└── backend/
    ├── .env.example                     # Configuration template (do not commit .env)
    ├── app.py                           # Flask application factory & JSON error handlers
    ├── config.py                        # Environment-backed Config class
    ├── requirements.txt
    ├── database/
    │   ├── mongo_client.py              # PyMongo connection pool & URI credential redaction
    │   └── repositories.py              # Collections: advisory_sessions, advisory_messages, disease_predictions
    ├── routes/
    │   ├── health.py                    # GET /api/health
    │   ├── advisory.py                  # POST /api/advisory/chat
    │   ├── knowledge.py                 # GET /api/knowledge/status, POST /api/knowledge/{ingest,search}
    │   ├── disease.py                   # GET /api/model/status, POST /api/disease/predict
    │   └── history.py                   # GET /api/database/status, GET /api/history/{advisory,disease}
    ├── services/
    │   ├── gemini_service.py            # Shared cached Gemini client, retries, and fallback model chain
    │   ├── document_loader.py           # Safe PDF/TXT/MD loading and text cleanup
    │   ├── text_splitter.py             # LangChain RecursiveCharacterTextSplitter with metadata
    │   ├── embedding_service.py         # Normalized gemini-embedding-001 embeddings
    │   ├── vector_store.py              # Persistent FAISS cosine-similarity index
    │   ├── rag_service.py               # Retrieval + prompt grounding + source formatting
    │   ├── disease_service.py           # MobileNetV2 inference (PIL check + TF bilinear resize) + Gemini guidance
    │   └── history_service.py           # Non-blocking MongoDB persistence service
    ├── ml/
    │   ├── dataset.py                   # PlantVillage dataset discovery, split & preprocessing
    │   ├── model.py                     # MobileNetV2 ImageNet architecture & fine-tuning helpers
    │   ├── evaluate.py                  # Precision, recall, F1, confusion matrix & report generation
    │   ├── train.py                     # Training & evaluation CLI entry point
    │   └── models/
    │       ├── crop_disease_mobilenetv2.keras   # Trained model (24.58 MB)
    │       ├── class_indices.json               # 38 PlantVillage class mappings
    │       └── evaluation_report.json           # Full evaluation report & metrics
    ├── knowledge_base/
    │   ├── README.md
    │   ├── metadata.json
    │   └── documents/                   # 10 agricultural categories (illustrative starter docs)
    └── tests/
        ├── test_advisory.py
        ├── test_rag.py
        ├── test_disease.py
        ├── test_integration.py
        ├── test_database.py
        └── test_stage7_workflows.py
```

---

## Installation & Setup

### Prerequisites
- Python 3.10+ (tested with the project virtual environment in `backend/venv`)
- Node.js 18+ and npm
- Google Gemini API key
- Optional: MongoDB local instance (`mongodb://localhost:27017/agrigen_ai`) or MongoDB Atlas cluster

### 1. Backend Installation & Configuration

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
```

Edit `backend/.env` with your credentials and preferences (never commit `.env`):

#### Gemini API Configuration
| Variable | Default (`backend/.env.example`) | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `your-google-gemini-api-key` | Required for AI Advisory, RAG embeddings, and disease guidance |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary Gemini model |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.5-flash,gemini-3.1-flash-lite` | Ordered fallback models for transient `503`/`504` failures |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model used for RAG ingestion and query vectors |
| `GEMINI_TIMEOUT_SECONDS` | `45` | Overall Gemini request budget |
| `GEMINI_PER_ATTEMPT_TIMEOUT_SECONDS` | `15` | Per-attempt timeout |
| `GEMINI_RETRY_ATTEMPTS` | `2` | Bounded SDK retry count |

#### MongoDB Configuration
| Variable | Default (`backend/.env.example`) | Purpose |
| :--- | :--- | :--- |
| `MONGODB_URI` | `mongodb://localhost:27017/agrigen_ai` | Connection string (leave unset/blank to disable persistence) |
| `MONGODB_DATABASE` | `agrigen_ai` | Target MongoDB database name |
| `MONGODB_SERVER_SELECTION_TIMEOUT_MS` | `2000` | Fast fail timeout so AI/CNN requests are not blocked when DB is down |
| `MONGODB_MAX_POOL_SIZE` / `MIN_POOL_SIZE` | `20` / `1` | PyMongo client connection pool bounds |

### 2. Start the Backend (Flask)

From `backend/` with the virtual environment activated:

```powershell
python app.py
```

The API server listens on `http://127.0.0.1:5000` by default.

Optional: To populate the local FAISS index from `backend/knowledge_base/documents/` (requires a valid `GEMINI_API_KEY`):

```powershell
curl -X POST http://127.0.0.1:5000/api/knowledge/ingest -H "Content-Type: application/json" -d "{}"
```

### 3. Frontend Installation & Startup

Open a second terminal from the repository root:

```powershell
cd frontend
npm install
copy .env.example .env            # macOS/Linux: cp .env.example .env
npm run dev
```

The React UI opens at `http://localhost:5173` and proxies `/api/*` requests to `http://127.0.0.1:5000` (configured in `frontend/vite.config.js`).

To create a production frontend bundle:

```powershell
npm --prefix frontend run build
```

---

## Deploying to Vercel (Single Multi-Service Project)

Root [vercel.json](vercel.json) configures both `frontend/` (Vite) and `backend/` (Flask `app:app`) inside **one Vercel project** using Vercel Services (`Root Directory: ./`):

- All `/api/*` requests rewrite internally to the Flask backend service.
- All other routes rewrite to the Vite React frontend service.
- When `VERCEL` is set, `FAISS_INDEX_PATH` automatically falls back to `/tmp/faiss_index` (if not overridden) because the serverless code directory is read-only.

### Vercel Setup Steps
1. Import the repository into Vercel with **Root Directory** set to `./` and **Application Preset** set to **Services**.
2. Configure **Environment Variables** in Vercel Project Settings:
   - `GEMINI_API_KEY` (required for AI Advisory, RAG embeddings, and disease guidance)
   - `MONGODB_URI` (optional MongoDB Atlas connection string for history persistence)
   - `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` (recommended for Python ML bundles)
3. **Important Bundle-Size Caveat:** `backend/requirements.txt` includes `tensorflow` and `faiss-cpu` (exceeding Vercel's default 500 MB uncompressed Python function limit). If your Vercel Hobby plan rejects the Python function bundle size, deploy the `backend/` Flask + MobileNetV2 API on a Python host without a 500 MB cap (such as Render, Railway, or Google Cloud Run), set `VITE_API_BASE_URL` on the Vercel `frontend` project, and deploy `frontend/` cleanly on Vercel.

---

## CNN Model & Dataset Training Information

- **Architecture:** MobileNetV2 (pretrained on ImageNet) + GlobalAveragePooling2D + Dropout + 38-class Dense Softmax head (`backend/ml/model.py`).
- **Dataset:** PlantVillage (`54,305` total images across `38` crop/disease classes, split `38,013` train / `8,146` validation / `8,146` test, preprocessed to `224 × 224` RGB).
- **Training Run:** `20` epochs (`10` initial transfer-learning epochs + `10` fine-tuning epochs).
- **Recorded Evaluation Metrics (`backend/ml/models/evaluation_report.json`):**
  - Best Validation Accuracy: **96.76%** (`0.967591`)
  - Independent Test Accuracy: **96.97%** (`0.969678`)
  - Macro Precision / Recall / F1: **96.67%** / **95.69%** / **96.05%**
  - Weighted F1-Score: **96.93%** (`0.969260`)
- **Saved Artifacts Included in Repository (`backend/ml/models/`):**
  - `crop_disease_mobilenetv2.keras` (`24.58 MB` — under GitHub's 100 MB standard file limit; Git LFS is not required unless future models exceed 50–100 MB)
  - `class_indices.json` (`5.60 KB`)
  - `evaluation_report.json` (`32.71 KB`)

To retrain from a local PlantVillage folder (optional):

```powershell
cd backend
python -m ml.train --dataset-dir <path-to-plantvillage> --initial-epochs 10 --fine-tune-epochs 10
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, active modules, and current stage metadata |
| `POST` | `/api/advisory/chat` | Submit crop advisory question (supports RAG grounding + optional MongoDB save) |
| `GET` | `/api/knowledge/status` | Knowledge base document count, categories, and FAISS index availability |
| `POST` | `/api/knowledge/ingest` | Chunk, embed, and persist documents into FAISS |
| `POST` | `/api/knowledge/search` | Direct cosine-similarity search against indexed knowledge chunks |
| `GET` | `/api/model/status` | CNN readiness, class count, and evaluation summary metrics |
| `POST` | `/api/disease/predict` | Upload leaf image (`multipart/form-data`, `image` field, max 10 MB) for CNN classification + Gemini guidance |
| `GET` | `/api/database/status` | Safe MongoDB connectivity & collection status (credentials redacted) |
| `GET` | `/api/history/advisory` | List saved advisory sessions scoped by `X-Client-ID` |
| `GET` | `/api/history/advisory/<session_id>` | Retrieve ordered messages & RAG references for a session |
| `GET` | `/api/history/disease` | List saved disease scan records scoped by `X-Client-ID` |

---

## Testing Instructions

Run the complete Stage 1–7 backend test suite (from repository root):

```powershell
backend\venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```

*(Note: `test_advisory.py` and `test_rag.py` include live Gemini integration checks that require network access and a valid `GEMINI_API_KEY` in `backend/.env`.)*

Verify the React production build:

```powershell
npm --prefix frontend run build
```

---

## Current Limitations

- **Workspace Isolation vs. Authentication:** History records use `X-Client-ID` stored in browser `localStorage` for workspace separation in academic demos. This is **not** user authentication or cryptographic access control.
- **Illustrative Knowledge Base:** Starter documents in `backend/knowledge_base/documents/` are illustrative placeholders rather than verified extension publications; ingest verified documents for domain reliance.
- **Database Configuration:** MongoDB persistence requires a configured and running MongoDB instance (`MONGODB_URI` in `backend/.env`).
- **Class-Level CNN Recall:** While overall PlantVillage test accuracy is `96.97%`, per-class recall varies (for example, `Tomato___Early_blight` achieved `68.67%` recall in `evaluation_report.json` and may occasionally confuse visually similar blights).
- **External API Dependency:** Advisory guidance and RAG embeddings depend on Google Gemini API availability and quota; when Gemini fails, `/api/disease/predict` still returns the local MobileNetV2 prediction with an explicit guidance-unavailable notice.
