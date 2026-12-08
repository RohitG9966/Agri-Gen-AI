import { useCallback, useEffect, useState } from "react";

const INTEGRATED_STACK = [
  {
    title: "AI Agricultural Advisory",
    tech: "Google Gemini API",
    description:
      "Multilingual, structured 6-section farming advisory tailored to crop, soil, season, location, fertilizer, and irrigation context, with bounded retries and transient model fallback.",
  },
  {
    title: "Knowledge Base & RAG",
    tech: "LangChain + FAISS",
    description:
      "Semantic cosine-similarity retrieval over categorized agricultural documents across 10 domains, displaying retrieved source titles, similarity scores, and illustrative-sample notices.",
  },
  {
    title: "Plant Disease Detection",
    tech: "TensorFlow + MobileNetV2",
    description:
      "Transfer-learning CNN trained on 54,305 PlantVillage RGB leaf images (38 classes, 96.97% test accuracy) paired with 5-section Gemini disease guidance.",
  },
];

export default function AboutPage({
  apiBaseUrl,
  healthState,
  onNavigate,
}) {
  const [diag, setDiag] = useState({
    loading: true,
    kb: null,
    model: null,
    error: "",
  });

  const loadDiagnostics = useCallback(async () => {
    setDiag((prev) => ({ ...prev, loading: true, error: "" }));
    try {
      const [kbResp, modelResp, dbResp] = await Promise.all([
        fetch(`${apiBaseUrl}/api/knowledge/status`),
        fetch(`${apiBaseUrl}/api/model/status`),
        fetch(`${apiBaseUrl}/api/database/status`),
      ]);
      const kbData = kbResp.ok ? await kbResp.json() : null;
      const modelData = modelResp.ok ? await modelResp.json() : null;
      const dbData = dbResp.ok ? await dbResp.json() : null;
      setDiag({
        loading: false,
        kb: kbData,
        model: modelData,
        db: dbData,
        error: "",
      });
    } catch (err) {
      setDiag({
        loading: false,
        kb: null,
        model: null,
        error:
          err instanceof Error
            ? err.message
            : "Unable to load live module diagnostics.",
      });
    }
  }, [apiBaseUrl]);

  useEffect(() => {
    loadDiagnostics();
  }, [loadDiagnostics]);

  return (
    <section className="advisory-section" aria-labelledby="about-title">
      <div className="advisory-header">
        <div>
          <span className="hero-eyebrow">Stage 5 • Integrated Platform</span>
          <h1 id="about-title" className="advisory-title">
            About AgriGen AI
          </h1>
          <p className="advisory-subtitle">
            AgriGen AI is an academic full-stack decision-support system integrating
            Gemini agricultural advisory, LangChain + FAISS retrieval-augmented
            generation, and MobileNetV2 plant leaf disease screening.
          </p>
        </div>

        <button
          type="button"
          className="secondary-btn"
          onClick={loadDiagnostics}
          disabled={diag.loading}
        >
          {diag.loading ? "Refreshing..." : "Refresh System Status"}
        </button>
      </div>

      <div className="module-grid">
        {INTEGRATED_STACK.map((item) => (
          <article key={item.title} className="module-card">
            <div className="module-top">
              <span className="module-tech">{item.tech}</span>
              <span className="module-status module-status-active">
                Integrated
              </span>
            </div>
            <h3>{item.title}</h3>
            <p>{item.description}</p>
          </article>
        ))}
      </div>

      <div className="about-grid">
        <article className="advisory-form-card">
          <h2 className="panel-title">Live Module Diagnostics</h2>
          {diag.error && (
            <div className="error-banner" role="alert">
              {diag.error}
            </div>
          )}

          <div className="about-stat-list">
            <div className="about-stat-row">
              <span>Backend API</span>
              <strong>
                {healthState.status === "online"
                  ? `Online (Stage ${healthState.payload?.stage ?? 5})`
                  : "Offline"}
              </strong>
            </div>
            <div className="about-stat-row">
              <span>FAISS Knowledge Base</span>
              <strong>
                {diag.loading
                  ? "Checking..."
                  : diag.kb?.index_ready
                  ? `Ready (${diag.kb.total_documents} docs / ${diag.kb.total_chunks} chunks)`
                  : `Not Indexed (${diag.kb?.source_file_count ?? 0} source files)`}
              </strong>
            </div>
            <div className="about-stat-row">
              <span>Disease CNN (MobileNetV2)</span>
              <strong>
                {diag.loading
                  ? "Checking..."
                  : diag.model?.model_ready
                  ? `Ready (${diag.model.class_count} classes${
                      typeof diag.model.evaluation?.test_accuracy === "number"
                        ? `, ${(diag.model.evaluation.test_accuracy * 100).toFixed(2)}% test acc`
                        : ""
                    })`
                  : "Model Not Available"}
              </strong>
            </div>
            <div className="about-stat-row">
              <span>Database Persistence (MongoDB)</span>
              <strong>
                {diag.loading
                  ? "Checking..."
                  : diag.db?.connected
                  ? `Connected (${diag.db.database})`
                  : diag.db?.status === "not_configured"
                  ? "Not Configured"
                  : "Unavailable (Non-blocking)"}
              </strong>
            </div>
          </div>

          <div className="hero-actions">
            <button
              type="button"
              className="primary-btn"
              onClick={() => onNavigate("advisory")}
            >
              Open AI Advisory
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={() => onNavigate("disease")}
            >
              Open Disease Detection
            </button>
          </div>
        </article>

        <article className="advisory-form-card">
          <h2 className="panel-title">Responsible AI &amp; Academic Scope</h2>
          <p className="about-copy">
            AgriGen AI is built for educational and agricultural decision-support
            research. Visual leaf classifications and generative recommendations
            are screening aids rather than definitive agronomic or laboratory
            diagnoses.
          </p>
          <ul className="about-guidelines">
            <li>
              <strong>No Fabricated Sources:</strong> When the FAISS knowledge base
              is empty or lacks matches above threshold, the advisory explicitly
              notifies you.
            </li>
            <li>
              <strong>Illustrative Samples Labeled:</strong> Built-in sample
              documents are clearly marked as illustrative rather than
              authoritative extension publications.
            </li>
            <li>
              <strong>Expert Verification:</strong> Always consult a local
              agricultural extension officer, Krishi Vigyan Kendra (KVK), or
              soil/plant pathology lab before applying chemical treatments.
            </li>
          </ul>
        </article>
      </div>
    </section>
  );
}
