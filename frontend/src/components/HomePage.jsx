const SYSTEM_MODULES = [
  {
    title: "AI Crop Advisory",
    tech: "Google Gemini API",
    description:
      "Context-aware agricultural guidance for crop selection, irrigation scheduling, soil care, and seasonal planning.",
    status: "Active (Stage 2)",
    active: true,
  },
  {
    title: "Knowledge Base RAG",
    tech: "LangChain + FAISS",
    description:
      "Retrieval-augmented responses grounded in categorized agricultural documents using cosine similarity.",
    status: "Active (Stage 3)",
    active: true,
  },
  {
    title: "Plant Disease Detection",
    tech: "TensorFlow + MobileNetV2",
    description:
      "Convolutional neural network image classification on PlantVillage leaves with Gemini disease guidance.",
    status: "Active (Stage 4)",
    active: true,
  },
  {
    title: "Records & Query History",
    tech: "Flask + MongoDB",
    description:
      "Persistent crop advisory sessions, RAG references, and disease scan metadata (no raw image binaries stored).",
    status: "Active (Stage 6)",
    active: true,
  },
];

export default function HomePage({
  healthState,
  onCheckHealth,
  onOpenAdvisory,
  onOpenDisease,
  onOpenHistory,
  onOpenAbout,
}) {
  return (
    <>
      <section className="hero">
        <span className="hero-eyebrow">Academic Full-Stack Project</span>
        <h1 className="hero-title">AgriGen AI</h1>
        <p className="hero-subtitle">
          Intelligent Agricultural Advisory and Crop Information Assistant
        </p>
        <p className="hero-description">
          A full-stack agricultural decision-support platform built with React,
          Python Flask, Google Gemini, LangChain with FAISS, MongoDB, and
          MobileNetV2 computer vision. Use the AI Agricultural Advisory workspace
          to submit crop, soil, season, and irrigation queries in your preferred
          language.
        </p>
        <div className="hero-actions">
          <button
            type="button"
            className="primary-btn"
            onClick={onOpenAdvisory}
          >
            Open AI Agricultural Advisory
          </button>
          <button
            type="button"
            className="secondary-btn"
            onClick={onOpenDisease}
          >
            Open Crop Disease Detection
          </button>
          <button
            type="button"
            className="secondary-btn"
            onClick={onOpenHistory}
          >
            History &amp; Records
          </button>
          <button
            type="button"
            className="secondary-btn"
            onClick={onOpenAbout}
          >
            About AgriGen AI
          </button>
        </div>
      </section>

      <section aria-labelledby="architecture-heading">
        <div className="section-header">
          <h2 id="architecture-heading" className="section-title">
            System Architecture Overview
          </h2>
          <p className="section-note">
            Stage 6 adds MongoDB persistence for advisory conversations and disease predictions
          </p>
        </div>

        <div className="module-grid">
          {SYSTEM_MODULES.map((mod) => (
            <article key={mod.title} className="module-card">
              <div className="module-top">
                <span className="module-tech">{mod.tech}</span>
                <span
                  className={`module-status ${
                    mod.active ? "module-status-active" : ""
                  }`}
                >
                  {mod.status}
                </span>
              </div>
              <h3>{mod.title}</h3>
              <p>{mod.description}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="status-panel" aria-labelledby="health-heading">
        <div>
          <h2 id="health-heading">Flask Backend Health Check</h2>
          <p>
            Verifies live connectivity with <code>GET /api/health</code>.
          </p>
          {healthState.status === "online" && healthState.payload && (
            <pre className="status-details">
              {JSON.stringify(healthState.payload, null, 2)}
            </pre>
          )}
          {healthState.status === "offline" && (
            <p className="status-details">
              Backend server not detected ({healthState.error}). Start the Flask
              server in <code>backend/</code> to inspect live health status.
            </p>
          )}
        </div>

        <button
          type="button"
          className="refresh-btn"
          onClick={onCheckHealth}
          disabled={healthState.status === "checking"}
        >
          {healthState.status === "checking" ? "Checking..." : "Check /api/health"}
        </button>
      </section>
    </>
  );
}
