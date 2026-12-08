import { useCallback, useEffect, useState } from "react";
import { getClientId } from "../utils/clientIdentity.js";
import FormattedAdvice from "./FormattedAdvice.jsx";

function formatTimestamp(isoString) {
  if (!isoString) return "Unknown date";
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return isoString;
  return dt.toLocaleString();
}

export default function HistoryPage({ apiBaseUrl }) {
  const [activeTab, setActiveTab] = useState("advisory");
  const [dbStatus, setDbStatus] = useState({
    loading: true,
    data: null,
    error: "",
  });

  const [advisoryState, setAdvisoryState] = useState({
    loading: false,
    sessions: [],
    total: 0,
    error: "",
  });
  const [selectedSessionId, setSelectedSessionId] = useState(null);
  const [sessionDetail, setSessionDetail] = useState({
    loading: false,
    session: null,
    messages: [],
    error: "",
  });

  const [diseaseState, setDiseaseState] = useState({
    loading: false,
    predictions: [],
    total: 0,
    error: "",
  });
  const [expandedPredId, setExpandedPredId] = useState(null);

  const clientId = getClientId();

  const fetchAllHistory = useCallback(async () => {
    setDbStatus((prev) => ({ ...prev, loading: true, error: "" }));
    setAdvisoryState((prev) => ({ ...prev, loading: true, error: "" }));
    setDiseaseState((prev) => ({ ...prev, loading: true, error: "" }));

    try {
      const dbResp = await fetch(`${apiBaseUrl}/api/database/status`);
      const dbData = await dbResp.json();
      setDbStatus({ loading: false, data: dbData, error: "" });

      if (!dbData.connected) {
        const msg =
          dbData.message ||
          "MongoDB is currently unavailable. History cannot be loaded.";
        setAdvisoryState({ loading: false, sessions: [], total: 0, error: msg });
        setDiseaseState({
          loading: false,
          predictions: [],
          total: 0,
          error: msg,
        });
        return;
      }

      const headers = { "X-Client-ID": clientId };
      const [advResp, disResp] = await Promise.all([
        fetch(`${apiBaseUrl}/api/history/advisory`, { headers }),
        fetch(`${apiBaseUrl}/api/history/disease`, { headers }),
      ]);

      const advData = await advResp.json();
      if (!advResp.ok) {
        setAdvisoryState({
          loading: false,
          sessions: [],
          total: 0,
          error: advData?.error || "Unable to load advisory history.",
        });
      } else {
        const sessions = advData.sessions || [];
        setAdvisoryState({
          loading: false,
          sessions,
          total: advData.total ?? sessions.length,
          error: "",
        });
      }

      const disData = await disResp.json();
      if (!disResp.ok) {
        setDiseaseState({
          loading: false,
          predictions: [],
          total: 0,
          error: disData?.error || "Unable to load disease prediction history.",
        });
      } else {
        const predictions = disData.predictions || [];
        setDiseaseState({
          loading: false,
          predictions,
          total: disData.total ?? predictions.length,
          error: "",
        });
      }
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Unable to reach the backend history API.";
      setDbStatus({ loading: false, data: null, error: msg });
      setAdvisoryState({ loading: false, sessions: [], total: 0, error: msg });
      setDiseaseState({ loading: false, predictions: [], total: 0, error: msg });
    }
  }, [apiBaseUrl, clientId]);

  useEffect(() => {
    fetchAllHistory();
  }, [fetchAllHistory]);

  const loadSessionDetail = async (sessionId) => {
    setSelectedSessionId(sessionId);
    setSessionDetail({
      loading: true,
      session: null,
      messages: [],
      error: "",
    });

    try {
      const resp = await fetch(
        `${apiBaseUrl}/api/history/advisory/${encodeURIComponent(sessionId)}`,
        { headers: { "X-Client-ID": clientId } }
      );
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data?.error || `HTTP ${resp.status}`);
      }
      setSessionDetail({
        loading: false,
        session: data.session,
        messages: data.messages || [],
        error: "",
      });
    } catch (err) {
      setSessionDetail({
        loading: false,
        session: null,
        messages: [],
        error:
          err instanceof Error
            ? err.message
            : "Unable to load conversation messages.",
      });
    }
  };

  const dbConnected = Boolean(dbStatus.data?.connected);

  return (
    <section className="advisory-section" aria-labelledby="history-title">
      <div className="advisory-header">
        <div>
          <span className="hero-eyebrow">Stage 6 • MongoDB Persistence</span>
          <h1 id="history-title" className="advisory-title">
            History &amp; Saved Records
          </h1>
          <p className="advisory-subtitle">
            Review past agricultural advisory conversations, retrieved RAG sources,
            and crop leaf disease predictions saved for this browser workspace.
          </p>
        </div>

        <button
          type="button"
          className="secondary-btn"
          onClick={fetchAllHistory}
          disabled={dbStatus.loading}
        >
          {dbStatus.loading ? "Refreshing..." : "Refresh History"}
        </button>
      </div>

      <div className="kb-status-bar">
        <div className="kb-status-info">
          <span
            className={`kb-dot ${dbConnected ? "kb-dot-ready" : "kb-dot-empty"}`}
          />
          <div>
            <strong>MongoDB Status: </strong>
            {dbStatus.loading ? (
              <span>Checking database connectivity...</span>
            ) : dbStatus.error ? (
              <span className="kb-error-text">{dbStatus.error}</span>
            ) : dbConnected ? (
              <span>
                Connected to <code>{dbStatus.data.database}</code> (
                {dbStatus.data.latency_ms} ms)
              </span>
            ) : (
              <span>{dbStatus.data?.message}</span>
            )}
          </div>
        </div>

        <div className="nav-tabs" role="tablist" aria-label="History Categories">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "advisory"}
            className={`nav-tab ${activeTab === "advisory" ? "active" : ""}`}
            onClick={() => setActiveTab("advisory")}
          >
            Advisory Chats ({advisoryState.total})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "disease"}
            className={`nav-tab ${activeTab === "disease" ? "active" : ""}`}
            onClick={() => setActiveTab("disease")}
          >
            Disease Scans ({diseaseState.total})
          </button>
        </div>
      </div>

      <div className="rag-empty-notice">
        <strong>Workspace Privacy Note:</strong> Records are partitioned per
        browser using a local workspace identifier (<code>X-Client-ID</code>). Full
        user login/authentication is not yet implemented.
      </div>

      {activeTab === "advisory" ? (
        <div className="history-split">
          <div className="advisory-form-card">
            <h2 className="panel-title">Advisory Sessions</h2>

            {advisoryState.loading && (
              <div className="loading-card" role="status">
                <span className="spinner" aria-hidden="true" />
                <div>
                  <strong>Loading advisory sessions...</strong>
                </div>
              </div>
            )}

            {!advisoryState.loading && advisoryState.error && (
              <div className="error-banner" role="alert">
                {advisoryState.error}
              </div>
            )}

            {!advisoryState.loading &&
              !advisoryState.error &&
              advisoryState.sessions.length === 0 && (
                <div className="chat-empty">
                  <h3>No saved advisory conversations</h3>
                  <p>
                    Submit a question in <strong>AI Advisory</strong> while MongoDB
                    is connected to see saved conversations here.
                  </p>
                </div>
              )}

            <div className="history-session-list">
              {advisoryState.sessions.map((sess) => (
                <button
                  key={sess.session_id}
                  type="button"
                  className={`history-session-item ${
                    selectedSessionId === sess.session_id ? "active" : ""
                  }`}
                  onClick={() => loadSessionDetail(sess.session_id)}
                >
                  <strong>{sess.title || sess.crop_name}</strong>
                  <div className="history-item-meta">
                    <span>{sess.location}</span>
                    <span>•</span>
                    <span>{sess.language}</span>
                    <span>•</span>
                    <span>{sess.message_count || 0} msgs</span>
                  </div>
                  <span className="history-date">
                    {formatTimestamp(sess.updated_at || sess.created_at)}
                  </span>
                </button>
              ))}
            </div>
          </div>

          <div className="chat-panel">
            <div className="chat-panel-header">
              <h2 className="panel-title">Conversation Transcript</h2>
              <p className="chat-panel-note">
                Saved questions, AI recommendations, and retrieved RAG sources
              </p>
            </div>

            <div className="chat-feed">
              {!selectedSessionId && !sessionDetail.loading && (
                <div className="chat-empty">
                  <h3>Select a conversation</h3>
                  <p>
                    Choose an advisory session on the left to inspect its full
                    messages and RAG source references.
                  </p>
                </div>
              )}

              {sessionDetail.loading && (
                <div className="loading-card" role="status">
                  <span className="spinner" aria-hidden="true" />
                  <div>
                    <strong>Loading conversation messages...</strong>
                  </div>
                </div>
              )}

              {sessionDetail.error && (
                <div className="error-banner" role="alert">
                  {sessionDetail.error}
                </div>
              )}

              {!sessionDetail.loading &&
                sessionDetail.messages.map((msg) => (
                  <article
                    key={msg.message_id}
                    className={`chat-bubble ${
                      msg.role === "user" ? "chat-bubble-user" : "chat-bubble-ai"
                    }`}
                  >
                    <div className="chat-bubble-meta">
                      <span className="chat-role">
                        {msg.role === "user" ? "Farmer Query" : "AgriGen AI"}
                      </span>
                      <span className="history-date">
                        {formatTimestamp(msg.created_at)}
                      </span>
                    </div>

                    {msg.role === "user" && msg.context && (
                      <div className="chat-context-tags">
                        <span>{msg.context.crop_name}</span>
                        <span>{msg.context.soil_type}</span>
                        <span>{msg.context.location}</span>
                        <span>{msg.context.season}</span>
                        <span>{msg.context.language}</span>
                      </div>
                    )}

                    {msg.role === "user" ? (
                      <p className="chat-user-text">{msg.content}</p>
                    ) : (
                      <>
                        {msg.rag && (
                          <div className="rag-status-row">
                            <span
                              className={`rag-badge ${
                                msg.rag.retrieval_status === "grounded"
                                  ? "rag-badge-grounded"
                                  : "rag-badge-empty"
                              }`}
                            >
                              {msg.rag.retrieval_status === "grounded"
                                ? `Knowledge Base Grounded (${msg.rag.retrieved_count} sources)`
                                : msg.rag.retrieval_status}
                            </span>
                          </div>
                        )}
                        <FormattedAdvice text={msg.content} />
                        {msg.rag?.sources?.length > 0 && (
                          <div className="rag-sources-box">
                            <h4 className="rag-sources-title">
                              Retrieved Sources
                            </h4>
                            <div className="rag-sources-list">
                              {msg.rag.sources.map((src, idx) => (
                                <div key={idx} className="rag-source-card">
                                  <div className="rag-source-top">
                                    <strong className="rag-source-name">
                                      {src.title}
                                    </strong>
                                    {typeof src.similarity_score === "number" && (
                                      <span className="rag-score-pill">
                                        Similarity: {src.similarity_score.toFixed(2)}
                                      </span>
                                    )}
                                  </div>
                                  <div className="rag-source-meta">
                                    <span>{src.category}</span>
                                    {src.is_illustrative && (
                                      <span className="rag-illustrative-tag">
                                        Illustrative Sample
                                      </span>
                                    )}
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </>
                    )}
                  </article>
                ))}
            </div>
          </div>
        </div>
      ) : (
        <div className="advisory-form-card">
          <h2 className="panel-title">Crop Disease Prediction History</h2>

          {diseaseState.loading && (
            <div className="loading-card" role="status">
              <span className="spinner" aria-hidden="true" />
              <div>
                <strong>Loading disease predictions...</strong>
              </div>
            </div>
          )}

          {!diseaseState.loading && diseaseState.error && (
            <div className="error-banner" role="alert">
              {diseaseState.error}
            </div>
          )}

          {!diseaseState.loading &&
            !diseaseState.error &&
            diseaseState.predictions.length === 0 && (
              <div className="chat-empty">
                <h3>No saved disease predictions</h3>
                <p>
                  Analyze a leaf image in <strong>Disease Detection</strong> while
                  MongoDB is connected to record predictions here (images are never
                  stored as raw binaries).
                </p>
              </div>
            )}

          <div className="disease-history-grid">
            {diseaseState.predictions.map((item) => {
              const pct = (Number(item.confidence || 0) * 100).toFixed(2);
              const isExpanded = expandedPredId === item.prediction_id;
              return (
                <article key={item.prediction_id} className="prediction-card">
                  <div className="prediction-header">
                    <div>
                      <span className="prediction-crop">{item.crop}</span>
                      <h3 className="prediction-disease">{item.disease}</h3>
                    </div>
                    <span
                      className={`rag-badge ${
                        item.is_healthy
                          ? "rag-badge-grounded"
                          : "rag-badge-empty"
                      }`}
                    >
                      {item.is_healthy ? "Healthy" : "Condition Detected"}
                    </span>
                  </div>

                  <div className="confidence-label-row">
                    <span>Confidence</span>
                    <strong>{pct}%</strong>
                  </div>

                  <div className="history-item-meta">
                    <span>File: {item.image_filename}</span>
                    <span>•</span>
                    <span>{formatTimestamp(item.created_at)}</span>
                  </div>

                  {item.guidance && (
                    <div>
                      <button
                        type="button"
                        className="secondary-btn"
                        onClick={() =>
                          setExpandedPredId(isExpanded ? null : item.prediction_id)
                        }
                      >
                        {isExpanded ? "Hide Guidance" : "View Saved Guidance"}
                      </button>
                      {isExpanded && (
                        <div className="history-guidance-body">
                          <FormattedAdvice text={item.guidance} />
                        </div>
                      )}
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
