import { useEffect, useRef, useState } from "react";
import { getClientId } from "../utils/clientIdentity.js";
import FormattedAdvice from "./FormattedAdvice.jsx";

const SOIL_OPTIONS = [
  "Alluvial",
  "Black / Regur",
  "Red & Yellow",
  "Laterite",
  "Loamy",
  "Sandy / Arid",
  "Clay",
  "Silty",
  "Peat / Organic",
  "Other",
];

const SEASON_OPTIONS = [
  "Kharif (Monsoon)",
  "Rabi (Winter)",
  "Zaid (Summer)",
  "Spring",
  "Autumn",
  "Year-Round / Perennial",
];

const FERTILIZER_OPTIONS = [
  "Organic / Compost",
  "NPK Balanced",
  "Urea (Nitrogen-Rich)",
  "DAP (Phosphorus-Rich)",
  "Potash (MOP)",
  "Biofertilizer",
  "Vermicompost",
  "None / Unsure",
];

const IRRIGATION_OPTIONS = [
  "Drip Irrigation",
  "Sprinkler",
  "Flood / Furrow",
  "Rainfed",
  "Canal / Tube Well",
  "Basin Irrigation",
];

const LANGUAGE_OPTIONS = [
  "English",
  "Hindi",
  "Tamil",
  "Telugu",
  "Marathi",
  "Bengali",
  "Kannada",
  "Punjabi",
  "Spanish",
  "French",
];

const CROP_SUGGESTIONS = [
  "Rice",
  "Wheat",
  "Maize",
  "Tomato",
  "Potato",
  "Cotton",
  "Sugarcane",
  "Soybean",
  "Groundnut",
  "Onion",
];

const INITIAL_FORM = {
  crop_name: "",
  soil_type: "Loamy",
  location: "",
  season: "Kharif (Monsoon)",
  fertilizer_type: "Organic / Compost",
  irrigation_method: "Drip Irrigation",
  language: "English",
  user_query: "",
};

export default function AdvisoryPage({
  apiBaseUrl,
  prefill = null,
  onPrefillConsumed,
}) {
  const [form, setForm] = useState(INITIAL_FORM);
  const [messages, setMessages] = useState([]);
  const [sessionId, setSessionId] = useState(null);
  const [persistenceNote, setPersistenceNote] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [fieldErrors, setFieldErrors] = useState({});
  const [kbStatus, setKbStatus] = useState({
    loading: true,
    ingesting: false,
    data: null,
    error: "",
  });
  const chatEndRef = useRef(null);

  const fetchKnowledgeStatus = async () => {
    setKbStatus((prev) => ({ ...prev, loading: true, error: "" }));
    try {
      const response = await fetch(`${apiBaseUrl}/api/knowledge/status`);
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data?.error || `HTTP ${response.status}`);
      }
      setKbStatus((prev) => ({ ...prev, loading: false, data, error: "" }));
    } catch (err) {
      setKbStatus((prev) => ({
        ...prev,
        loading: false,
        error:
          err instanceof Error
            ? err.message
            : "Unable to check knowledge base status.",
      }));
    }
  };

  useEffect(() => {
    fetchKnowledgeStatus();
  }, [apiBaseUrl]);

  useEffect(() => {
    if (!prefill) return;
    setForm((prev) => ({
      ...prev,
      crop_name: prefill.crop_name ?? prev.crop_name,
      language: prefill.language ?? prev.language,
      user_query: prefill.user_query ?? prev.user_query,
    }));
    onPrefillConsumed?.();
  }, [prefill, onPrefillConsumed]);

  const handleIngestKnowledge = async () => {
    setKbStatus((prev) => ({ ...prev, ingesting: true, error: "" }));
    try {
      const response = await fetch(`${apiBaseUrl}/api/knowledge/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data?.error || `HTTP ${response.status}`);
      }
      await fetchKnowledgeStatus();
      setKbStatus((prev) => ({ ...prev, ingesting: false, error: "" }));
    } catch (err) {
      setKbStatus((prev) => ({
        ...prev,
        ingesting: false,
        error:
          err instanceof Error
            ? err.message
            : "Knowledge base ingestion failed.",
      }));
    }
  };

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  const handleFieldChange = (event) => {
    const { name, value } = event.target;
    setForm((prev) => ({ ...prev, [name]: value }));
    if (fieldErrors[name]) {
      setFieldErrors((prev) => {
        const next = { ...prev };
        delete next[name];
        return next;
      });
    }
  };

  const validateForm = () => {
    const errors = {};
    if (!form.crop_name.trim()) errors.crop_name = "Crop Name is required.";
    if (!form.soil_type.trim()) errors.soil_type = "Soil Type is required.";
    if (!form.location.trim()) errors.location = "Location is required.";
    if (!form.season.trim()) errors.season = "Season is required.";
    if (!form.fertilizer_type.trim())
      errors.fertilizer_type = "Fertilizer Type is required.";
    if (!form.irrigation_method.trim())
      errors.irrigation_method = "Irrigation Method is required.";
    if (!form.language.trim())
      errors.language = "Language Preference is required.";
    if (!form.user_query.trim()) errors.user_query = "User Query is required.";
    return errors;
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setErrorMessage("");

    const validation = validateForm();
    if (Object.keys(validation).length > 0) {
      setFieldErrors(validation);
      setErrorMessage("Please complete all required agricultural input fields.");
      return;
    }

    const payload = {
      crop_name: form.crop_name.trim(),
      soil_type: form.soil_type.trim(),
      location: form.location.trim(),
      season: form.season.trim(),
      fertilizer_type: form.fertilizer_type.trim(),
      irrigation_method: form.irrigation_method.trim(),
      language: form.language.trim(),
      user_query: form.user_query.trim(),
      session_id: sessionId || undefined,
      history: messages.slice(-6).map((msg) => ({
        role: msg.role,
        content: msg.content,
      })),
    };

    const userEntry = {
      id: `user-${Date.now()}`,
      role: "user",
      content: payload.user_query,
      context: {
        crop: payload.crop_name,
        soil: payload.soil_type,
        location: payload.location,
        season: payload.season,
        fertilizer: payload.fertilizer_type,
        irrigation: payload.irrigation_method,
        language: payload.language,
      },
    };

    setMessages((prev) => [...prev, userEntry]);
    setIsLoading(true);

    try {
      const response = await fetch(`${apiBaseUrl}/api/advisory/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Client-ID": getClientId(),
        },
        body: JSON.stringify(payload),
      });

      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }

      if (!response.ok) {
        if (data?.details && typeof data.details === "object") {
          setFieldErrors(data.details);
        }
        throw new Error(
          data?.error ||
            `Request failed with status ${response.status}. Please try again.`
        );
      }

      if (!data?.advice) {
        throw new Error("Received an empty advisory response from the server.");
      }

      const assistantEntry = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        content: data.advice,
        model: data.model,
        language: data.language,
        timestamp: data.timestamp,
        rag: data.rag || null,
      };

      if (data.session_id) {
        setSessionId(data.session_id);
      }
      setPersistenceNote(
        data.persisted === false && data.persistence_note
          ? data.persistence_note
          : ""
      );

      setMessages((prev) => [...prev, assistantEntry]);
      setForm((prev) => ({ ...prev, user_query: "" }));
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : "Unable to reach the advisory server. Check that Flask is running."
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleClearConversation = () => {
    setMessages([]);
    setSessionId(null);
    setPersistenceNote("");
    setErrorMessage("");
    setFieldErrors({});
  };

  return (
    <section className="advisory-section" aria-labelledby="advisory-title">
      <div className="advisory-header">
        <div>
          <span className="hero-eyebrow">Stage 3 • LangChain + FAISS RAG Advisory</span>
          <h1 id="advisory-title" className="advisory-title">
            AI Agricultural Advisory Assistant
          </h1>
          <p className="advisory-subtitle">
            Provide your crop, soil, climate, and irrigation context to receive
            RAG-grounded agricultural recommendations in your preferred language.
          </p>
        </div>

        <button
          type="button"
          className="secondary-btn"
          onClick={handleClearConversation}
          disabled={isLoading || (messages.length === 0 && !errorMessage)}
        >
          Clear Conversation
        </button>
      </div>

      <div className="kb-status-bar">
        <div className="kb-status-info">
          <span
            className={`kb-dot ${
              kbStatus.data?.index_ready ? "kb-dot-ready" : "kb-dot-empty"
            }`}
          />
          <div>
            <strong>Agricultural Knowledge Base (FAISS): </strong>
            {kbStatus.loading ? (
              <span>Checking index status...</span>
            ) : kbStatus.error ? (
              <span className="kb-error-text">{kbStatus.error}</span>
            ) : kbStatus.data?.index_ready ? (
              <span>
                Indexed {kbStatus.data.total_documents} document(s) ({kbStatus.data.total_chunks}{" "}
                chunks) across {kbStatus.data.categories?.length || 0} categories
              </span>
            ) : (
              <span>
                No FAISS index built yet ({kbStatus.data?.source_file_count || 0}{" "}
                source document(s) available)
              </span>
            )}
          </div>
        </div>

        <button
          type="button"
          className="secondary-btn"
          onClick={handleIngestKnowledge}
          disabled={kbStatus.ingesting || kbStatus.loading}
        >
          {kbStatus.ingesting ? "Indexing Documents..." : "Sync / Ingest Knowledge Base"}
        </button>
      </div>

      {errorMessage && (
        <div className="error-banner" role="alert">
          <strong>Advisory Notice:</strong> {errorMessage}
        </div>
      )}

      {persistenceNote && (
        <div className="rag-empty-notice" role="status">
          {persistenceNote}
        </div>
      )}

      <div className="advisory-grid">
        <form className="advisory-form-card" onSubmit={handleSubmit} noValidate>
          <h2 className="panel-title">Farm &amp; Crop Parameters</h2>

          <div className="form-row-2">
            <div className="form-group">
              <label htmlFor="crop_name">Crop Name *</label>
              <input
                id="crop_name"
                name="crop_name"
                type="text"
                list="crop-suggestions"
                placeholder="e.g., Rice, Wheat, Tomato"
                value={form.crop_name}
                onChange={handleFieldChange}
                disabled={isLoading}
                required
              />
              <datalist id="crop-suggestions">
                {CROP_SUGGESTIONS.map((crop) => (
                  <option key={crop} value={crop} />
                ))}
              </datalist>
              {fieldErrors.crop_name && (
                <span className="field-error">{fieldErrors.crop_name}</span>
              )}
            </div>

            <div className="form-group">
              <label htmlFor="soil_type">Soil Type *</label>
              <select
                id="soil_type"
                name="soil_type"
                value={form.soil_type}
                onChange={handleFieldChange}
                disabled={isLoading}
              >
                {SOIL_OPTIONS.map((soil) => (
                  <option key={soil} value={soil}>
                    {soil}
                  </option>
                ))}
              </select>
              {fieldErrors.soil_type && (
                <span className="field-error">{fieldErrors.soil_type}</span>
              )}
            </div>
          </div>

          <div className="form-row-2">
            <div className="form-group">
              <label htmlFor="location">Location *</label>
              <input
                id="location"
                name="location"
                type="text"
                placeholder="e.g., Nashik, Maharashtra"
                value={form.location}
                onChange={handleFieldChange}
                disabled={isLoading}
                required
              />
              {fieldErrors.location && (
                <span className="field-error">{fieldErrors.location}</span>
              )}
            </div>

            <div className="form-group">
              <label htmlFor="season">Season *</label>
              <select
                id="season"
                name="season"
                value={form.season}
                onChange={handleFieldChange}
                disabled={isLoading}
              >
                {SEASON_OPTIONS.map((season) => (
                  <option key={season} value={season}>
                    {season}
                  </option>
                ))}
              </select>
              {fieldErrors.season && (
                <span className="field-error">{fieldErrors.season}</span>
              )}
            </div>
          </div>

          <div className="form-row-2">
            <div className="form-group">
              <label htmlFor="fertilizer_type">Fertilizer Type *</label>
              <select
                id="fertilizer_type"
                name="fertilizer_type"
                value={form.fertilizer_type}
                onChange={handleFieldChange}
                disabled={isLoading}
              >
                {FERTILIZER_OPTIONS.map((fert) => (
                  <option key={fert} value={fert}>
                    {fert}
                  </option>
                ))}
              </select>
              {fieldErrors.fertilizer_type && (
                <span className="field-error">{fieldErrors.fertilizer_type}</span>
              )}
            </div>

            <div className="form-group">
              <label htmlFor="irrigation_method">Irrigation Method *</label>
              <select
                id="irrigation_method"
                name="irrigation_method"
                value={form.irrigation_method}
                onChange={handleFieldChange}
                disabled={isLoading}
              >
                {IRRIGATION_OPTIONS.map((method) => (
                  <option key={method} value={method}>
                    {method}
                  </option>
                ))}
              </select>
              {fieldErrors.irrigation_method && (
                <span className="field-error">{fieldErrors.irrigation_method}</span>
              )}
            </div>
          </div>

          <div className="form-group">
            <label htmlFor="language">Language Preference *</label>
            <select
              id="language"
              name="language"
              value={form.language}
              onChange={handleFieldChange}
              disabled={isLoading}
            >
              {LANGUAGE_OPTIONS.map((lang) => (
                <option key={lang} value={lang}>
                  {lang}
                </option>
              ))}
            </select>
            {fieldErrors.language && (
              <span className="field-error">{fieldErrors.language}</span>
            )}
          </div>

          <div className="form-group">
            <label htmlFor="user_query">User Query *</label>
            <textarea
              id="user_query"
              name="user_query"
              rows={4}
              placeholder="Describe your crop question, soil concern, irrigation plan, or symptom..."
              value={form.user_query}
              onChange={handleFieldChange}
              disabled={isLoading}
              required
            />
            {fieldErrors.user_query && (
              <span className="field-error">{fieldErrors.user_query}</span>
            )}
          </div>

          <div className="form-actions">
            <button
              type="submit"
              className="primary-btn full-width"
              disabled={isLoading}
            >
              {isLoading ? "Generating Advisory..." : "Submit Query"}
            </button>
          </div>
        </form>

        <div className="chat-panel" aria-label="Advisory Conversation">
          <div className="chat-panel-header">
            <div>
              <h2 className="panel-title">Advisory Conversation &amp; AI Response</h2>
              <p className="chat-panel-note">
                Structured 6-part guidance generated securely via the Flask Gemini API
              </p>
            </div>
          </div>

          <div className="chat-feed">
            {messages.length === 0 && !isLoading && (
              <div className="chat-empty">
                <h3>Ready for your agricultural query</h3>
                <p>
                  Fill out the farm parameters on the left and submit a question.
                  Each AI response covers:
                </p>
                <ul>
                  <li>1. Understanding the Query</li>
                  <li>2. Recommended Farming Practice</li>
                  <li>3. Fertilizer Suggestions</li>
                  <li>4. Irrigation Recommendations</li>
                  <li>5. Disease and Pest Prevention</li>
                  <li>6. Additional Tips</li>
                </ul>
              </div>
            )}

            {messages.map((msg) => (
              <article
                key={msg.id}
                className={`chat-bubble ${
                  msg.role === "user" ? "chat-bubble-user" : "chat-bubble-ai"
                }`}
              >
                <div className="chat-bubble-meta">
                  <span className="chat-role">
                    {msg.role === "user" ? "Farmer Query" : "AgriGen AI"}
                  </span>
                  {msg.role === "assistant" && msg.language && (
                    <span className="chat-lang-tag">{msg.language}</span>
                  )}
                </div>

                {msg.role === "user" && msg.context && (
                  <div className="chat-context-tags">
                    <span>{msg.context.crop}</span>
                    <span>{msg.context.soil}</span>
                    <span>{msg.context.location}</span>
                    <span>{msg.context.season}</span>
                    <span>{msg.context.fertilizer}</span>
                    <span>{msg.context.irrigation}</span>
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
                            ? `Knowledge Base Grounded (${msg.rag.retrieved_count} source${
                                msg.rag.retrieved_count === 1 ? "" : "s"
                              })`
                            : msg.rag.retrieval_status === "knowledge_base_empty"
                            ? "Knowledge Base Empty (No Indexed Documents)"
                            : msg.rag.retrieval_status === "knowledge_base_unavailable"
                            ? "Knowledge Base Temporarily Unavailable"
                            : `No Sources Met Threshold (${msg.rag.threshold})`}
                        </span>
                      </div>
                    )}

                    <FormattedAdvice text={msg.content} />

                    {msg.rag && msg.rag.sources && msg.rag.sources.length > 0 && (
                      <div className="rag-sources-box">
                        <h4 className="rag-sources-title">
                          Retrieved Reference Sources
                        </h4>
                        {msg.rag.sources.some((src) => src.is_illustrative) && (
                          <p className="rag-illustrative-disclaimer">
                            Sources labeled <strong>Illustrative Sample</strong> are
                            demonstration records only and are not authoritative
                            agricultural manuals.
                          </p>
                        )}
                        <div className="rag-sources-list">
                          {msg.rag.sources.map((src, sIdx) => (
                            <div
                              key={`${src.relative_path}-${src.chunk_index}-${sIdx}`}
                              className="rag-source-card"
                            >
                              <div className="rag-source-top">
                                <strong className="rag-source-name">
                                  {src.title}
                                </strong>
                                {typeof src.similarity_score === "number" && (
                                  <span className="rag-score-pill">
                                    Cosine Similarity: {src.similarity_score.toFixed(2)}
                                  </span>
                                )}
                              </div>
                              <div className="rag-source-meta">
                                <span>{src.category}</span>
                                <span>•</span>
                                <span>{src.source}</span>
                                {src.is_illustrative && (
                                  <span className="rag-illustrative-tag">
                                    Illustrative Sample
                                  </span>
                                )}
                              </div>
                              {src.snippet && (
                                <p className="rag-source-snippet">{src.snippet}</p>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {msg.rag &&
                      (!msg.rag.sources || msg.rag.sources.length === 0) && (
                        <div className="rag-empty-notice">
                          No supporting knowledge base documents were retrieved for
                          this query. Verify or ingest authoritative documents for
                          grounded citations.
                        </div>
                      )}
                  </>
                )}
              </article>
            ))}

            {isLoading && (
              <div className="loading-card" role="status" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <div>
                  <strong>Consulting AgriGen AI...</strong>
                  <p>Preparing tailored recommendations in {form.language}.</p>
                </div>
              </div>
            )}

            <div ref={chatEndRef} />
          </div>
        </div>
      </div>
    </section>
  );
}
