import { useCallback, useEffect, useState } from "react";
import { getClientId } from "../utils/clientIdentity.js";
import FormattedAdvice from "./FormattedAdvice.jsx";

const ACCEPTED_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/bmp",
  "image/webp",
]);
const ACCEPTED_EXTENSIONS = /\.(jpe?g|png|bmp|webp)$/i;
const MAX_FILE_BYTES = 10 * 1024 * 1024;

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

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function DiseasePage({ apiBaseUrl, onAskAdvisory }) {
  const [modelStatus, setModelStatus] = useState({
    loading: true,
    data: null,
    error: "",
  });
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [language, setLanguage] = useState("English");
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [result, setResult] = useState(null);

  const fetchModelStatus = useCallback(async () => {
    setModelStatus((prev) => ({ ...prev, loading: true, error: "" }));
    try {
      const response = await fetch(`${apiBaseUrl}/api/model/status`);
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data?.error || `HTTP ${response.status}`);
      }
      setModelStatus({ loading: false, data, error: "" });
    } catch (err) {
      setModelStatus({
        loading: false,
        data: null,
        error:
          err instanceof Error
            ? err.message
            : "Unable to verify MobileNetV2 model status.",
      });
    }
  }, [apiBaseUrl]);

  useEffect(() => {
    fetchModelStatus();
  }, [fetchModelStatus]);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const handleFileSelection = (event) => {
    const file = event.target.files?.[0];
    setErrorMessage("");
    setResult(null);

    if (!file) {
      return;
    }

    const typeValid =
      ACCEPTED_TYPES.has(file.type) || ACCEPTED_EXTENSIONS.test(file.name);
    if (!typeValid) {
      setSelectedFile(null);
      setPreviewUrl("");
      setErrorMessage(
        "Unsupported file type. Please select a JPEG, PNG, BMP, or WEBP leaf image."
      );
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setPreviewUrl("");
      setErrorMessage("Selected image file is empty.");
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      setSelectedFile(null);
      setPreviewUrl("");
      setErrorMessage("Image file exceeds the 10 MB maximum upload limit.");
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleClear = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl("");
    setResult(null);
    setErrorMessage("");
  };

  const handleAnalyze = async (event) => {
    event.preventDefault();
    setErrorMessage("");

    if (!selectedFile) {
      setErrorMessage("Please upload a crop leaf image before clicking Analyze Image.");
      return;
    }

    setIsAnalyzing(true);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("image", selectedFile);
      formData.append("language", language);

      const response = await fetch(`${apiBaseUrl}/api/disease/predict`, {
        method: "POST",
        headers: {
          "X-Client-ID": getClientId(),
        },
        body: formData,
      });

      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }

      if (!response.ok) {
        throw new Error(
          data?.error ||
            `Prediction request failed with status ${response.status}.`
        );
      }

      setResult(data);
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : "Unable to reach the disease prediction server."
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  const modelReady = Boolean(modelStatus.data?.model_ready);
  const prediction = result?.prediction;
  const confidencePct = prediction
    ? (Number(prediction.confidence || 0) * 100).toFixed(2)
    : null;

  return (
    <section className="advisory-section" aria-labelledby="disease-title">
      <div className="advisory-header">
        <div>
          <span className="hero-eyebrow">
            Stage 4 • MobileNetV2 PlantVillage Vision + Gemini
          </span>
          <h1 id="disease-title" className="advisory-title">
            Crop Leaf Disease Detection
          </h1>
          <p className="advisory-subtitle">
            Upload a clear leaf image (224 × 224 RGB preprocessing) for MobileNetV2
            disease screening and Gemini treatment &amp; prevention guidance.
          </p>
        </div>

        <button
          type="button"
          className="secondary-btn"
          onClick={handleClear}
          disabled={isAnalyzing || (!selectedFile && !result && !errorMessage)}
        >
          Clear Image
        </button>
      </div>

      <div className="kb-status-bar">
        <div className="kb-status-info">
          <span
            className={`kb-dot ${modelReady ? "kb-dot-ready" : "kb-dot-empty"}`}
          />
          <div>
            <strong>CNN Model Status: </strong>
            {modelStatus.loading ? (
              <span>Checking MobileNetV2 model availability...</span>
            ) : modelStatus.error ? (
              <span className="kb-error-text">{modelStatus.error}</span>
            ) : modelReady ? (
              <span>
                Ready • {modelStatus.data.class_count} PlantVillage classes
                {typeof modelStatus.data.evaluation?.test_accuracy === "number" &&
                  ` • Test Accuracy: ${(
                    modelStatus.data.evaluation.test_accuracy * 100
                  ).toFixed(2)}%`}
              </span>
            ) : (
              <span>{modelStatus.data?.message}</span>
            )}
          </div>
        </div>

        <button
          type="button"
          className="secondary-btn"
          onClick={fetchModelStatus}
          disabled={modelStatus.loading}
        >
          Refresh Model Status
        </button>
      </div>

      {errorMessage && (
        <div className="error-banner" role="alert">
          <strong>Detection Notice:</strong> {errorMessage}
        </div>
      )}

      <div className="advisory-grid">
        <form className="advisory-form-card" onSubmit={handleAnalyze} noValidate>
          <h2 className="panel-title">Upload Crop Leaf Image</h2>

          <label className="upload-dropzone" htmlFor="leaf-image-input">
            <input
              id="leaf-image-input"
              type="file"
              accept=".jpg,.jpeg,.png,.bmp,.webp,image/jpeg,image/png,image/bmp,image/webp"
              onChange={handleFileSelection}
              disabled={isAnalyzing}
              className="upload-input-hidden"
            />
            {previewUrl ? (
              <img
                src={previewUrl}
                alt="Selected crop leaf preview"
                className="leaf-preview-img"
              />
            ) : (
              <div className="upload-placeholder">
                <strong>Click to choose a leaf image</strong>
                <span>JPEG, PNG, BMP, or WEBP up to 10 MB</span>
              </div>
            )}
          </label>

          {selectedFile && (
            <div className="file-meta-row">
              <span>{selectedFile.name}</span>
              <span>{formatBytes(selectedFile.size)}</span>
            </div>
          )}

          <div className="form-group">
            <label htmlFor="disease-language">Guidance Language</label>
            <select
              id="disease-language"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              disabled={isAnalyzing}
            >
              {LANGUAGE_OPTIONS.map((lang) => (
                <option key={lang} value={lang}>
                  {lang}
                </option>
              ))}
            </select>
          </div>

          <button
            type="submit"
            className="primary-btn full-width"
            disabled={isAnalyzing || !selectedFile}
          >
            {isAnalyzing ? "Analyzing Leaf Image..." : "Analyze Image"}
          </button>
        </form>

        <div className="chat-panel" aria-label="Disease Analysis Results">
          <div className="chat-panel-header">
            <div>
              <h2 className="panel-title">Diagnosis &amp; Smart Recommendation</h2>
              <p className="chat-panel-note">
                Real MobileNetV2 classification output paired with Gemini guidance
              </p>
            </div>
          </div>

          <div className="chat-feed">
            {!result && !isAnalyzing && (
              <div className="chat-empty">
                <h3>Ready for leaf inspection</h3>
                <p>
                  Upload a leaf photo and click <strong>Analyze Image</strong>. When a
                  trained MobileNetV2 model is deployed, results display:
                </p>
                <ul>
                  <li>Predicted Crop &amp; Disease</li>
                  <li>Softmax Prediction Confidence</li>
                  <li>Disease Explanation &amp; Symptoms</li>
                  <li>Treatment &amp; Prevention Guidance</li>
                </ul>
              </div>
            )}

            {isAnalyzing && (
              <div className="loading-card" role="status" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <div>
                  <strong>Analyzing leaf image...</strong>
                  <p>
                    Preprocessing to 224 × 224 RGB, running MobileNetV2, and
                    generating guidance in {language}.
                  </p>
                </div>
              </div>
            )}

            {result && prediction && (
              <div className="disease-results-stack">
                {result.persisted === false && result.persistence_note && (
                  <div className="rag-empty-notice" role="status">
                    {result.persistence_note}
                  </div>
                )}
                <div className="prediction-card">
                  <div className="prediction-header">
                    <div>
                      <span className="prediction-crop">{prediction.crop}</span>
                      <h3 className="prediction-disease">{prediction.disease}</h3>
                    </div>
                    <span
                      className={`rag-badge ${
                        prediction.is_healthy
                          ? "rag-badge-grounded"
                          : "rag-badge-empty"
                      }`}
                    >
                      {prediction.is_healthy ? "Healthy Leaf" : "Condition Detected"}
                    </span>
                  </div>

                  <div className="confidence-row">
                    <div className="confidence-label-row">
                      <span>Prediction Confidence</span>
                      <strong>{confidencePct}%</strong>
                    </div>
                    <div className="confidence-track">
                      <div
                        className="confidence-fill"
                        style={{
                          width: `${Math.min(100, Math.max(0, Number(confidencePct)))}%`,
                        }}
                      />
                    </div>
                  </div>

                  {result.top_predictions && result.top_predictions.length > 1 && (
                    <div className="top-preds-box">
                      <span className="top-preds-heading">Top Candidates</span>
                      <div className="top-preds-list">
                        {result.top_predictions.map((cand) => (
                          <div key={cand.raw_label} className="top-pred-item">
                            <span>
                              {cand.crop} — {cand.disease}
                            </span>
                            <strong>{(cand.confidence * 100).toFixed(2)}%</strong>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {onAskAdvisory && (
                    <div className="disease-handoff-row">
                      <button
                        type="button"
                        className="secondary-btn"
                        onClick={() => onAskAdvisory(prediction, language)}
                      >
                        Ask AI Advisory About This Condition
                      </button>
                    </div>
                  )}
                </div>

                <div className="chat-bubble chat-bubble-ai">
                  <div className="chat-bubble-meta">
                    <span className="chat-role">Gemini Disease Guidance</span>
                    <span className="chat-lang-tag">{result.language}</span>
                  </div>

                  {result.guidance_status === "ok" && result.guidance ? (
                    <FormattedAdvice text={result.guidance} />
                  ) : (
                    <div className="rag-empty-notice">
                      {result.guidance_error ||
                        "Gemini disease guidance is currently unavailable."}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
