import { useCallback, useEffect, useState } from "react";
import "./App.css";
import AboutPage from "./components/AboutPage.jsx";
import AdvisoryPage from "./components/AdvisoryPage.jsx";
import DiseasePage from "./components/DiseasePage.jsx";
import HistoryPage from "./components/HistoryPage.jsx";
import HomePage from "./components/HomePage.jsx";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

function LeafLogo() {
  return (
    <svg
      width="22"
      height="22"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z" />
      <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12" />
    </svg>
  );
}

function getInitialPage() {
  if (window.location.hash === "#advisory") return "advisory";
  if (window.location.hash === "#disease") return "disease";
  if (window.location.hash === "#history") return "history";
  if (window.location.hash === "#about") return "about";
  return "home";
}

export default function App() {
  const [activePage, setActivePage] = useState(getInitialPage);
  const [advisoryPrefill, setAdvisoryPrefill] = useState(null);
  const [healthState, setHealthState] = useState({
    status: "checking",
    payload: null,
    error: null,
  });

  const navigateTo = (page) => {
    setActivePage(page);
    if (page === "advisory") {
      window.location.hash = "#advisory";
    } else if (page === "disease") {
      window.location.hash = "#disease";
    } else if (page === "history") {
      window.location.hash = "#history";
    } else if (page === "about") {
      window.location.hash = "#about";
    } else {
      window.location.hash = "#home";
    }
  };

  const handleAskAdvisoryFromDisease = (prediction, selectedLanguage) => {
    if (!prediction) return;
    const conditionText = prediction.is_healthy
      ? "maintaining healthy growth and preventing common seasonal diseases"
      : `managing and preventing ${prediction.disease}`;
    setAdvisoryPrefill({
      crop_name: prediction.crop || "",
      language: selectedLanguage || "English",
      user_query: `I ran leaf disease screening for ${prediction.crop} (${prediction.disease}). What farming, irrigation, and preventive care practices are recommended for ${conditionText}?`,
    });
    navigateTo("advisory");
  };

  useEffect(() => {
    const onHashChange = () => {
      setActivePage(getInitialPage());
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const checkBackendHealth = useCallback(async () => {
    setHealthState((prev) => ({ ...prev, status: "checking", error: null }));

    try {
      const response = await fetch(`${API_BASE_URL}/api/health`);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();
      setHealthState({
        status: "online",
        payload: data,
        error: null,
      });
    } catch (err) {
      setHealthState({
        status: "offline",
        payload: null,
        error: err instanceof Error ? err.message : "Backend unreachable",
      });
    }
  }, []);

  useEffect(() => {
    checkBackendHealth();
  }, [checkBackendHealth]);

  const badgeText =
    healthState.status === "online"
      ? "Backend API Online"
      : healthState.status === "checking"
      ? "Checking Backend..."
      : "Backend API Offline";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="container topbar-inner">
          <div className="brand">
            <div className="brand-mark">
              <LeafLogo />
            </div>
            <div>
              <span className="brand-name">AgriGen AI</span>
              <span className="brand-sub">Agricultural Technology Platform</span>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Primary Navigation">
            <button
              type="button"
              className={`nav-tab ${activePage === "home" ? "active" : ""}`}
              onClick={() => navigateTo("home")}
            >
              Home
            </button>
            <button
              type="button"
              className={`nav-tab ${activePage === "advisory" ? "active" : ""}`}
              onClick={() => navigateTo("advisory")}
            >
              AI Advisory
            </button>
            <button
              type="button"
              className={`nav-tab ${activePage === "disease" ? "active" : ""}`}
              onClick={() => navigateTo("disease")}
            >
              Disease Detection
            </button>
            <button
              type="button"
              className={`nav-tab ${activePage === "history" ? "active" : ""}`}
              onClick={() => navigateTo("history")}
            >
              History
            </button>
            <button
              type="button"
              className={`nav-tab ${activePage === "about" ? "active" : ""}`}
              onClick={() => navigateTo("about")}
            >
              About
            </button>
          </nav>

          <div className="topbar-meta">
            <span className="stage-pill">Stage 6 • MongoDB &amp; History</span>
            <span className={`health-badge ${healthState.status}`}>
              <span className="status-dot" />
              {badgeText}
            </span>
          </div>
        </div>
      </header>

      <main className="main-content">
        <div className="container">
          {activePage === "home" ? (
            <HomePage
              healthState={healthState}
              onCheckHealth={checkBackendHealth}
              onOpenAdvisory={() => navigateTo("advisory")}
              onOpenDisease={() => navigateTo("disease")}
              onOpenHistory={() => navigateTo("history")}
              onOpenAbout={() => navigateTo("about")}
            />
          ) : activePage === "advisory" ? (
            <AdvisoryPage
              apiBaseUrl={API_BASE_URL}
              prefill={advisoryPrefill}
              onPrefillConsumed={() => setAdvisoryPrefill(null)}
            />
          ) : activePage === "disease" ? (
            <DiseasePage
              apiBaseUrl={API_BASE_URL}
              onAskAdvisory={handleAskAdvisoryFromDisease}
            />
          ) : activePage === "history" ? (
            <HistoryPage apiBaseUrl={API_BASE_URL} />
          ) : (
            <AboutPage
              apiBaseUrl={API_BASE_URL}
              healthState={healthState}
              onNavigate={navigateTo}
            />
          )}
        </div>
      </main>

      <footer className="footer">
        <div className="container footer-inner">
          <span>
            AgriGen AI • Intelligent Agricultural Advisory and Crop Information
            Assistant
          </span>
          <span>Stage 6: React + Vite, Flask, Gemini, FAISS, MobileNetV2 &amp; MongoDB</span>
        </div>
      </footer>
    </div>
  );
}
