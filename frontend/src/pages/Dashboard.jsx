import React, { useCallback, useEffect, useRef, useState } from "react";
import AudioFeatureCards from "../components/AudioFeatureCards.jsx";
import AudioUploader from "../components/AudioUploader.jsx";
import CallerVerificationCard, {
  CallerVerificationDetails,
} from "../components/CallerVerificationCard.jsx";
import RiskSummary, { unlockAlertAudioContext } from "../components/RiskSummary.jsx";
import TranscriptPanel from "../components/TranscriptPanel.jsx";
import {
  analyzeWavFile,
  checkBackendHealth,
  fetchAnalysisHistory,
  fetchAnalysisResult,
  fetchMockCallerDirectory,
  verifyCallerNumber,
} from "../services/api.js";

function formatCreatedAt(isoString) {
  try {
    return new Date(isoString).toLocaleString();
  } catch {
    return isoString;
  }
}

export default function Dashboard() {
  const [phoneNumber, setPhoneNumber] = useState("");
  const [callerPreview, setCallerPreview] = useState(null);
  const [callerDirectory, setCallerDirectory] = useState([]);
  const [isVerifyingCaller, setIsVerifyingCaller] = useState(false);
  const [callerError, setCallerError] = useState("");

  const [selectedFile, setSelectedFile] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [isFreshAnalysis, setIsFreshAnalysis] = useState(false);
  const [historyItems, setHistoryItems] = useState([]);
  const [loadingHistoryId, setLoadingHistoryId] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [backendStatus, setBackendStatus] = useState("checking");
  const audioContextRef = useRef(null);

  const refreshHistory = useCallback(() => {
    fetchAnalysisHistory(10)
      .then((items) => setHistoryItems(Array.isArray(items) ? items : []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    let active = true;
    checkBackendHealth()
      .then(() => {
        if (active) {
          setBackendStatus("online");
          refreshHistory();
          fetchMockCallerDirectory()
            .then((entries) => {
              if (active) setCallerDirectory(Array.isArray(entries) ? entries : []);
            })
            .catch(() => {});
        }
      })
      .catch(() => {
        if (active) setBackendStatus("offline");
      });
    return () => {
      active = false;
    };
  }, [refreshHistory]);

  function handlePhoneChange(nextValue) {
    setPhoneNumber(nextValue);
    setCallerError("");
    setCallerPreview(null);
  }

  async function handleVerifyCaller() {
    if (!phoneNumber.trim()) return;
    setIsVerifyingCaller(true);
    setCallerError("");
    try {
      const result = await verifyCallerNumber(phoneNumber.trim());
      setCallerPreview(result);
    } catch (err) {
      setCallerPreview(null);
      setCallerError(
        err instanceof Error ? err.message : "Could not verify caller number."
      );
    } finally {
      setIsVerifyingCaller(false);
    }
  }

  function handleFileSelected(file) {
    setErrorMessage("");
    setAnalysisResult(null);
    if (!file.name.toLowerCase().endsWith(".wav")) {
      setSelectedFile(null);
      setErrorMessage("Please select a valid WAV (.wav) audio recording.");
      return;
    }
    setSelectedFile(file);
  }

  function handleClear() {
    setSelectedFile(null);
    setAnalysisResult(null);
    setErrorMessage("");
  }

  async function handleAnalyze() {
    if (!selectedFile) return;
    // Unlock Web Audio during the user click so HIGH-risk alerts can sound after await.
    unlockAlertAudioContext(audioContextRef);
    setIsLoading(true);
    setErrorMessage("");
    setCallerError("");

    try {
      const response = await analyzeWavFile(selectedFile, phoneNumber);
      setIsFreshAnalysis(true);
      setAnalysisResult(response);
      if (response.caller_verification) {
        setCallerPreview(response.caller_verification);
      }
      setBackendStatus("online");
      refreshHistory();
    } catch (err) {
      setAnalysisResult(null);
      setErrorMessage(
        err instanceof Error ? err.message : "An unexpected error occurred during analysis."
      );
    } finally {
      setIsLoading(false);
    }
  }

  async function handleSelectHistory(analysisId) {
    setErrorMessage("");
    setLoadingHistoryId(analysisId);
    try {
      const saved = await fetchAnalysisResult(analysisId);
      setIsFreshAnalysis(false);
      setAnalysisResult(saved);
      if (saved.caller_verification) {
        setCallerPreview(saved.caller_verification);
        setPhoneNumber(saved.caller_verification.phone_number);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Could not load saved analysis result."
      );
    } finally {
      setLoadingHistoryId(null);
    }
  }

  const hasSpoofingWarning = Boolean(
    analysisResult?.caller_verification?.verification_status === "TRUSTED" &&
      Array.isArray(analysisResult?.reasons) &&
      analysisResult.reasons.some((r) => r.toUpperCase().includes("SPOOFED"))
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 3l7 3v6c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6l7-3z" />
              <path d="M9 12h1.5l1-3 2 6 1-3H16" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <div>
            <h1>Voice Threat Attribution</h1>
            <p className="brand-subtitle">
              Two-Stage Caller Verification & Prosodic-Semantic Analysis Prototype
            </p>
          </div>
        </div>

        <div className={`status-pill status-${backendStatus}`}>
          <span className="status-dot" aria-hidden="true" />
          {backendStatus === "online"
            ? "API Online"
            : backendStatus === "offline"
              ? "API Offline"
              : "Checking API"}
        </div>
      </header>

      <main className="container">
        <div className="disclaimer-banner" role="note">
          <strong>Academic Prototype Notice:</strong> Stage 1 uses a <em>mock caller database</em>{" "}
          (not real Truecaller integration). Stage 2 analyses uploaded WAV recordings locally (no
          live phone-call interception). Unusual pitch, loudness, pauses, or speaking rate do{" "}
          <em>not</em> independently prove fraud or deception.
        </div>

        <CallerVerificationCard
          phoneNumber={phoneNumber}
          onPhoneChange={handlePhoneChange}
          onVerify={handleVerifyCaller}
          verification={callerPreview}
          directory={callerDirectory}
          isVerifying={isVerifyingCaller}
          error={callerError}
        />

        <div className="stage-divider">
          <span className="stage-tag">STAGE 2</span>
          <span>Voice & Conversation Analysis</span>
        </div>

        <AudioUploader
          selectedFile={selectedFile}
          onFileSelected={handleFileSelected}
          onAnalyze={handleAnalyze}
          onClear={handleClear}
          isLoading={isLoading}
        />

        {errorMessage && (
          <div className="error-banner" role="alert">
            <strong>Analysis Error:</strong> {errorMessage}
          </div>
        )}

        {isLoading && (
          <section className="panel loading-panel" aria-live="polite">
            <span className="spinner spinner-lg" aria-hidden="true" />
            <div>
              <h3>Running Two-Stage Analysis Pipeline</h3>
              <p>
                Verifying caller number, transcribing speech, extracting prosodic features, and
                computing the final risk assessment...
              </p>
            </div>
          </section>
        )}

        {analysisResult && !isLoading && (
          <div className="results-stack">
            {analysisResult.caller_verification && (
              <section className="panel" aria-label="Stage 1 Caller Verification Result">
                <div className="panel-header">
                  <div>
                    <span className="stage-tag">STAGE 1 RESULT</span>
                    <h2 className="stage-title">Caller Verification Summary</h2>
                  </div>
                </div>
                <CallerVerificationDetails
                  verification={analysisResult.caller_verification}
                  spoofingWarning={hasSpoofingWarning}
                />
              </section>
            )}

            <div className="stage-divider">
              <span className="stage-tag">STAGE 2 RESULT</span>
              <span>Conversation Analysis & Final Risk Decision</span>
            </div>

            <RiskSummary
              result={analysisResult}
              audioContextRef={audioContextRef}
              playAlertSound={isFreshAnalysis}
            />
            <AudioFeatureCards features={analysisResult.audio_features} />
            <TranscriptPanel
              transcript={analysisResult.transcript}
              language={analysisResult.language}
              segments={analysisResult.segments}
            />
          </div>
        )}

        {historyItems.length > 0 && (
          <section className="panel" aria-label="Recent Analyses History">
            <div className="panel-header">
              <h2>Recent Analyses</h2>
              <span className="pill pill-muted">SQLite History · {historyItems.length}</span>
            </div>
            <div className="history-list">
              {historyItems.map((item) => {
                const levelClass =
                  item.risk_level === "HIGH"
                    ? "risk-high"
                    : item.risk_level === "MEDIUM"
                      ? "risk-medium"
                      : "risk-low";
                const isSelected = analysisResult?.analysis_id === item.analysis_id;
                return (
                  <button
                    key={item.analysis_id}
                    type="button"
                    className={`history-row ${isSelected ? "history-row-active" : ""}`}
                    disabled={loadingHistoryId === item.analysis_id}
                    onClick={() => handleSelectHistory(item.analysis_id)}
                  >
                    <span className="history-meta">
                      <code>{item.caller_phone || item.analysis_id.slice(0, 12)}</code>
                      {item.caller_status && (
                        <span
                          className={`chip chip-${item.caller_status.toLowerCase()}`}
                        >
                          {item.caller_status.replace("_", " ")}
                        </span>
                      )}
                      <span className="meta-caption">{formatCreatedAt(item.created_at)}</span>
                    </span>
                    <span className="history-right">
                      <span className="tabular meta-caption">
                        Score {Number(item.risk_score).toFixed(2)}
                      </span>
                      <span className={`risk-badge ${levelClass}`}>{item.risk_level}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
