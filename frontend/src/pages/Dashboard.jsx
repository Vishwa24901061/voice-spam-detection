import React, { useEffect, useRef, useState } from "react";
import AudioFeatureCards from "../components/AudioFeatureCards.jsx";
import AudioUploader from "../components/AudioUploader.jsx";
import RiskSummary, { unlockAlertAudioContext } from "../components/RiskSummary.jsx";
import TranscriptPanel from "../components/TranscriptPanel.jsx";
import { analyzeWavFile, checkBackendHealth } from "../services/api.js";

export default function Dashboard() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [backendStatus, setBackendStatus] = useState("checking");
  const audioContextRef = useRef(null);

  useEffect(() => {
    let active = true;
    checkBackendHealth()
      .then(() => {
        if (active) setBackendStatus("online");
      })
      .catch(() => {
        if (active) setBackendStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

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

    try {
      const response = await analyzeWavFile(selectedFile);
      setAnalysisResult(response);
      setBackendStatus("online");
    } catch (err) {
      setAnalysisResult(null);
      setErrorMessage(
        err instanceof Error ? err.message : "An unexpected error occurred during analysis."
      );
    } finally {
      setIsLoading(false);
    }
  }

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
              Prosodic-Semantic Divergence Prototype · Uploaded WAV Analysis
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
          <strong>Academic Prototype Notice:</strong> This dashboard analyses uploaded WAV
          recordings only (no live phone-call interception). Unusual pitch, loudness, pauses, or
          speaking rate do <em>not</em> independently prove fraud or deception and are shown solely
          as supporting acoustic characteristics.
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
              <h3>Running Analysis Pipeline</h3>
              <p>
                Validating audio, transcribing speech, extracting prosodic features, and computing
                the backend risk index...
              </p>
            </div>
          </section>
        )}

        {analysisResult && !isLoading && (
          <div className="results-stack">
            <RiskSummary result={analysisResult} audioContextRef={audioContextRef} />
            <AudioFeatureCards features={analysisResult.audio_features} />
            <TranscriptPanel
              transcript={analysisResult.transcript}
              language={analysisResult.language}
              segments={analysisResult.segments}
            />
          </div>
        )}
      </main>
    </div>
  );
}
