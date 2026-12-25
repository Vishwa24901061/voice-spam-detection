import React, { useEffect, useRef, useState } from "react";

const MUTE_STORAGE_KEY = "vsd_alert_muted";

function toPercent(score) {
  return `${Math.round((Number(score) || 0) * 100)}%`;
}

function getLevelClass(level) {
  if (level === "HIGH") return "risk-high";
  if (level === "MEDIUM") return "risk-medium";
  return "risk-low";
}

function readInitialMuted() {
  try {
    return window.localStorage.getItem(MUTE_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

export function unlockAlertAudioContext(ctxRef) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!ctxRef.current || ctxRef.current.state === "closed") {
      ctxRef.current = new AudioCtx();
    }
    if (ctxRef.current.state === "suspended") {
      ctxRef.current.resume().catch(() => {});
    }
    return ctxRef.current;
  } catch {
    return null;
  }
}

export default function RiskSummary({ result, audioContextRef, playAlertSound = true }) {
  const levelClass = getLevelClass(result.risk_level);
  const reasons = Array.isArray(result.reasons) ? result.reasons : [];
  const hasCriticalWarning = reasons.some((reason) =>
    reason.toUpperCase().startsWith("CRITICAL WARNING:")
  );

  const [isMuted, setIsMuted] = useState(readInitialMuted);
  const [acknowledgedId, setAcknowledgedId] = useState(null);
  const [isSoundPlaying, setIsSoundPlaying] = useState(false);
  const [autoplayBlocked, setAutoplayBlocked] = useState(false);

  const activeNodesRef = useRef([]);
  const stopTimerRef = useRef(null);

  const isAcknowledged = acknowledgedId === result.analysis_id;

  function stopBuzzer() {
    if (stopTimerRef.current) {
      window.clearTimeout(stopTimerRef.current);
      stopTimerRef.current = null;
    }
    for (const osc of activeNodesRef.current) {
      try {
        osc.stop();
        osc.disconnect();
      } catch {
        // Oscillator may already have stopped.
      }
    }
    activeNodesRef.current = [];
    setIsSoundPlaying(false);
  }

  function playBuzzer() {
    stopBuzzer();
    const ctx = unlockAlertAudioContext(audioContextRef);
    if (!ctx) {
      setAutoplayBlocked(true);
      return;
    }

    if (ctx.state === "suspended") {
      ctx.resume().catch(() => {});
    }

    // Check again in case browser still blocks playback without gesture.
    if (ctx.state !== "running") {
      setAutoplayBlocked(true);
      return;
    }

    setAutoplayBlocked(false);
    setIsSoundPlaying(true);

    // Three short alert pulses (~1.15s total) with smooth gain envelope.
    const now = ctx.currentTime;
    const pulses = [
      { offset: 0.0, duration: 0.24, freq: 880 },
      { offset: 0.34, duration: 0.24, freq: 988 },
      { offset: 0.68, duration: 0.36, freq: 880 },
    ];

    const created = [];
    for (const pulse of pulses) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(pulse.freq, now + pulse.offset);

      const start = now + pulse.offset;
      const end = start + pulse.duration;
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.exponentialRampToValueAtTime(0.12, start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, end);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(end + 0.02);
      created.push(osc);
    }

    activeNodesRef.current = created;
    stopTimerRef.current = window.setTimeout(() => {
      activeNodesRef.current = [];
      setIsSoundPlaying(false);
      stopTimerRef.current = null;
    }, 1200);
  }

  useEffect(() => {
    setAutoplayBlocked(false);
    if (
      playAlertSound &&
      result.risk_level === "HIGH" &&
      !isMuted &&
      acknowledgedId !== result.analysis_id
    ) {
      playBuzzer();
    } else {
      stopBuzzer();
    }
    return () => stopBuzzer();
    // Intentionally trigger alarm once per new analysis result (or mute toggle stops it).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result.analysis_id, result.risk_level, playAlertSound]);

  function handleToggleMute() {
    setIsMuted((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(MUTE_STORAGE_KEY, String(next));
      } catch {
        // Ignore storage errors in restricted browsing modes.
      }
      if (next) {
        stopBuzzer();
      }
      return next;
    });
  }

  function handleAcknowledge() {
    stopBuzzer();
    setAutoplayBlocked(false);
    setAcknowledgedId(result.analysis_id);
  }

  return (
    <section
      className={`panel risk-panel risk-panel-${levelClass} ${
        result.risk_level === "HIGH" && !isAcknowledged ? "risk-panel-alert-active" : ""
      }`}
      aria-label="Risk Assessment Summary"
    >
      <div className="panel-header">
        <h2>Risk Assessment</h2>
        <div className="header-actions">
          <button
            type="button"
            className={`btn btn-sm ${isMuted ? "btn-muted-active" : "btn-ghost"}`}
            onClick={handleToggleMute}
            aria-pressed={isMuted}
          >
            {isMuted ? "Unmute Alert" : "Mute Alert"}
          </button>
          <span className={`risk-badge ${levelClass}`}>
            {result.risk_level === "LOW" ? "SAFE · LOW RISK" : `${result.risk_level} RISK`}
          </span>
        </div>
      </div>

      {result.risk_level === "HIGH" && (
        <div
          className={`tier-banner banner-high ${isAcknowledged ? "banner-acknowledged" : ""}`}
          role="alert"
        >
          <div className="tier-banner-body">
            <strong>
              {hasCriticalWarning
                ? "CRITICAL WARNING: Bank Impersonation / Threat Detected"
                : "HIGH RISK ALERT: Sensitive Credential Request Detected"}
            </strong>
            <p>
              {isAcknowledged
                ? "Alert acknowledged. Do not share OTPs, UPI PINs, ATM PINs, CVVs, or passwords."
                : "Do not disclose OTPs, UPI PINs, ATM PINs, CVVs, or passwords. Verify independently using your bank's official number."}
              {isSoundPlaying ? " · Alarm active" : ""}
              {autoplayBlocked && !isMuted && !isAcknowledged
                ? " · Browser blocked sound (use Replay Alarm if needed)"
                : ""}
            </p>
          </div>
          <div className="tier-banner-actions">
            {!isAcknowledged && (
              <button
                type="button"
                className="btn btn-sm btn-ack"
                onClick={handleAcknowledge}
              >
                Acknowledge
              </button>
            )}
            {autoplayBlocked && !isMuted && !isAcknowledged && (
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={playBuzzer}
              >
                Replay Alarm
              </button>
            )}
          </div>
        </div>
      )}

      {result.risk_level === "MEDIUM" && (
        <div className="tier-banner banner-medium" role="status">
          <div className="tier-banner-body">
            <strong>Warning: Suspicious Indicators Detected</strong>
            <p>
              Review the transcript and reasons carefully before taking any financial action. No
              alarm sound is triggered for MEDIUM risk.
            </p>
          </div>
        </div>
      )}

      {result.risk_level === "LOW" && (
        <div className="tier-banner banner-low" role="status">
          <div className="tier-banner-body">
            <strong>Normal & Safe Conversation</strong>
            <p>
              Positive result — no credential requests, urgent threats, or scam patterns were
              detected in this conversation.
            </p>
          </div>
        </div>
      )}

      <div className="score-grid">
        <div className="overall-score-card">
          <span className="metric-label">Overall Risk Index</span>
          <div className={`overall-score-value ${levelClass}`}>
            {Number(result.risk_score).toFixed(2)}
            <span className="score-unit">/ 1.00</span>
          </div>
          <div className="progress-track" aria-hidden="true">
            <div
              className={`progress-fill ${levelClass}`}
              style={{ width: toPercent(result.risk_score) }}
            />
          </div>
          <span className="meta-caption">
            Risk assessment returned by backend · {result.latency_ms} ms
          </span>
        </div>

        <div className="sub-scores">
          <div className="sub-score-card">
            <div className="sub-score-top">
              <span className="metric-label">Text Risk Score</span>
              <strong className="tabular">{Number(result.text_risk_score).toFixed(2)}</strong>
            </div>
            <div className="progress-track" aria-hidden="true">
              <div
                className="progress-fill fill-semantic"
                style={{ width: toPercent(result.text_risk_score) }}
              />
            </div>
            <span className="meta-caption">Semantic transcript analysis (primary weight)</span>
          </div>

          <div className="sub-score-card">
            <div className="sub-score-top">
              <span className="metric-label">Prosodic Anomaly Score</span>
              <strong className="tabular">
                {Number(result.prosodic_anomaly_score).toFixed(2)}
              </strong>
            </div>
            <div className="progress-track" aria-hidden="true">
              <div
                className="progress-fill fill-prosodic"
                style={{ width: toPercent(result.prosodic_anomaly_score) }}
              />
            </div>
            <span className="meta-caption">Supporting acoustic deviation (not proof of fraud)</span>
          </div>
        </div>
      </div>

      <div className="reasons-block">
        <h3>Contributing Reasons</h3>
        {reasons.length > 0 ? (
          <ul className="reasons-list">
            {reasons.map((reason, index) => {
              const isCritical = reason.toUpperCase().startsWith("CRITICAL WARNING:");
              const isAudio = reason.startsWith("Supporting audio indicator:");
              const itemClass = isCritical
                ? "reason-item reason-critical"
                : isAudio
                  ? "reason-item reason-audio"
                  : "reason-item reason-text";
              return (
                <li key={`${reason}-${index}`} className={itemClass}>
                  <span className="reason-dot" aria-hidden="true" />
                  <span>{reason}</span>
                </li>
              );
            })}
          </ul>
        ) : (
          <p className="empty-state-text">
            No elevated semantic or supporting prosodic indicators were reported by the backend.
          </p>
        )}
      </div>

      <div className="result-footer">
        <span>Analysis ID: <code>{result.analysis_id}</code></span>
        <span>Language: <code>{result.language}</code></span>
      </div>
    </section>
  );
}
