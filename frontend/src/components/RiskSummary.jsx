import React from "react";

function toPercent(score) {
  return `${Math.round((Number(score) || 0) * 100)}%`;
}

function getLevelClass(level) {
  if (level === "HIGH") return "risk-high";
  if (level === "MEDIUM") return "risk-medium";
  return "risk-low";
}

export default function RiskSummary({ result }) {
  const levelClass = getLevelClass(result.risk_level);
  const reasons = Array.isArray(result.reasons) ? result.reasons : [];

  return (
    <section className="panel risk-panel" aria-label="Risk Assessment Summary">
      <div className="panel-header">
        <h2>Risk Assessment</h2>
        <span className={`risk-badge ${levelClass}`}>{result.risk_level} RISK</span>
      </div>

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
            Baseline weighted score returned by backend · {result.latency_ms} ms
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
            {reasons.map((reason, index) => (
              <li
                key={`${reason}-${index}`}
                className={
                  reason.startsWith("Supporting audio indicator:")
                    ? "reason-item reason-audio"
                    : "reason-item reason-text"
                }
              >
                <span className="reason-dot" aria-hidden="true" />
                <span>{reason}</span>
              </li>
            ))}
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
