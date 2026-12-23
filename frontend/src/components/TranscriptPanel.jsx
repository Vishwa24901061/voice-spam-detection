import React from "react";

function formatTimestamp(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(safe / 60);
  const secs = (safe % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${secs}`;
}

export default function TranscriptPanel({ transcript, language, segments }) {
  const safeSegments = Array.isArray(segments) ? segments : [];

  return (
    <section className="panel" aria-label="Transcript and Timestamped Segments">
      <div className="panel-header">
        <h2>Recognised Transcript</h2>
        <span className="pill pill-cyan">LANG: {String(language || "unknown").toUpperCase()}</span>
      </div>

      <div className="transcript-box">
        {transcript && transcript.trim() ? (
          <p>{transcript}</p>
        ) : (
          <p className="empty-state-text">No speech text was detected in this recording.</p>
        )}
      </div>

      <div className="segments-section">
        <h3>Timestamped Segments ({safeSegments.length})</h3>
        {safeSegments.length > 0 ? (
          <div className="segments-list">
            {safeSegments.map((segment, index) => (
              <div className="segment-row" key={`${segment.start}-${segment.end}-${index}`}>
                <span className="segment-time tabular">
                  {formatTimestamp(segment.start)} – {formatTimestamp(segment.end)}
                </span>
                <span className="segment-text">{segment.text}</span>
              </div>
            ))}
          </div>
        ) : (
          <p className="empty-state-text">No timestamped segments returned.</p>
        )}
      </div>
    </section>
  );
}
