import React from "react";

export default function AudioFeatureCards({ features }) {
  const cards = [
    {
      label: "Duration",
      value: `${Number(features.duration_seconds).toFixed(2)} s`,
      hint: "Total recording length",
    },
    {
      label: "Mean Pitch (F0)",
      value: `${Number(features.pitch_mean_hz).toFixed(1)} Hz`,
      hint: "Average voiced YIN pitch",
    },
    {
      label: "Pitch Variation",
      value: `${Number(features.pitch_std_hz).toFixed(1)} Hz`,
      hint: "Standard deviation of F0",
    },
    {
      label: "RMS Energy",
      value: Number(features.rms_mean).toFixed(4),
      hint: "Mean signal amplitude",
    },
    {
      label: "Pause Ratio",
      value: `${(Number(features.pause_ratio) * 100).toFixed(1)}%`,
      hint: "Non-speech frame proportion",
    },
    {
      label: "Speaking Rate",
      value: `${Number(features.speech_rate_wpm).toFixed(1)} WPM`,
      hint: "Estimated words per minute",
    },
  ];

  return (
    <section className="panel" aria-label="Prosodic Audio Features">
      <div className="panel-header">
        <h2>Prosodic Audio Characteristics</h2>
        <span className="pill pill-muted">Supporting Signals</span>
      </div>
      <div className="feature-grid">
        {cards.map((card) => (
          <div className="feature-card" key={card.label}>
            <span className="metric-label">{card.label}</span>
            <strong className="feature-value tabular">{card.value}</strong>
            <span className="meta-caption">{card.hint}</span>
          </div>
        ))}
      </div>
    </section>
  );
}
