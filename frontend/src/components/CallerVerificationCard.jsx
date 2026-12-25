import React from "react";

const STATUS_META = {
  TRUSTED: {
    label: "TRUSTED · VERIFIED",
    badgeClass: "caller-trusted",
    bannerClass: "banner-low",
  },
  UNKNOWN: {
    label: "UNKNOWN · SUSPICIOUS",
    badgeClass: "caller-unknown",
    bannerClass: "banner-medium",
  },
  REPORTED_SPAM: {
    label: "REPORTED SPAM · HIGH RISK",
    badgeClass: "caller-spam",
    bannerClass: "banner-high",
  },
};

export function CallerVerificationDetails({ verification, spoofingWarning = false }) {
  if (!verification) return null;
  const meta = STATUS_META[verification.verification_status] || STATUS_META.UNKNOWN;

  return (
    <div className={`caller-result ${meta.bannerClass}`} role="status">
      <div className="caller-result-top">
        <div>
          <div className="caller-name">{verification.caller_name}</div>
          <div className="caller-number tabular">
            {verification.phone_number}
            {verification.spam_reports > 0
              ? ` · ${verification.spam_reports} mock spam reports`
              : ""}
          </div>
        </div>
        <span className={`risk-badge ${meta.badgeClass}`}>{meta.label}</span>
      </div>
      <p className="caller-message">{verification.status_message}</p>
      {spoofingWarning && (
        <p className="caller-spoof-warning">
          <strong>Caller ID Spoofing Warning:</strong> Even though this number appears trusted,
          sensitive credentials were requested during the call. Verify independently before
          sharing any information.
        </p>
      )}
    </div>
  );
}

export default function CallerVerificationCard({
  phoneNumber,
  onPhoneChange,
  onVerify,
  verification,
  directory,
  isVerifying,
  error,
}) {
  return (
    <section className="panel" aria-label="Stage 1 Caller Verification">
      <div className="panel-header">
        <div>
          <span className="stage-tag">STAGE 1</span>
          <h2 className="stage-title">Caller Verification</h2>
        </div>
        <span className="pill pill-muted">Mock Database · Not Real Truecaller</span>
      </div>

      <form
        className="caller-form"
        onSubmit={(e) => {
          e.preventDefault();
          onVerify();
        }}
      >
        <label htmlFor="caller-phone-input" className="sr-only">
          Incoming caller phone number
        </label>
        <input
          id="caller-phone-input"
          type="tel"
          className="phone-input tabular"
          placeholder="Enter incoming caller number (e.g. +919876500001)"
          value={phoneNumber}
          onChange={(e) => onPhoneChange(e.target.value)}
        />
        <button
          type="submit"
          className="btn btn-secondary"
          disabled={!phoneNumber.trim() || isVerifying}
        >
          {isVerifying ? "Checking..." : "Check Caller"}
        </button>
      </form>

      {directory.length > 0 && (
        <div className="mock-chips">
          <span className="meta-caption">Sample mock numbers:</span>
          {directory.map((entry) => (
            <button
              key={entry.phone_number}
              type="button"
              className={`chip chip-${entry.verification_status.toLowerCase()}`}
              onClick={() => onPhoneChange(entry.phone_number)}
            >
              {entry.phone_number} ·{" "}
              {entry.verification_status === "REPORTED_SPAM"
                ? "Spam"
                : entry.verification_status === "TRUSTED"
                  ? "Trusted"
                  : "Unknown"}
            </button>
          ))}
          <button
            type="button"
            className="chip chip-unknown"
            onClick={() => onPhoneChange("+919123456789")}
          >
            +919123456789 · Unknown
          </button>
        </div>
      )}

      {error && (
        <div className="inline-error" role="alert">
          {error}
        </div>
      )}

      {verification && <CallerVerificationDetails verification={verification} />}
    </section>
  );
}
