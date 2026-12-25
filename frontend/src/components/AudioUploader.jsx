import React, { useEffect, useRef, useState } from "react";

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function AudioUploader({
  selectedFile,
  onFileSelected,
  onAnalyze,
  onClear,
  isLoading,
}) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState("");

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl("");
      return undefined;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  function handleCandidate(file) {
    if (!file) return;
    onFileSelected(file);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    handleCandidate(file);
  }

  return (
    <section className="panel uploader-panel" aria-label="WAV Audio Upload">
      <div className="panel-header">
        <h2>Audio Recording Input</h2>
        <span className="pill pill-muted">WAV Format · Local MVP</span>
      </div>

      <div
        className={`dropzone ${isDragging ? "dropzone-active" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => !isLoading && inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !isLoading) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".wav,audio/wav,audio/x-wav"
          className="sr-only"
          disabled={isLoading}
          onChange={(e) => handleCandidate(e.target.files?.[0])}
        />
        <div className="dropzone-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path d="M12 16V4m0 0L8 8m4-4l4 4" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </div>
        <p className="dropzone-title">
          {selectedFile ? "Click or drop to replace WAV file" : "Drop a WAV recording here or click to browse"}
        </p>
        <p className="dropzone-subtitle">
          Uploaded recordings are analysed locally by the FastAPI backend (max 25 MB).
        </p>
      </div>

      {selectedFile && (
        <div className="file-card">
          <div className="file-meta">
            <div className="file-name" title={selectedFile.name}>
              {selectedFile.name}
            </div>
            <div className="file-details">
              <span>{formatFileSize(selectedFile.size)}</span>
              <span>·</span>
              <span>{selectedFile.type || "audio/wav"}</span>
            </div>
          </div>
          {previewUrl && (
            <audio className="audio-preview" controls src={previewUrl} preload="metadata" />
          )}
        </div>
      )}

      <div className="action-row">
        <button
          type="button"
          className="btn btn-primary"
          disabled={!selectedFile || isLoading}
          onClick={onAnalyze}
        >
          {isLoading ? (
            <>
              <span className="spinner" aria-hidden="true" />
              Analysing Recording...
            </>
          ) : (
            "Analyze Recording"
          )}
        </button>

        {selectedFile && (
          <button
            type="button"
            className="btn btn-ghost"
            disabled={isLoading}
            onClick={() => {
              if (inputRef.current) inputRef.current.value = "";
              onClear();
            }}
          >
            Clear
          </button>
        )}
      </div>
    </section>
  );
}
