const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

function buildUrl(path) {
  return `${API_BASE_URL}${path}`;
}

export async function checkBackendHealth() {
  const response = await fetch(buildUrl("/health"));
  if (!response.ok) {
    throw new Error("Backend health check failed.");
  }
  return response.json();
}

export async function verifyCallerNumber(phoneNumber) {
  const response = await fetch(
    buildUrl(`/api/caller/verify?phone_number=${encodeURIComponent(phoneNumber)}`)
  );
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const detail =
      payload && typeof payload.detail === "string"
        ? payload.detail
        : `Caller verification failed (HTTP ${response.status}).`;
    throw new Error(detail);
  }
  return payload;
}

export async function fetchMockCallerDirectory() {
  const response = await fetch(buildUrl("/api/caller/directory"));
  if (!response.ok) {
    throw new Error("Could not load mock caller directory.");
  }
  return response.json();
}

export async function analyzeWavFile(file, phoneNumber = "") {
  const formData = new FormData();
  formData.append("file", file);
  if (phoneNumber && phoneNumber.trim()) {
    formData.append("phone_number", phoneNumber.trim());
  }

  const response = await fetch(buildUrl("/api/analyze"), {
    method: "POST",
    body: formData,
  });

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const detail =
      payload && typeof payload.detail === "string"
        ? payload.detail
        : `Analysis request failed (HTTP ${response.status}).`;
    throw new Error(detail);
  }

  return payload;
}

export async function fetchAnalysisResult(analysisId) {
  const response = await fetch(buildUrl(`/api/result/${encodeURIComponent(analysisId)}`));
  if (!response.ok) {
    throw new Error("Could not load saved analysis result.");
  }
  return response.json();
}

export async function fetchAnalysisHistory(limit = 10) {
  const response = await fetch(buildUrl(`/api/history?limit=${encodeURIComponent(limit)}`));
  if (!response.ok) {
    throw new Error("Could not load analysis history.");
  }
  return response.json();
}
