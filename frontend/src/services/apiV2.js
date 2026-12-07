
import api from "../api";

const V2_PREFIX = "/api/v2";

// -----------------------------------------------
// 1. System health
// -----------------------------------------------

export async function getHealth(signal) {
  const response = await api.get(
    `${V2_PREFIX}/health`,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 2. Evidence catalog
// -----------------------------------------------

export async function getEvidences(signal) {
  const response = await api.get(
    `${V2_PREFIX}/evidences`,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 3. Supported diseases
// -----------------------------------------------

export async function getDiseases(signal) {
  const response = await api.get(
    `${V2_PREFIX}/diseases`,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 4. Model performance
// -----------------------------------------------

export async function getPerformance(signal) {
  const response = await api.get(
    `${V2_PREFIX}/performance`,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 5. Uncertainty thresholds
// -----------------------------------------------

export async function getThresholds(signal) {
  const response = await api.get(
    `${V2_PREFIX}/thresholds`,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 6. Local disease classification
// -----------------------------------------------

export async function predictDisease(
  { age, sex, evidences, top_k = 5 },
  signal
) {
  const response = await api.post(
    `${V2_PREFIX}/predict`,
    {
      age,
      sex,
      evidences,
      top_k,
    },
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 7. Synthetic demo case catalog
// -----------------------------------------------

export async function getDemoCases(signal) {
  const response = await api.get(
    `${V2_PREFIX}/demo-cases`,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 8. Synthetic demo prediction
// -----------------------------------------------

export async function predictDemoCase(caseId, signal) {
  if (
    typeof caseId !== "string" ||
    !caseId.trim()
  ) {
    throw new Error("Please select a synthetic case.");
  }

  const response = await api.post(
    `${V2_PREFIX}/demo-cases/${encodeURIComponent(caseId)}/predict`,
    null,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 9. Error handling
// -----------------------------------------------

export function getApiError(error) {
  if (error?.code === "ERR_CANCELED") {
    return "Request cancelled.";
  }

  if (
    error?.code === "ECONNABORTED" ||
    error?.code === "ETIMEDOUT"
  ) {
    return "The server is taking too long to respond. Please try again.";
  }

  if (!error?.response) {
    if (error?.message === "Please select a synthetic case.") {
      return error.message;
    }

    return "Unable to connect to the backend server.";
  }

  const status = error.response.status;
  const detail = error.response.data?.detail;

  switch (status) {
    case 400:
      return "Invalid evidence values. Please review your selections.";

    case 403:
      return typeof detail === "string"
        ? detail
        : "Custom predictions are disabled in the public demo. Please select a synthetic case.";

    case 404:
      return "The requested resource or synthetic case is unavailable.";

    case 422:
      return "Please check the required fields and input values.";

    case 429:
      return "Too many requests. Please try again later.";

    case 500:
      return "An internal server error occurred.";

    case 503:
      return "The prediction service is temporarily unavailable.";

    default:
      return typeof detail === "string"
        ? detail
        : "An unexpected error occurred.";
  }
}

// -----------------------------------------------
// 10. Service exports
// -----------------------------------------------

const apiV2 = {
  getHealth,
  getEvidences,
  getDiseases,
  getPerformance,
  getThresholds,
  predictDisease,
  getDemoCases,
  predictDemoCase,
  getApiError,
};

export default apiV2;
