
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
    throw new Error(
      "Please select a synthetic case."
    );
  }

  const response = await api.post(
    `${V2_PREFIX}/demo-cases/${encodeURIComponent(caseId)}/predict`,
    null,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 9. Custom simulation configuration
// -----------------------------------------------

export async function getSimulationConfig(signal) {
  const response = await api.get(
    `${V2_PREFIX}/simulation/config`,
    { signal }
  );

  return response.data;
}

// -----------------------------------------------
// 10. Custom simulation prediction
// -----------------------------------------------

export async function predictSimulation(
  {
    age,
    sex,
    evidences,
    top_k = 5,
    acknowledge_simulation = false,
  },
  signal
) {
  if (acknowledge_simulation !== true) {
    throw new Error(
      "Please acknowledge the fictional simulation requirements."
    );
  }

  if (
    !Number.isInteger(top_k) ||
    top_k < 1 ||
    top_k > 5
  ) {
    throw new Error(
      "Simulation supports between one and five rankings."
    );
  }

  if (
    typeof age !== "number" ||
    !Number.isFinite(age) ||
    age < 0 ||
    age > 120
  ) {
    throw new Error(
      "Please enter a valid fictional age between 0 and 120."
    );
  }

  if (sex !== "M" && sex !== "F") {
    throw new Error(
      "Please select a valid fictional sex."
    );
  }

  if (
    !evidences ||
    typeof evidences !== "object" ||
    Array.isArray(evidences)
  ) {
    throw new Error(
      "Invalid simulation evidence."
    );
  }

  const response = await api.post(
    `${V2_PREFIX}/simulation/predict`,
    {
      age,
      sex,
      evidences,
      top_k,
      acknowledge_simulation,
    },
    {
      signal,
      headers: {
        "Content-Type": "application/json",
      },
    }
  );

  return response.data;
}

// -----------------------------------------------
// 11. Error handling
// -----------------------------------------------

export function getApiError(error) {
  if (error?.code === "ERR_CANCELED") {
    return "Request cancelled.";
  }

  if (
    error?.code === "ECONNABORTED" ||
    error?.code === "ETIMEDOUT"
  ) {
    return (
      "The server is taking too long to respond. " +
      "Please try again."
    );
  }

  if (!error?.response) {
    const validationMessages = [
      "Please select a synthetic case.",
      "Please acknowledge the fictional simulation requirements.",
      "Simulation supports between one and five rankings.",
      "Please enter a valid fictional age between 0 and 120.",
      "Please select a valid fictional sex.",
      "Invalid simulation evidence.",
    ];

    if (validationMessages.includes(error?.message)) {
      return error.message;
    }

    return "Unable to connect to the backend server.";
  }

  const status = error.response.status;
  const detail = error.response.data?.detail;

  const retryAfter = Number(
    error.response.headers?.["retry-after"]
  );

  switch (status) {
    case 400:
      return (
        "Invalid evidence values. " +
        "Please review your selections."
      );

    case 401:
      return "Authorization is required.";

    case 403:
      return typeof detail === "string"
        ? detail
        : (
          "Custom simulation is unavailable " +
          "in the public demonstration."
        );

    case 404:
      return (
        "The requested resource or " +
        "synthetic case is unavailable."
      );

    case 408:
      return (
        "The simulation request timed out. " +
        "Please try again."
      );

    case 413:
      return (
        "The simulation request is too large. " +
        "Please reduce the selected evidence."
      );

    case 415:
      return "Unsupported request format.";

    case 422:
      return (
        "Please check the required fields, input values " +
        "and simulation acknowledgement."
      );

    case 429:
      if (
        Number.isFinite(retryAfter) &&
        retryAfter > 0
      ) {
        return (
          `Simulation request limit reached. ` +
          `Please try again in ${Math.ceil(retryAfter)} seconds.`
        );
      }

      return (
        "Too many simulation requests. " +
        "Please try again later."
      );

    case 500:
      return "An internal server error occurred.";

    case 502:
      return (
        "The backend server is temporarily unavailable."
      );

    case 503:
      if (
        Number.isFinite(retryAfter) &&
        retryAfter > 0
      ) {
        return (
          `The simulation engine is busy. ` +
          `Please try again in ${Math.ceil(retryAfter)} seconds.`
        );
      }

      return (
        "The prediction service is temporarily unavailable."
      );

    case 504:
      return (
        "The server response timed out. " +
        "Please try again."
      );

    default:
      return "An unexpected error occurred.";
  }
}

// -----------------------------------------------
// 12. Service exports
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
  getSimulationConfig,
  predictSimulation,
  getApiError,
};

export default apiV2;
