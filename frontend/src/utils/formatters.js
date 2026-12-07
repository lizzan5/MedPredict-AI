
export function formatPercentage(
  value,
  decimals = 2
) {
  if (
    value === null ||
    value === undefined ||
    !Number.isFinite(Number(value))
  ) {
    return "N/A";
  }

  return `${(Number(value) * 100).toFixed(decimals)}%`;
}

export function formatScore(
  value,
  decimals = 2
) {
  if (
    value === null ||
    value === undefined ||
    !Number.isFinite(Number(value))
  ) {
    return "N/A";
  }

  return `${Number(value).toFixed(decimals)}%`;
}

export function formatNumber(value) {
  if (
    value === null ||
    value === undefined ||
    !Number.isFinite(Number(value))
  ) {
    return "N/A";
  }

  return Number(value).toLocaleString("en-US");
}

export function formatMilliseconds(value) {
  if (
    value === null ||
    value === undefined ||
    !Number.isFinite(Number(value))
  ) {
    return "N/A";
  }

  return `${Number(value).toFixed(2)} ms`;
}

export function formatDecimal(
  value,
  decimals = 4
) {
  if (
    value === null ||
    value === undefined ||
    !Number.isFinite(Number(value))
  ) {
    return "N/A";
  }

  return Number(value).toFixed(decimals);
}

export function formatEvidenceType(type) {
  const types = {
    B: "Yes / No",
    C: "Single choice",
    M: "Multiple choice",
  };

  return types[type] || "Unknown";
}
