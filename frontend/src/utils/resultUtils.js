
/* ========================================
   RESULT STATUS CONFIGURATION
======================================== */

export const RESULT_STATUS = {
  thresholds_met: {
    title: "Analysis completed",
    label: "Thresholds met",
    tone: "success",
    description:
      "The model satisfied all provisional uncertainty requirements.",
  },

  uncertain: {
    title: "Analysis uncertain",
    label: "Withheld",
    tone: "warning",
    description:
      "Disease rankings have been withheld because one or more uncertainty requirements were not met.",
  },

  insufficient_evidence: {
    title: "Insufficient evidence",
    label: "Analysis blocked",
    tone: "warning",
    description:
      "The minimum active evidence requirement was not satisfied.",
  },

  unknown: {
    title: "Analysis unavailable",
    label: "Unavailable",
    tone: "neutral",
    description:
      "The analysis result could not be interpreted.",
  },
};


/* ========================================
   UNCERTAINTY CHECK CONFIGURATION
======================================== */

export const CHECK_CONFIG = {
  evidence_quantity: {
    label: "Evidence quantity",
    unit: "groups",
    operator: ">=",
    decimals: 0,
    description:
      "Minimum number of active evidence groups.",
  },

  top_model_score: {
    label: "Top model score",
    unit: "%",
    operator: ">=",
    decimals: 2,
    description:
      "Minimum score assigned to the highest-ranked disease category.",
  },

  score_margin: {
    label: "Score margin",
    unit: "pp",
    operator: ">=",
    decimals: 2,
    description:
      "Minimum difference between the two highest model scores.",
  },

  model_agreement: {
    label: "Model agreement",
    unit: "%",
    operator: ">=",
    decimals: 2,
    description:
      "Minimum agreement among ensemble models.",
  },

  normalized_entropy: {
    label: "Normalized entropy",
    unit: "",
    operator: "<=",
    decimals: 4,
    description:
      "Maximum permitted uncertainty in the score distribution.",
  },
};


/* ========================================
   NUMBER VALIDATION
======================================== */

export function isValidNumber(value) {
  return (
    typeof value === "number" &&
    Number.isFinite(value)
  );
}


/* ========================================
   FORMAT MODEL SCORE
======================================== */

export function formatModelScore(
  value,
  decimals = 2
) {
  if (!isValidNumber(value)) {
    return "N/A";
  }

  return `${value.toFixed(decimals)}%`;
}


/* ========================================
   FORMAT SCORE MARGIN
======================================== */

export function formatScoreMargin(
  value,
  decimals = 2
) {
  if (!isValidNumber(value)) {
    return "N/A";
  }

  return `${value.toFixed(decimals)} pp`;
}


/* ========================================
   FORMAT ENTROPY
======================================== */

export function formatEntropy(value) {
  if (!isValidNumber(value)) {
    return "N/A";
  }

  return value.toFixed(4);
}


/* ========================================
   FORMAT INFERENCE TIME
======================================== */

export function formatInferenceTime(value) {
  if (!isValidNumber(value) || value < 0) {
    return "N/A";
  }

  if (value >= 1000) {
    return `${(value / 1000).toFixed(2)} s`;
  }

  return `${value.toFixed(2)} ms`;
}


/* ========================================
   GET RESULT STATUS
======================================== */

export function getResultStatus(status) {
  return (
    RESULT_STATUS[status] ||
    RESULT_STATUS.unknown
  );
}


/* ========================================
   PREDICTION VISIBILITY
======================================== */

export function canDisplayPredictions(result) {
  if (!result) {
    return false;
  }

  return (
    result.status === "thresholds_met" &&
    result.display_predictions === true &&
    result.inference_performed === true &&
    typeof result.prediction === "string" &&
    result.prediction.trim().length > 0
  );
}


/* ========================================
   GET TOP PREDICTIONS
======================================== */

export function getTopPredictions(result) {
  if (!canDisplayPredictions(result)) {
    return [];
  }

  if (!Array.isArray(result.top_predictions)) {
    return [];
  }

  return result.top_predictions
    .filter(
      (item) =>
        item &&
        typeof item.disease === "string" &&
        item.disease.trim().length > 0 &&
        isValidNumber(item.score) &&
        item.score >= 0 &&
        item.score <= 100
    )
    .sort((a, b) => b.score - a.score)
    .map((item, index) => ({
      rank: index + 1,
      disease: item.disease,
      score: item.score,
    }));
}


/* ========================================
   GET PRIMARY PREDICTION
======================================== */

export function getPrimaryPrediction(result) {
  const predictions = getTopPredictions(result);

  if (predictions.length === 0) {
    return null;
  }

  return predictions[0];
}


/* ========================================
   GET UNCERTAINTY CHECKS
======================================== */

export function getUncertaintyChecks(result) {
  const checks =
    result?.uncertainty_assessment?.checks;

  if (!checks || typeof checks !== "object") {
    return [];
  }

  return Object.entries(CHECK_CONFIG)
    .filter(([key]) => checks[key] != null)
    .map(([key, config]) => {
      const check = checks[key];

      return {
        key,
        label: config.label,
        description: config.description,
        operator: config.operator,
        unit: config.unit,
        decimals: config.decimals,
        value: check.value,
        threshold: check.threshold,
        passed: check.passed === true,
      };
    });
}


/* ========================================
   FORMAT UNCERTAINTY CHECK VALUE
======================================== */

export function formatCheckValue(
  value,
  check
) {
  if (!isValidNumber(value)) {
    return "N/A";
  }

  const decimals = check?.decimals ?? 2;

  const formatted = value.toFixed(decimals);

  if (check?.unit === "%") {
    return `${formatted}%`;
  }

  if (check?.unit) {
    return `${formatted} ${check.unit}`;
  }

  return formatted;
}


/* ========================================
   FORMAT THRESHOLD REQUIREMENT
======================================== */

export function formatCheckThreshold(check) {
  if (!check) {
    return "N/A";
  }

  const operator =
    check.operator === "<="
      ? "≤"
      : "≥";

  return `${operator} ${formatCheckValue(
    check.threshold,
    check
  )}`;
}


/* ========================================
   GET ASSESSMENT SUMMARY
======================================== */

export function getAssessmentSummary(result) {
  const assessment =
    result?.uncertainty_assessment;

  if (!assessment) {
    return {
      available: false,
      passed: 0,
      total: 0,
      percentage: 0,
      allPassed: false,
      failedChecks: [],
    };
  }

  const checks = getUncertaintyChecks(result);

  const passed = checks.filter(
    (check) => check.passed
  ).length;

  const total = checks.length;

  return {
    available: total > 0,
    passed,
    total,

    percentage:
      total > 0
        ? (passed / total) * 100
        : 0,

    allPassed:
      total === Object.keys(CHECK_CONFIG).length &&
      passed === total,

    failedChecks: checks.filter(
      (check) => !check.passed
    ),
  };
}


/* ========================================
   GET MODEL AGREEMENT
======================================== */

export function getModelAgreement(result) {
  if (!canDisplayPredictions(result)) {
    return null;
  }

  const agreement = result?.model_agreement;

  if (agreement) {
    return {
      agreeingModels:
        agreement.agreeing_models ?? null,

      totalModels:
        agreement.total_models ?? null,

      percentage:
        agreement.agreement_percentage ?? null,

      individualPredictions:
        agreement.individual_predictions ?? null,
    };
  }

  // Fallback to the uncertainty assessment.

  const check =
    result?.uncertainty_assessment
      ?.checks?.model_agreement;

  if (!check || !isValidNumber(check.value)) {
    return null;
  }

  return {
    agreeingModels: null,
    totalModels: null,
    percentage: check.value,
    individualPredictions: null,
  };
}


/* ========================================
   GET SCORE MARGIN
======================================== */

export function getScoreMargin(result) {
  if (!canDisplayPredictions(result)) {
    return null;
  }

  return (
    result?.uncertainty?.top_score_margin ??
    result?.uncertainty_assessment
      ?.checks?.score_margin?.value ??
    null
  );
}


/* ========================================
   GET NORMALIZED ENTROPY
======================================== */

export function getNormalizedEntropy(result) {
  return (
    result?.uncertainty?.normalized_entropy ??
    result?.uncertainty_assessment
      ?.checks?.normalized_entropy?.value ??
    null
  );
}


/* ========================================
   GET EVIDENCE SUMMARY
======================================== */

export function getEvidenceSummary(result) {
  const evidence =
    result?.evidence_assessment;

  if (!evidence) {
    return null;
  }

  return {
    status: evidence.status,

    active:
      evidence.active_evidence_groups ?? 0,

    answered:
      evidence.answered_evidences ?? 0,

    negative:
      evidence.negative_binary_answers ?? 0,

    minimumAdditional:
      evidence.minimum_additional_groups ?? 0,

    preferredAdditional:
      evidence.preferred_additional_groups ?? 0,

    message:
      evidence.message ?? "",
  };
}


/* ========================================
   GET WITHHELD REASONS
======================================== */

export function getWithheldReasons(result) {
  if (canDisplayPredictions(result)) {
    return [];
  }

  const reasons =
    result?.uncertainty_assessment?.reasons;

  if (Array.isArray(reasons)) {
    return reasons.filter(
      (reason) =>
        typeof reason === "string" &&
        reason.trim().length > 0
    );
  }

  if (typeof result?.message === "string") {
    return [result.message];
  }

  return [];
}


/* ========================================
   GET SCORE TYPE
======================================== */

export function getScoreType(result) {
  if (result?.calibrated === true) {
    return "Calibrated model score";
  }

  return "Uncalibrated model score";
}


/* ========================================
   SAFE PROGRESS BAR WIDTH
======================================== */

export function clampPercentage(value) {
  if (!isValidNumber(value)) {
    return 0;
  }

  return Math.min(
    100,
    Math.max(0, value)
  );
}
