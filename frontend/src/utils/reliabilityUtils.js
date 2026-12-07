
/* ========================================
   MEDPREDICT AI V2
   RELIABILITY UTILITIES
======================================== */


/* ========================================
   MODEL COLOURS
======================================== */

export const MODEL_COLORS = {

  "Five-Model Ensemble": "#2dd4bf",

  "Two-Model Ensemble": "#fbbf24",

  "Logistic Regression": "#60a5fa",

  "Tuned Logistic Regression": "#a78bfa",

};


export const RELIABILITY_COLORS = {

  primary: "#2dd4bf",

  success: "#22c55e",

  warning: "#f59e0b",

  danger: "#ef4444",

  original: "#fbbf24",

  calibrated: "#0d9488",

  muted: "#94a3b8",

};


/* ========================================
   EVIDENCE LEVELS
======================================== */

export const EVIDENCE_LEVELS = [
  10,
  25,
  50,
  75,
  100,
];


export const ROBUSTNESS_METRICS = {

  accuracy: "Top-1 accuracy",

  macro_f1: "Macro F1-score",

  top3_accuracy: "Top-3 accuracy",

  top5_accuracy: "Top-5 accuracy",

};


/* ========================================
   BASIC VALIDATION
======================================== */

export function isValidNumber(value) {

  return (
    typeof value === "number" &&
    Number.isFinite(value)
  );

}


export function isValidRate(value) {

  return (
    isValidNumber(value) &&
    value >= 0 &&
    value <= 1
  );

}


/* ========================================
   NUMBER FORMATTING
======================================== */

export function formatPercentage(
  value,
  decimals = 2
) {

  if (!isValidRate(value)) {
    return "N/A";
  }

  return `${(value * 100).toFixed(decimals)}%`;

}


export function formatScore(
  value,
  decimals = 2
) {

  if (!isValidNumber(value)) {
    return "N/A";
  }

  return `${value.toFixed(decimals)}%`;

}


export function formatNumber(value) {

  if (!isValidNumber(value)) {
    return "N/A";
  }

  return value.toLocaleString("en-US");

}


export function formatDecimal(
  value,
  decimals = 4
) {

  if (!isValidNumber(value)) {
    return "N/A";
  }

  return value.toFixed(decimals);

}


export function toPercentage(
  value,
  decimals = 4
) {

  if (!isValidRate(value)) {
    return null;
  }

  return Number(
    (value * 100).toFixed(decimals)
  );

}


/* ========================================
   MODEL COLOUR
======================================== */

export function getModelColor(modelName) {

  return (
    MODEL_COLORS[modelName] ||
    "#64748b"
  );

}


/* ========================================
   NORMALIZE EVIDENCE LEVEL
======================================== */

export function normalizeEvidenceLevel(
  value
) {

  if (
    !isValidNumber(value) ||
    value <= 0 ||
    value > 100
  ) {
    return null;
  }

  const percentage =
    value <= 1
      ? value * 100
      : value;

  return Number(
    percentage.toFixed(4)
  );

}


/* ========================================
   GET ROBUSTNESS RESULTS
======================================== */

export function getRobustnessResults(
  report
) {

  if (
    !Array.isArray(
      report?.robustness_results
    )
  ) {
    return [];
  }

  return report.robustness_results

    .filter(
      (record) =>
        typeof record.model === "string" &&
        isValidRate(record.accuracy)
    )

    .map((record) => ({

      ...record,

      evidenceLevel:
        normalizeEvidenceLevel(
          record.evidence_availability
        ),

      actualEvidenceLevel:
        normalizeEvidenceLevel(
          record.actual_evidence_availability
        ),

      accuracyPercentage:
        toPercentage(record.accuracy),

      macroF1Percentage:
        toPercentage(record.macro_f1),

      top3Percentage:
        toPercentage(
          record.top3_accuracy
        ),

      top5Percentage:
        toPercentage(
          record.top5_accuracy
        ),

      color:
        getModelColor(record.model),

    }))

    .filter(
      (record) =>
        record.evidenceLevel !== null
    )

    .sort(
      (a, b) =>
        a.evidenceLevel - b.evidenceLevel
    );

}


/* ========================================
   GET AVAILABLE MODELS
======================================== */

export function getRobustnessModels(
  report
) {

  const records =
    getRobustnessResults(report);

  return [
    ...new Set(
      records.map(
        (record) => record.model
      )
    ),
  ];

}


/* ========================================
   GET AVAILABLE EVIDENCE LEVELS
======================================== */

export function getAvailableEvidenceLevels(
  report
) {

  const records =
    getRobustnessResults(report);

  return [
    ...new Set(
      records.map(
        (record) => record.evidenceLevel
      )
    ),
  ].sort((a, b) => a - b);

}


/* ========================================
   GET PRIMARY MODEL
======================================== */

export function getPrimaryModelName(
  report
) {

  return (
    report?.primary_model?.name ||
    null
  );

}


/* ========================================
   FILTER RESULTS BY MODEL
======================================== */

export function getModelRobustness(
  report,
  modelName
) {

  return getRobustnessResults(report)

    .filter(
      (record) =>
        record.model === modelName
    )

    .sort(
      (a, b) =>
        a.evidenceLevel - b.evidenceLevel
    );

}


/* ========================================
   FILTER RESULTS BY EVIDENCE LEVEL
======================================== */

export function getEvidenceLevelResults(
  report,
  evidenceLevel
) {

  const level =
    Number(evidenceLevel);

  return getRobustnessResults(report)

    .filter(
      (record) =>
        record.evidenceLevel === level
    )

    .sort(
      (a, b) =>
        b.accuracy - a.accuracy
    );

}


/* ========================================
   GET SINGLE BENCHMARK RESULT
======================================== */

export function getRobustnessRecord(
  report,
  modelName,
  evidenceLevel
) {

  return (

    getRobustnessResults(report).find(

      (record) =>
        record.model === modelName &&
        record.evidenceLevel ===
          Number(evidenceLevel)

    ) || null

  );

}


/* ========================================
   MULTI-MODEL CHART DATA
======================================== */

export function getRobustnessChartData(
  report,
  metric = "accuracy"
) {

  if (
    !Object.prototype.hasOwnProperty.call(
      ROBUSTNESS_METRICS,
      metric
    )
  ) {
    return [];
  }

  const records =
    getRobustnessResults(report);

  const models =
    getRobustnessModels(report);

  const levels =
    getAvailableEvidenceLevels(report);

  return levels.map((level) => {

    const row = {

      evidence: `${level}%`,

      evidenceLevel: level,

    };

    models.forEach((modelName) => {

      const record = records.find(

        (item) =>
          item.model === modelName &&
          item.evidenceLevel === level

      );

      row[modelName] = record

        ? toPercentage(record[metric])

        : null;

    });

    return row;

  });

}


/* ========================================
   SINGLE MODEL TOP-K CHART DATA
======================================== */

export function getTopKChartData(
  report,
  modelName
) {

  return getModelRobustness(
    report,
    modelName
  ).map((record) => ({

    evidence:
      `${record.evidenceLevel}%`,

    evidenceLevel:
      record.evidenceLevel,

    actualEvidenceLevel:
      record.actualEvidenceLevel,

    accuracy:
      record.accuracyPercentage,

    top3:
      record.top3Percentage,

    top5:
      record.top5Percentage,

  }));

}


/* ========================================
   ACCURACY DEGRADATION
======================================== */

export function getAccuracyDrop(
  baselineAccuracy,
  currentAccuracy
) {

  if (
    !isValidRate(baselineAccuracy) ||
    !isValidRate(currentAccuracy)
  ) {
    return null;
  }

  return Number(

    (
      (baselineAccuracy - currentAccuracy)
      * 100
    ).toFixed(4)

  );

}


/* ========================================
   RELATIVE ACCURACY RETENTION
======================================== */

export function getAccuracyRetention(
  baselineAccuracy,
  currentAccuracy
) {

  if (
    !isValidRate(baselineAccuracy) ||
    !isValidRate(currentAccuracy) ||
    baselineAccuracy === 0
  ) {
    return null;
  }

  return Number(

    (
      currentAccuracy /
      baselineAccuracy *
      100
    ).toFixed(4)

  );

}


/* ========================================
   RELATIVE METRIC REDUCTION
======================================== */

export function getRelativeReduction(
  original,
  updated
) {

  if (
    !isValidNumber(original) ||
    !isValidNumber(updated) ||
    original <= 0 ||
    updated < 0
  ) {
    return null;
  }

  return Number(

    (
      (original - updated) /
      original *
      100
    ).toFixed(4)

  );

}


/* ========================================
   ROBUSTNESS SUMMARY
======================================== */

export function getRobustnessSummary(
  report,
  modelName = getPrimaryModelName(report)
) {

  const records =
    getModelRobustness(
      report,
      modelName
    );

  const full =
    records.find(
      (record) =>
        record.evidenceLevel === 100
    ) || null;

  const half =
    records.find(
      (record) =>
        record.evidenceLevel === 50
    ) || null;

  const lowest =
    records[0] || null;

  return {

    modelName,

    totalRecords:
      report?.dataset
        ?.robustness_test_records ?? null,

    evidenceLevels:
      records.length,

    fullEvidenceAccuracy:
      full?.accuracy ?? null,

    halfEvidenceAccuracy:
      half?.accuracy ?? null,

    lowestEvidenceLevel:
      lowest?.evidenceLevel ?? null,

    lowestEvidenceAccuracy:
      lowest?.accuracy ?? null,

    halfEvidenceDrop:
      getAccuracyDrop(
        full?.accuracy,
        half?.accuracy
      ),

    maximumEvidenceLevelDrop:
      getAccuracyDrop(
        full?.accuracy,
        lowest?.accuracy
      ),

    accuracyRetention:
      getAccuracyRetention(
        full?.accuracy,
        lowest?.accuracy
      ),

  };

}


/* ========================================
   EVIDENCE SIMULATOR DATA
======================================== */

export function getEvidenceSimulation(
  report,
  modelName,
  evidenceLevel
) {

  const record =
    getRobustnessRecord(
      report,
      modelName,
      evidenceLevel
    );

  if (!record) {
    return null;
  }

  const baseline =
    getRobustnessRecord(
      report,
      modelName,
      100
    );

  const totalRecords =
    report?.dataset
      ?.robustness_test_records;

  const validTotal =

    Number.isInteger(totalRecords) &&
    totalRecords > 0;

  const validErrors =

    validTotal &&
    Number.isInteger(
      record.incorrect_predictions
    ) &&
    record.incorrect_predictions >= 0 &&
    record.incorrect_predictions <=
      totalRecords;

  const incorrect = validErrors

    ? record.incorrect_predictions

    : null;

  const correct = validErrors

    ? totalRecords - incorrect

    : null;

  return {

    modelName,

    evidenceLevel:
      record.evidenceLevel,

    actualEvidenceLevel:
      record.actualEvidenceLevel,

    accuracy:
      record.accuracy,

    macroF1:
      record.macro_f1 ?? null,

    top3Accuracy:
      record.top3_accuracy ?? null,

    top5Accuracy:
      record.top5_accuracy ?? null,

    totalRecords:
      validTotal ? totalRecords : null,

    correctPredictions:
      correct,

    incorrectPredictions:
      incorrect,

    accuracyDrop:
      getAccuracyDrop(
        baseline?.accuracy,
        record.accuracy
      ),

    accuracyRetention:
      getAccuracyRetention(
        baseline?.accuracy,
        record.accuracy
      ),

    ece:
      record.ece ?? null,

    highConfidenceErrors:
      record.high_confidence_errors ?? null,

    simulated: true,

    liveInference: false,

  };

}


/* ========================================
   CALIBRATION SUMMARY
======================================== */

export function getCalibrationSummary(
  report,
  health
) {

  const calibration =
    report?.calibration || {};

  return {

    method:
      calibration.method || "N/A",

    scope:
      calibration.scope || "N/A",

    temperature:
      calibration.temperature ?? null,

    originalLogLoss:
      calibration.original_log_loss ?? null,

    calibratedLogLoss:
      calibration.calibrated_log_loss ?? null,

    originalECE:
      calibration.original_ece ?? null,

    calibratedECE:
      calibration.calibrated_ece ?? null,

    originalBrierScore:
      calibration.original_brier_score ?? null,

    calibratedBrierScore:
      calibration.calibrated_brier_score ?? null,

    originalHighConfidenceErrors:
      calibration.original_high_confidence_errors
      ?? null,

    calibratedHighConfidenceErrors:
      calibration.calibrated_high_confidence_errors
      ?? null,

    logLossReduction:
      getRelativeReduction(
        calibration.original_log_loss,
        calibration.calibrated_log_loss
      ),

    eceReduction:
      getRelativeReduction(
        calibration.original_ece,
        calibration.calibrated_ece
      ),

    brierScoreReduction:
      getRelativeReduction(
        calibration.original_brier_score,
        calibration.calibrated_brier_score
      ),

    calibrationEnabled:

      typeof health?.calibration_enabled
        === "boolean"

        ? health.calibration_enabled

        : null,

    offlineEvaluation: true,

  };

}


/* ========================================
   CALIBRATION COMPARISON DATA
======================================== */

export function getCalibrationComparison(
  report
) {

  const calibration =
    getCalibrationSummary(report);

  return [

    {

      name: "Log loss",

      original:
        calibration.originalLogLoss,

      calibrated:
        calibration.calibratedLogLoss,

      reduction:
        calibration.logLossReduction,

      unit: "decimal",

    },

    {

      name: "Expected calibration error",

      original:
        calibration.originalECE,

      calibrated:
        calibration.calibratedECE,

      reduction:
        calibration.eceReduction,

      unit: "percentage",

    },

    {

      name: "Brier score",

      original:
        calibration.originalBrierScore,

      calibrated:
        calibration.calibratedBrierScore,

      reduction:
        calibration.brierScoreReduction,

      unit: "decimal",

    },

  ].filter(

    (metric) =>
      isValidNumber(metric.original) &&
      isValidNumber(metric.calibrated)

  );

}


/* ========================================
   UNCERTAINTY THRESHOLDS
======================================== */

export function getThresholdData(
  thresholds
) {

  if (!thresholds) {
    return [];
  }

  return [

    {

      id: "evidence_quantity",

      label: "Active evidence groups",

      value:
        thresholds.minimum_active_evidence,

      operator: ">=",

      unit: "groups",

      description:
        "Minimum active evidence groups required before inference.",

    },

    {

      id: "top_model_score",

      label: "Top model score",

      value:
        thresholds.minimum_top_score,

      operator: ">=",

      unit: "%",

      description:
        "Minimum score assigned to the highest-ranked category.",

    },

    {

      id: "score_margin",

      label: "Score margin",

      value:
        thresholds.minimum_score_margin,

      operator: ">=",

      unit: "pp",

      description:
        "Minimum difference between the two highest model scores.",

    },

    {

      id: "model_agreement",

      label: "Model agreement",

      value:
        thresholds.minimum_model_agreement,

      operator: ">=",

      unit: "%",

      description:
        "Minimum percentage of component models agreeing with the ensemble prediction.",

    },

    {

      id: "normalized_entropy",

      label: "Normalized entropy",

      value:
        thresholds.maximum_normalized_entropy,

      operator: "<=",

      unit: "decimal",

      description:
        "Maximum permitted uncertainty measured using the normalized prediction distribution.",

    },

  ].filter(

    (threshold) =>
      isValidNumber(threshold.value)

  );

}


/* ========================================
   FORMAT THRESHOLD VALUE
======================================== */

export function formatThreshold(
  threshold
) {

  if (
    !threshold ||
    !isValidNumber(threshold.value)
  ) {
    return "N/A";
  }

  const operator =
    threshold.operator === ">="
      ? "≥"
      : threshold.operator === "<="
        ? "≤"
        : threshold.operator;

  if (threshold.unit === "decimal") {

    return `${operator} ${threshold.value.toFixed(2)}`;

  }

  if (threshold.unit === "%") {

    return `${operator} ${threshold.value}%`;

  }

  return `${operator} ${threshold.value} ${threshold.unit}`;

}


/* ========================================
   THRESHOLD SUMMARY
======================================== */

export function getThresholdSummary(
  thresholds
) {

  return {

    minimumEvidence:
      thresholds?.minimum_active_evidence
      ?? null,

    preferredEvidence:
      thresholds?.preferred_active_evidence
      ?? null,

    totalChecks:
      getThresholdData(thresholds).length,

    validated:

      typeof thresholds?.validated
        === "boolean"

        ? thresholds.validated

        : null,

    purpose:
      thresholds?.purpose || "N/A",

  };

}


/* ========================================
   RELIABILITY OVERVIEW
======================================== */

export function getReliabilityOverview(
  report,
  thresholds,
  health
) {

  const robustness =
    getRobustnessSummary(report);

  const calibration =
    getCalibrationSummary(
      report,
      health
    );

  const thresholdSummary =
    getThresholdSummary(thresholds);

  return {

    primaryModel:
      getPrimaryModelName(report),

    robustnessTestRecords:
      robustness.totalRecords,

    totalModels:
      getRobustnessModels(report).length,

    evidenceLevels:
      getAvailableEvidenceLevels(report)
        .length,

    fullEvidenceAccuracy:
      robustness.fullEvidenceAccuracy,

    halfEvidenceAccuracy:
      robustness.halfEvidenceAccuracy,

    lowestEvidenceAccuracy:
      robustness.lowestEvidenceAccuracy,

    lowestEvidenceLevel:
      robustness.lowestEvidenceLevel,

    accuracyDrop:
      robustness.maximumEvidenceLevelDrop,

    originalECE:
      calibration.originalECE,

    calibratedECE:
      calibration.calibratedECE,

    calibrationEnabled:
      calibration.calibrationEnabled,

    minimumEvidence:
      thresholdSummary.minimumEvidence,

    preferredEvidence:
      thresholdSummary.preferredEvidence,

    thresholdsValidated:
      thresholdSummary.validated,

    totalChecks:
      thresholdSummary.totalChecks,

  };

}


/* ========================================
   MODEL LIMITATIONS
======================================== */

export function getReliabilityLimitations(
  report
) {

  if (
    !Array.isArray(report?.limitations)
  ) {
    return [];
  }

  return report.limitations.filter(

    (limitation) =>
      typeof limitation === "string" &&
      limitation.trim().length > 0

  );

}
