
/* ========================================
   MEDPREDICT AI V2
   PERFORMANCE UTILITY FUNCTIONS
======================================== */

/* ========================================
   MODEL COLORS
======================================== */

export const MODEL_COLORS = {
  "Five-Model Ensemble": "#2dd4bf",
  "Two-Model Ensemble": "#14b8a6",
  "Logistic Regression": "#60a5fa",
  "Tuned Logistic Regression": "#818cf8",
  "Random Forest": "#f59e0b",
  "XGBoost": "#a78bfa",
  "LightGBM": "#22c55e",
  "Tuned LightGBM": "#84cc16",
  "CatBoost": "#f472b6",
  "Neural Network": "#38bdf8",
};

export const METRIC_COLORS = {
  accuracy: "#2dd4bf",
  precision: "#60a5fa",
  recall: "#a78bfa",
  f1: "#22c55e",
  correct: "#0d9488",
  incorrect: "#ef4444",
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
   FORMAT PERCENTAGE
======================================== */

export function formatPercentage(
  value,
  decimals = 2
) {
  if (!isValidNumber(value)) {
    return "N/A";
  }

  return `${(value * 100).toFixed(decimals)}%`;
}

/* ========================================
   CONVERT TO PERCENTAGE NUMBER
======================================== */

export function toPercentage(
  value,
  decimals = 4
) {
  if (!isValidNumber(value)) {
    return null;
  }

  return Number(
    (value * 100).toFixed(decimals)
  );
}

/* ========================================
   FORMAT DECIMAL
======================================== */

export function formatDecimal(
  value,
  decimals = 6
) {
  if (!isValidNumber(value)) {
    return "N/A";
  }

  return value.toFixed(decimals);
}

/* ========================================
   FORMAT NUMBER
======================================== */

export function formatNumber(value) {
  if (!isValidNumber(value)) {
    return "N/A";
  }

  return value.toLocaleString("en-US");
}

/* ========================================
   GET MODEL COLOR
======================================== */

export function getModelColor(modelName) {
  return MODEL_COLORS[modelName] || "#64748b";
}

/* ========================================
   GET PRIMARY MODEL NAME
======================================== */

export function getPrimaryModelName(report) {
  return report?.primary_model?.name || "N/A";
}

/* ========================================
   GET MODEL COMPARISON DATA
======================================== */

export function getModelComparison(report) {
  const models = report?.model_comparison;

  if (!Array.isArray(models)) {
    return [];
  }

  return models
    .filter(
      (model) =>
        typeof model?.model === "string" &&
        isValidNumber(model.accuracy)
    )
    .map((model) => ({
      ...model,
      color: getModelColor(model.model),
      isPrimary:
        model.model === getPrimaryModelName(report),
    }));
}

/* ========================================
   SORT MODELS
======================================== */

export function sortModels(
  models = [],
  metric = "accuracy",
  direction = "desc"
) {
  return [...models].sort((a, b) => {
    const first = a[metric];
    const second = b[metric];

    if (
      !isValidNumber(first) &&
      !isValidNumber(second)
    ) {
      return 0;
    }

    if (!isValidNumber(first)) {
      return 1;
    }

    if (!isValidNumber(second)) {
      return -1;
    }

    return direction === "asc"
      ? first - second
      : second - first;
  });
}

/* ========================================
   GET BEST MODEL BY METRIC
======================================== */

export function getBestModel(
  report,
  metric = "accuracy"
) {
  const models = getModelComparison(report)
    .filter((model) =>
      isValidNumber(model[metric])
    );

  const lowerIsBetter = [
    "log_loss",
    "incorrect_predictions",
  ].includes(metric);

  const sorted = sortModels(
    models,
    metric,
    lowerIsBetter ? "asc" : "desc"
  );

  return sorted[0] || null;
}

/* ========================================
   ACCURACY CHART DATA
======================================== */

export function getAccuracyChartData(report) {
  const models = sortModels(
    getModelComparison(report),
    "accuracy",
    "desc"
  );

  return models.map((model) => ({
    name: model.model,
    accuracy: toPercentage(model.accuracy),
    macroF1: toPercentage(model.macro_f1),
    color: model.color,
    isPrimary: model.isPrimary,
  }));
}

/* ========================================
   EVALUATION METRICS CHART
======================================== */

export function getEvaluationMetricsData(report) {
  const performance = report?.performance || {};

  return [
    {
      name: "Accuracy",
      value: toPercentage(
        performance.clean_test_accuracy
      ),
      color: METRIC_COLORS.accuracy,
    },
    {
      name: "Macro Precision",
      value: toPercentage(
        performance.macro_precision
      ),
      color: METRIC_COLORS.precision,
    },
    {
      name: "Macro Recall",
      value: toPercentage(
        performance.macro_recall
      ),
      color: METRIC_COLORS.recall,
    },
    {
      name: "Macro F1-score",
      value: toPercentage(
        performance.macro_f1
      ),
      color: METRIC_COLORS.f1,
    },
    {
      name: "Weighted F1-score",
      value: toPercentage(
        performance.weighted_f1
      ),
      color: "#38bdf8",
    },
    {
      name: "Top-3 Accuracy",
      value: toPercentage(
        performance.top3_accuracy
      ),
      color: "#818cf8",
    },
    {
      name: "Top-5 Accuracy",
      value: toPercentage(
        performance.top5_accuracy
      ),
      color: "#84cc16",
    },
  ].filter((metric) =>
    isValidNumber(metric.value)
  );
}

/* ========================================
   PREDICTION OUTCOME DATA
======================================== */

export function getPredictionOutcomeData(report) {
  const performance = report?.performance || {};

  const correct = performance.correct_predictions;

  const incorrect =
    performance.incorrect_predictions;

  if (
    !Number.isInteger(correct) ||
    !Number.isInteger(incorrect) ||
    correct < 0 ||
    incorrect < 0
  ) {
    return [];
  }

  return [
    {
      name: "Correct predictions",
      value: correct,
      color: METRIC_COLORS.correct,
    },
    {
      name: "Incorrect predictions",
      value: incorrect,
      color: METRIC_COLORS.incorrect,
    },
  ];
}

/* ========================================
   PREDICTION OUTCOME SUMMARY
======================================== */

export function getOutcomeSummary(report) {
  const outcomes = getPredictionOutcomeData(report);

  if (outcomes.length !== 2) {
    return {
      correct: null,
      incorrect: null,
      total: null,
      accuracy: null,
      errorRate: null,
    };
  }

  const correct = outcomes[0].value;
  const incorrect = outcomes[1].value;

  const total = correct + incorrect;

  return {
    correct,
    incorrect,
    total,

    accuracy:
      total > 0
        ? correct / total
        : null,

    errorRate:
      total > 0
        ? incorrect / total
        : null,
  };
}

/* ========================================
   DISEASE-WISE PERFORMANCE
======================================== */

export function getDiseasePerformance(report) {
  const diseases = report?.weakest_diseases;

  if (!Array.isArray(diseases)) {
    return [];
  }

  return diseases
    .filter(
      (disease) =>
        typeof disease?.disease === "string" &&
        isValidNumber(disease.recall)
    )
    .map((disease) => ({
      disease: disease.disease,
      precision: disease.precision,
      recall: disease.recall,
      f1Score: disease.f1_score,
      support: disease.support,

      precisionPercentage:
        toPercentage(disease.precision),

      recallPercentage:
        toPercentage(disease.recall),

      f1Percentage:
        toPercentage(disease.f1_score),
    }))
    .sort((a, b) => a.recall - b.recall);
}

/* ========================================
   MODEL TYPE
======================================== */

export function getModelType(modelName) {
  const name = String(modelName || "")
    .toLowerCase();

  if (name.includes("ensemble")) {
    return "Ensemble";
  }

  if (name.includes("logistic")) {
    return "Linear model";
  }

  if (name.includes("random forest")) {
    return "Bagging";
  }

  if (
    name.includes("xgboost") ||
    name.includes("lightgbm") ||
    name.includes("catboost")
  ) {
    return "Gradient boosting";
  }

  if (name.includes("neural")) {
    return "Neural network";
  }

  return "Machine learning";
}

/* ========================================
   ACCURACY IMPROVEMENT
   Returns percentage points
======================================== */

export function getAccuracyImprovement(
  primaryAccuracy,
  comparisonAccuracy
) {
  if (
    !isValidNumber(primaryAccuracy) ||
    !isValidNumber(comparisonAccuracy)
  ) {
    return null;
  }

  return Number(
    (
      (primaryAccuracy - comparisonAccuracy) *
      100
    ).toFixed(4)
  );
}

/* ========================================
   PERFORMANCE OVERVIEW
======================================== */

export function getPerformanceOverview(report) {
  const performance = report?.performance || {};

  const dataset = report?.dataset || {};

  return {
    accuracy: performance.clean_test_accuracy,
    officialAccuracy:
      performance.official_test_accuracy,

    validationAccuracy:
      performance.validation_accuracy,

    precision: performance.macro_precision,
    recall: performance.macro_recall,
    macroF1: performance.macro_f1,
    weightedF1: performance.weighted_f1,

    top3Accuracy: performance.top3_accuracy,
    top5Accuracy: performance.top5_accuracy,

    correct: performance.correct_predictions,
    incorrect: performance.incorrect_predictions,

    testRecords: dataset.clean_test_records,
    trainingRecords: dataset.training_records,
    validationRecords:
      dataset.clean_validation_records,

    diseaseCategories: dataset.disease_categories,
    evidenceCategories: dataset.evidence_categories,
    encodedFeatures: dataset.encoded_features,

    totalModels: getModelComparison(report).length,

    primaryModel: getPrimaryModelName(report),
  };
}