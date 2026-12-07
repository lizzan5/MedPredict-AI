
import {
  Gauge,
  Activity,
  TrendingDown,
  AlertTriangle,
  SlidersHorizontal,
  Info,
  Target,
} from "lucide-react";

import {
  getCalibrationSummary,
  getCalibrationComparison,
  formatPercentage,
  formatDecimal,
  formatNumber,
  isValidNumber,
} from "../../utils/reliabilityUtils";


/* ========================================
   CALIBRATION METRIC DESCRIPTIONS
======================================== */

const METRIC_DESCRIPTIONS = {

  "Log loss":
    "Measures the quality of predicted probability distributions by penalizing incorrect predictions.",

  "Expected calibration error":
    "Measures the difference between model confidence and observed classification accuracy.",

  "Brier score":
    "Measures squared differences between predicted probabilities and observed outcomes.",

};


/* ========================================
   FORMAT CALIBRATION METRIC
======================================== */

function formatMetric(value, unit) {

  if (unit === "percentage") {

    return formatPercentage(value, 4);

  }

  return formatDecimal(value, 6);

}


/* ========================================
   CALIBRATION COMPARISON CARD
======================================== */

function CalibrationMetricCard({ metric }) {

  const maximum = Math.max(
    metric.original,
    metric.calibrated,
    0
  );

  const originalWidth =

    maximum > 0

      ? (metric.original / maximum) * 100

      : 0;

  const calibratedWidth =

    maximum > 0

      ? (metric.calibrated / maximum) * 100

      : 0;


  return (

    <article className="v2-calibration-metric-card">

      <div className="v2-calibration-metric-header">

        <div>

          <h3>{metric.name}</h3>

          <p>
            {METRIC_DESCRIPTIONS[metric.name]}
          </p>

        </div>

        <Activity size={23} />

      </div>


      {/* ORIGINAL METRIC */}

      <div className="v2-calibration-bar-group">

        <div className="v2-calibration-bar-heading">

          <span>Original</span>

          <strong>

            {formatMetric(
              metric.original,
              metric.unit
            )}

          </strong>

        </div>

        <div
          className="v2-calibration-bar-track"
          style={{
            height: 12,
            backgroundColor: "#263449",
            borderRadius: 8,
            overflow: "hidden",
          }}
        >

          <div
            className="v2-calibration-original-fill"
            style={{
              width: `${originalWidth}%`,
              height: "100%",
              backgroundColor: "#f59e0b",
              borderRadius: 8,
            }}
          />

        </div>

      </div>


      {/* CALIBRATED METRIC */}

      <div className="v2-calibration-bar-group">

        <div className="v2-calibration-bar-heading">

          <span>Calibrated</span>

          <strong>

            {formatMetric(
              metric.calibrated,
              metric.unit
            )}

          </strong>

        </div>

        <div
          className="v2-calibration-bar-track"
          style={{
            height: 12,
            backgroundColor: "#263449",
            borderRadius: 8,
            overflow: "hidden",
          }}
        >

          <div
            className="v2-calibration-calibrated-fill"
            style={{
              width: `${calibratedWidth}%`,
              height: "100%",
              backgroundColor: "#0d9488",
              borderRadius: 8,
            }}
          />

        </div>

      </div>


      {/* RELATIVE REDUCTION */}

      <div className="v2-calibration-improvement">

        <TrendingDown size={21} />

        <div>

          <strong>

            {isValidNumber(metric.reduction)

              ? `${formatDecimal(
                  metric.reduction,
                  2
                )}%`

              : "N/A"}

          </strong>

          <span>Relative reduction</span>

        </div>

      </div>

      <p className="v2-calibration-metric-note">

        Lower values indicate better performance
        on this metric.

      </p>

    </article>

  );

}


/* ========================================
   MAIN CALIBRATION ANALYSIS
======================================== */

export default function CalibrationAnalysis({
  report,
  health,
}) {

  const calibration =
    getCalibrationSummary(report, health);

  const comparison =
    getCalibrationComparison(report);


  /* ========================================
     HIGH-CONFIDENCE ERROR ANALYSIS
  ======================================== */

  const originalErrors =
    calibration.originalHighConfidenceErrors;

  const calibratedErrors =
    calibration.calibratedHighConfidenceErrors;

  const validErrors =

    Number.isInteger(originalErrors) &&
    Number.isInteger(calibratedErrors) &&
    originalErrors >= 0 &&
    calibratedErrors >= 0;

  const errorDifference =

    validErrors

      ? calibratedErrors - originalErrors

      : null;

  const errorIncrease =

    validErrors && originalErrors > 0

      ? (
          (calibratedErrors - originalErrors) /
          originalErrors
        ) * 100

      : null;

  const maximumErrors =

    validErrors

      ? Math.max(
          originalErrors,
          calibratedErrors,
          1
        )

      : 1;


  /* ========================================
     LIVE CALIBRATION STATUS
  ======================================== */

  const calibrationStatus =

    calibration.calibrationEnabled === true

      ? "Enabled"

      : calibration.calibrationEnabled === false

        ? "Disabled"

        : "Unknown";


  return (

    <section className="v2-panel v2-calibration-analysis">


      {/* SECTION HEADER */}

      <div className="v2-reliability-section-header">

        <div className="v2-reliability-section-icon">

          <Gauge size={25} />

        </div>

        <div>

          <h2>Confidence calibration analysis</h2>

          <p>
            Compare original and temperature-scaled
            model probabilities using offline
            evaluation results.
          </p>

        </div>

      </div>


      {/* CALIBRATION CONFIGURATION */}

      <div className="v2-calibration-config-grid">

        <article className="v2-calibration-config-card">

          <SlidersHorizontal size={24} />

          <span>Calibration method</span>

          <strong>{calibration.method}</strong>

          <p>
            Probability adjustment technique.
          </p>

        </article>


        <article className="v2-calibration-config-card">

          <Gauge size={24} />

          <span>Temperature parameter</span>

          <strong>

            {formatDecimal(
              calibration.temperature,
              6
            )}

          </strong>

          <p>
            Temperature fitted during calibration.
          </p>

        </article>


        <article className="v2-calibration-config-card">

          <Target size={24} />

          <span>Calibration scope</span>

          <strong>{calibration.scope}</strong>

          <p>
            Evidence conditions used for evaluation.
          </p>

        </article>


        <article className="v2-calibration-config-card">

          <Activity size={24} />

          <span>Live API calibration</span>

          <strong>{calibrationStatus}</strong>

          <p>
            Current status reported by the backend.
          </p>

        </article>

      </div>


      {/* CALIBRATION COMPARISON */}

      <div className="v2-calibration-comparison-header">

        <h3>Before and after calibration</h3>

        <p>
          Compare the probability-quality metrics
          from the offline calibration experiment.
        </p>

      </div>


      {comparison.length > 0 ? (

        <div className="v2-calibration-comparison-grid">

          {comparison.map((metric) => (

            <CalibrationMetricCard
              key={metric.name}
              metric={metric}
            />

          ))}

        </div>

      ) : (

        <div className="v2-reliability-empty">

          <Gauge size={38} />

          <h3>Calibration results unavailable</h3>

          <p>
            The evaluation report does not contain
            sufficient calibration metrics.
          </p>

        </div>

      )}


      {/* HIGH-CONFIDENCE ERRORS */}

      <div className="v2-calibration-error-panel">

        <div className="v2-reliability-section-header">

          <div className="v2-reliability-section-icon">

            <AlertTriangle size={25} />

          </div>

          <div>

            <h2>High-confidence error analysis</h2>

            <p>
              Examine incorrect predictions assigned
              high confidence during the offline
              calibration experiment.
            </p>

          </div>

        </div>


        <div className="v2-calibration-error-grid">

          <article className="v2-calibration-error-card">

            <span>Original high-confidence errors</span>

            <strong>

              {formatNumber(originalErrors)}

            </strong>

          </article>


          <article className="v2-calibration-error-card">

            <span>Calibrated high-confidence errors</span>

            <strong>

              {formatNumber(calibratedErrors)}

            </strong>

          </article>


          <article className="v2-calibration-error-card">

            <span>Change in errors</span>

            <strong>

              {isValidNumber(errorDifference)

                ? `${errorDifference > 0 ? "+" : ""}${formatNumber(errorDifference)}`

                : "N/A"}

            </strong>

          </article>


          <article className="v2-calibration-error-card">

            <span>Relative change</span>

            <strong>

              {isValidNumber(errorIncrease)

                ? `${errorIncrease > 0 ? "+" : ""}${formatDecimal(
                    errorIncrease,
                    2
                  )}%`

                : "N/A"}

            </strong>

          </article>

        </div>


        {/* ERROR COMPARISON BARS */}

        {validErrors && (

          <div className="v2-calibration-error-chart">

            {[

              {
                label: "Before calibration",
                value: originalErrors,
                color: "#f59e0b",
              },

              {
                label: "After calibration",
                value: calibratedErrors,
                color: "#ef4444",
              },

            ].map((item) => (

              <div
                key={item.label}
                className="v2-calibration-bar-group"
              >

                <div className="v2-calibration-bar-heading">

                  <span>{item.label}</span>

                  <strong>

                    {formatNumber(item.value)}

                  </strong>

                </div>

                <div
                  className="v2-calibration-bar-track"
                  style={{
                    height: 14,
                    backgroundColor: "#263449",
                    borderRadius: 8,
                    overflow: "hidden",
                  }}
                >

                  <div
                    style={{
                      width: `${(
                        item.value / maximumErrors
                      ) * 100}%`,
                      height: "100%",
                      backgroundColor: item.color,
                      borderRadius: 8,
                    }}
                  />

                </div>

              </div>

            ))}

          </div>

        )}


        {/* ERROR WARNING */}

        {validErrors && errorDifference > 0 && (

          <div className="v2-calibration-warning">

            <AlertTriangle size={24} />

            <div>

              <strong>

                High-confidence errors increased

              </strong>

              <p>
                Although aggregate calibration
                metrics improved, the calibrated
                model produced more high-confidence
                incorrect predictions.
              </p>

              <p>
                Better aggregate calibration does
                not necessarily establish safer
                individual predictions.
              </p>

            </div>

          </div>

        )}

      </div>


      {/* DEPLOYMENT STATUS */}

      <div className="v2-calibration-deployment">

        <SlidersHorizontal size={25} />

        <div>

          <h3>Calibration deployment status</h3>

          <strong>{calibrationStatus}</strong>

          <p>

            {calibration.calibrationEnabled === false

              ? "Temperature scaling is not enabled in the live prediction API. Predictions use uncalibrated model scores."

              : calibration.calibrationEnabled === true

                ? "The backend reports that probability calibration is enabled."

                : "The current backend calibration status is unavailable."}

          </p>

          <p>
            Offline calibration results are presented
            for research transparency and should not
            be interpreted as clinically validated
            diagnostic probabilities.
          </p>

        </div>

      </div>


      {/* RESEARCH LIMITATIONS */}

      <div className="v2-reliability-information">

        <Info size={22} />

        <div>

          <strong>Understanding calibration</strong>

          <p>
            Temperature scaling adjusts model
            probabilities without retraining
            the underlying classification models.
          </p>

          <p>
            Positive temperature scaling preserves
            the ordering of predicted categories
            while changing their assigned scores.
          </p>

          <p>
            These results were obtained using
            synthetic benchmark records with
            full available evidence.
          </p>

          <p>
            Calibration performance under incomplete
            evidence and real-world clinical
            conditions is not established by
            this experiment.
          </p>

        </div>

      </div>

    </section>

  );

}
