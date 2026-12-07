
import {
  ShieldCheck,
  ShieldAlert,
  CheckCircle,
  XCircle,
  ClipboardList,
  Target,
  BarChart3,
  Users,
  Activity,
  Info,
} from "lucide-react";

import {
  getUncertaintyChecks,
  getAssessmentSummary,
  formatCheckValue,
  formatCheckThreshold,
  clampPercentage,
} from "../../utils/resultUtils";


/* ========================================
   CHECK ICON CONFIGURATION
======================================== */

const CHECK_ICONS = {
  evidence_quantity: ClipboardList,
  top_model_score: Target,
  score_margin: BarChart3,
  model_agreement: Users,
  normalized_entropy: Activity,
};


/* ========================================
   INDIVIDUAL UNCERTAINTY CHECK
======================================== */

function UncertaintyCheck({ check }) {

  const Icon = CHECK_ICONS[check.key] || ShieldCheck;

  return (

    <article
      className={`v2-uncertainty-check ${
        check.passed
          ? "v2-uncertainty-check-passed"
          : "v2-uncertainty-check-failed"
      }`}
    >

      {/* CHECK HEADER */}

      <div className="v2-uncertainty-check-header">

        <div className="v2-uncertainty-check-title">

          <div className="v2-uncertainty-check-icon">
            <Icon size={21} />
          </div>

          <div>

            <h3>{check.label}</h3>

            <p>{check.description}</p>

          </div>

        </div>


        {/* PASS / FAIL STATUS */}

        <span
          className={`v2-check-status ${
            check.passed
              ? "v2-check-status-passed"
              : "v2-check-status-failed"
          }`}
        >

          {check.passed ? (
            <CheckCircle size={15} />
          ) : (
            <XCircle size={15} />
          )}

          {check.passed ? "Passed" : "Not met"}

        </span>

      </div>


      {/* ACTUAL AND REQUIRED VALUES */}

      <div className="v2-uncertainty-values">

        <div className="v2-uncertainty-value">

          <span>Actual value</span>

          <strong>
            {formatCheckValue(
              check.value,
              check
            )}
          </strong>

        </div>

        <div className="v2-uncertainty-value">

          <span>Required threshold</span>

          <strong>
            {formatCheckThreshold(check)}
          </strong>

        </div>

      </div>

    </article>
  );
}


/* ========================================
   UNCERTAINTY ASSESSMENT COMPONENT
======================================== */

export default function UncertaintyAssessment({
  result,
}) {

  if (!result) {
    return null;
  }

  const checks = getUncertaintyChecks(result);

  const summary = getAssessmentSummary(result);

  const assessment =
    result.uncertainty_assessment;


  /* ========================================
     ASSESSMENT NOT AVAILABLE
  ======================================== */

  if (!summary.available) {

    return (

      <section className="v2-panel v2-uncertainty-panel">

        <div className="v2-result-card-header">

          <div className="v2-result-heading">

            <div className="v2-result-heading-icon">
              <ShieldAlert size={26} />
            </div>

            <div>

              <h2>Uncertainty assessment</h2>

              <p>
                Model reliability requirements
              </p>

            </div>

          </div>

        </div>

        <div className="v2-uncertainty-empty">

          <Info size={32} />

          <h3>Assessment unavailable</h3>

          <p>
            {result.inference_performed === false
              ? "Model inference was not performed, so uncertainty checks are unavailable."
              : "The API response does not contain detailed uncertainty checks."}
          </p>

        </div>

      </section>

    );
  }


  /* ========================================
     ASSESSMENT SUMMARY
  ======================================== */

  const allPassed = summary.allPassed;

  const StatusIcon = allPassed
    ? ShieldCheck
    : ShieldAlert;

  const failedChecks = summary.failedChecks;

  const assessmentPercentage = clampPercentage(
    summary.percentage
  );


  return (

    <section className="v2-panel v2-uncertainty-panel">

      {/* SECTION HEADER */}

      <div className="v2-result-card-header">

        <div className="v2-result-heading">

          <div className="v2-result-heading-icon">

            <ShieldCheck size={26} />

          </div>

          <div>

            <h2>Uncertainty assessment</h2>

            <p>
              Evaluation of the model's
              provisional prediction requirements.
            </p>

          </div>

        </div>

      </div>


      {/* OVERALL ASSESSMENT */}

      <div
        className={`v2-uncertainty-overview ${
          allPassed
            ? "v2-uncertainty-overview-passed"
            : "v2-uncertainty-overview-failed"
        }`}
      >

        <div className="v2-uncertainty-overview-header">

          <div className="v2-uncertainty-overview-icon">

            <StatusIcon size={30} />

          </div>

          <div className="v2-uncertainty-overview-details">

            <span>Assessment status</span>

            <h3>
              {allPassed
                ? "All checks passed"
                : "Requirements not satisfied"}
            </h3>

          </div>

          <div className="v2-uncertainty-overview-count">

            <strong>
              {summary.passed} / {summary.total}
            </strong>

            <span>Checks passed</span>

          </div>

        </div>


        {/* ASSESSMENT PROGRESS */}

        <div
          className="v2-uncertainty-progress-track"
          role="progressbar"
          aria-label="Uncertainty checks passed"
          aria-valuemin={0}
          aria-valuemax={summary.total}
          aria-valuenow={summary.passed}
        >

          <div
            className={`v2-uncertainty-progress-fill ${
              allPassed
                ? "v2-uncertainty-fill-success"
                : "v2-uncertainty-fill-warning"
            }`}
            style={{
              width: `${assessmentPercentage}%`,
            }}
          />

        </div>

        <p className="v2-uncertainty-overview-message">

          {allPassed
            ? "All five provisional uncertainty requirements have been satisfied."
            : "One or more provisional uncertainty requirements were not satisfied."}

        </p>

      </div>


      {/* INDIVIDUAL UNCERTAINTY CHECKS */}

      <div className="v2-uncertainty-check-list">

        {checks.map((check) => (

          <UncertaintyCheck
            key={check.key}
            check={check}
          />

        ))}

      </div>


      {/* FAILED CHECK SUMMARY */}

      {failedChecks.length > 0 && (

        <div className="v2-uncertainty-failure-summary">

          <div className="v2-uncertainty-failure-heading">

            <ShieldAlert size={21} />

            <h3>Requirements not met</h3>

          </div>

          <ul>

            {failedChecks.map((check) => (

              <li key={check.key}>

                <strong>{check.label}</strong>

                <span>
                  {" — "}
                  {formatCheckValue(
                    check.value,
                    check
                  )}
                  {"; required "}
                  {formatCheckThreshold(check)}
                </span>

              </li>

            ))}

          </ul>

          <p>
            The backend determines whether
            disease rankings may be displayed.
          </p>

        </div>

      )}


      {/* VALIDATION STATUS */}

      <div className="v2-result-information">

        <Info size={19} />

        <div>

          <strong>
            {assessment?.thresholds_validated === true
              ? "Threshold validation reported"
              : "Provisional uncertainty thresholds"}
          </strong>

          <p>
            These checks measure model behaviour
            and consistency. Passing every check
            does not guarantee a correct prediction
            or establish clinical reliability.
          </p>

        </div>

      </div>

    </section>

  );
}
