
import {
  ShieldAlert,
  ClipboardList,
  AlertCircle,
  Info,
  BrainCircuit,
  ArrowUpCircle,
  CheckCircle,
} from "lucide-react";

import {
  canDisplayPredictions,
  getResultStatus,
  getEvidenceSummary,
  getWithheldReasons,
  getAssessmentSummary,
  formatInferenceTime,
} from "../../utils/resultUtils";


/* ========================================
   WITHHELD RESULT COMPONENT
======================================== */

export default function WithheldResult({
  result,
}) {

  if (!result || canDisplayPredictions(result)) {
    return null;
  }

  const status = getResultStatus(result.status);

  const evidence = getEvidenceSummary(result);

  const assessment = getAssessmentSummary(result);

  const reasons = getWithheldReasons(result);

  const insufficient =
    result.status === "insufficient_evidence";

  const uncertain =
    result.status === "uncertain";

  const StatusIcon = insufficient
    ? ClipboardList
    : uncertain
      ? ShieldAlert
      : AlertCircle;

  const title =
    result.status === "thresholds_met"
      ? "Analysis unavailable"
      : status.title;

  const statusLabel =
    result.status === "thresholds_met"
      ? "Unavailable"
      : status.label;


  return (

    <section className="v2-panel v2-withheld-result">

      {/* RESULT HEADER */}

      <div className="v2-result-card-header">

        <div className="v2-result-heading">

          <div className="v2-withheld-heading-icon">

            <StatusIcon size={28} />

          </div>

          <div>

            <h2>{title}</h2>

            <p>
              {result.model || "Five-Model Ensemble"}
            </p>

          </div>

        </div>

        <span className="v2-result-status-badge v2-result-status-warning">

          <ShieldAlert size={15} />

          {statusLabel}

        </span>

      </div>


      {/* MAIN WITHHELD MESSAGE */}

      <div className="v2-withheld-message">

        <div className="v2-withheld-message-icon">

          <StatusIcon size={44} />

        </div>

        <h3>

          {insufficient
            ? "More evidence is required"
            : uncertain
              ? "Disease rankings withheld"
              : "Result unavailable"}

        </h3>

        <p>

          {insufficient
            ? "The minimum active evidence requirement has not been satisfied."
            : uncertain
              ? "The ensemble completed its analysis, but the result did not satisfy all provisional uncertainty requirements."
              : "The response does not contain a complete, permitted prediction result."}

        </p>

      </div>


      {/* ANALYSIS METRICS */}

      <div className="v2-withheld-metrics">

        <article className="v2-withheld-metric">

          <ClipboardList size={22} />

          <span>Active evidence</span>

          <strong>
            {evidence?.active ?? "N/A"}
          </strong>

        </article>


        <article className="v2-withheld-metric">

          <BrainCircuit size={22} />

          <span>Model inference</span>

          <strong>

            {result.inference_performed === true
              ? "Completed"
              : result.inference_performed === false
                ? "Not performed"
                : "N/A"}

          </strong>

        </article>


        <article className="v2-withheld-metric">

          <ShieldAlert size={22} />

          <span>Checks passed</span>

          <strong>

            {assessment.available
              ? `${assessment.passed} / ${assessment.total}`
              : "N/A"}

          </strong>

        </article>


        <article className="v2-withheld-metric">

          <CheckCircle size={22} />

          <span>Inference time</span>

          <strong>

            {formatInferenceTime(
              result.inference_time_ms
            )}

          </strong>

        </article>

      </div>


      {/* REASONS FOR WITHHOLDING */}

      {reasons.length > 0 && (

        <div className="v2-withheld-reasons">

          <div className="v2-withheld-section-heading">

            <AlertCircle size={21} />

            <h3>Why was the result withheld?</h3>

          </div>

          <ul>

            {[...new Set(reasons)].map(
              (reason, index) => (

                <li key={index}>
                  {reason}
                </li>

              )
            )}

          </ul>

        </div>

      )}


      {/* EVIDENCE REQUIREMENTS */}

      {evidence && (

        <div className="v2-withheld-evidence">

          <div className="v2-withheld-section-heading">

            <ClipboardList size={21} />

            <h3>Evidence assessment</h3>

          </div>

          <div className="v2-withheld-evidence-grid">

            <div>

              <span>Answered evidence</span>

              <strong>{evidence.answered}</strong>

            </div>

            <div>

              <span>Active evidence</span>

              <strong>{evidence.active}</strong>

            </div>

            <div>

              <span>Negative answers</span>

              <strong>{evidence.negative}</strong>

            </div>

          </div>


          {evidence.minimumAdditional > 0 && (

            <p className="v2-withheld-additional">

              Additional active evidence groups
              required to reach the minimum:{" "}

              <strong>
                {evidence.minimumAdditional}
              </strong>

            </p>

          )}


          {evidence.preferredAdditional > 0 && (

            <p className="v2-withheld-additional">

              Additional groups to reach the
              preferred quantity:{" "}

              <strong>
                {evidence.preferredAdditional}
              </strong>

            </p>

          )}

        </div>

      )}


      {/* NEXT STEPS */}

      <div className="v2-withheld-guidance">

        <div className="v2-withheld-section-heading">

          <ArrowUpCircle size={21} />

          <h3>What can you do next?</h3>

        </div>

        <ul>

          <li>
            Review the selected evidence for
            accuracy.
          </li>

          <li>
            Add relevant evidence only when
            that information is genuinely available.
          </li>

          <li>
            Review the uncertainty assessment
            to understand which requirements
            were not satisfied.
          </li>

          <li>
            Run the analysis again if the input
            information has changed.
          </li>

        </ul>

        <p>
          Do not select inaccurate or unrelated
          evidence simply to obtain a prediction.
          Additional evidence does not guarantee
          that the requirements will be satisfied.
        </p>

      </div>


      {/* RESEARCH LIMITATION */}

      <div className="v2-result-information">

        <Info size={19} />

        <div>

          <strong>
            Withheld does not mean disease-free
          </strong>

          <p>
            A withheld result does not confirm
            or rule out any medical condition.
            This educational research prototype
            is not a medical diagnostic tool.
            Consult a qualified healthcare
            professional for medical concerns.
          </p>

        </div>

      </div>

    </section>

  );
}
