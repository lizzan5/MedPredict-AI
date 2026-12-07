
import {
  ShieldCheck,
  AlertTriangle,
  AlertCircle,
  Info,
  CheckCircle,
} from "lucide-react";

import {
  getEvidenceCounts,
} from "../../utils/evidenceUtils";

export default function EvidenceAssessment({
  selected = {},
  thresholds = {},
}) {
  const counts = getEvidenceCounts(selected);

  const minimum =
    thresholds.minimum_active_evidence ?? 3;

  const preferred =
    thresholds.preferred_active_evidence ?? 5;

  const active = counts.active;

  const minimumRemaining = Math.max(
    minimum - active,
    0
  );

  const preferredRemaining = Math.max(
    preferred - active,
    0
  );

  const progress = Math.min(
    (active / preferred) * 100,
    100
  );

  /* DETERMINE EVIDENCE STATUS */

  let status;
  let title;
  let message;
  let StatusIcon;

  if (active < minimum) {
    status = "insufficient";
    title = "Insufficient evidence";
    StatusIcon = AlertCircle;

    message = `At least ${minimumRemaining} more relevant active evidence group(s) are required before inference.`;

  } else if (active < preferred) {
    status = "limited";
    title = "Limited evidence";
    StatusIcon = AlertTriangle;

    message = `The minimum requirement is met. The preferred quantity is ${preferred} active evidence groups. Provide additional evidence only if it is relevant.`;

  } else {
    status = "sufficient";
    title = "Preferred quantity reached";
    StatusIcon = CheckCircle;

    message =
      "The preferred evidence quantity has been reached. Prediction uncertainty will still be evaluated by the backend.";
  }

  return (
    <section className="v2-panel v2-assessment-panel">

      {/* SECTION HEADING */}

      <div className="v2-section-heading">
        <ShieldCheck size={23} />

        <div>
          <h2>Evidence assessment</h2>

          <p>
            Preliminary evidence quantity check
          </p>
        </div>
      </div>

      {/* EVIDENCE PROGRESS */}

      <div className="v2-assessment-progress">

        <div className="v2-assessment-progress-header">
          <span>Active evidence groups</span>

          <strong>
            {active} / {preferred}
          </strong>
        </div>

        <div
          className="v2-assessment-track"
          role="progressbar"
          aria-label="Preferred evidence quantity"
          aria-valuemin={0}
          aria-valuemax={preferred}
          aria-valuenow={Math.min(active, preferred)}
        >
          <div
            className={`v2-assessment-fill v2-fill-${status}`}
            style={{
              width: `${progress}%`,
            }}
          />

          <div
            className="v2-minimum-marker"
            style={{
              left: `${Math.min(
                (minimum / preferred) * 100,
                100
              )}%`,
            }}
          />
        </div>

        <div className="v2-assessment-scale">
          <span>0</span>
          <span>Minimum: {minimum}</span>
          <span>Preferred: {preferred}</span>
        </div>

      </div>

      {/* STATUS MESSAGE */}

      <div
        className={`v2-assessment-status v2-status-${status}`}
        role="status"
      >
        <StatusIcon size={22} />

        <div>
          <h3>{title}</h3>

          <p>{message}</p>
        </div>
      </div>

      {/* REQUIREMENT CHECKLIST */}

      <div className="v2-assessment-checklist">

        <div className="v2-assessment-check">

          {active >= minimum ? (
            <CheckCircle
              size={18}
              className="v2-check-passed"
            />
          ) : (
            <AlertCircle
              size={18}
              className="v2-check-pending"
            />
          )}

          <div>
            <strong>
              Minimum evidence requirement
            </strong>

            <span>
              {active >= minimum
                ? "Requirement met"
                : `${minimumRemaining} more active group(s) required`}
            </span>
          </div>

        </div>

        <div className="v2-assessment-check">

          {active >= preferred ? (
            <CheckCircle
              size={18}
              className="v2-check-passed"
            />
          ) : (
            <AlertTriangle
              size={18}
              className="v2-check-pending"
            />
          )}

          <div>
            <strong>
              Preferred evidence quantity
            </strong>

            <span>
              {active >= preferred
                ? "Preferred quantity reached"
                : `${preferredRemaining} additional group(s) to preferred quantity`}
            </span>
          </div>

        </div>

      </div>

      {/* RESEARCH LIMITATION */}

      <div className="v2-information-notice">
        <Info size={18} />

        <p>
          Evidence quantity does not guarantee
          prediction accuracy. These thresholds
          are provisional research safeguards
          and have not been clinically validated.
          Do not add inaccurate or irrelevant
          answers to satisfy the thresholds.
        </p>
      </div>

    </section>
  );
}
