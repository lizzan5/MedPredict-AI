
import {
  ShieldCheck,
  Layers,
  Target,
  TrendingUp,
  Users,
  Activity,
  AlertTriangle,
  Info,
  ClipboardCheck,
  CheckCircle,
} from "lucide-react";

import {
  getThresholdData,
  getThresholdSummary,
  formatThreshold,
  formatNumber,
} from "../../utils/reliabilityUtils";


/* ========================================
   THRESHOLD CONFIGURATION
======================================== */

const THRESHOLD_CONFIG = {

  evidence_quantity: {

    icon: Layers,

    title: "Evidence quantity",

    explanation:
      "Checks whether enough active evidence groups have been provided before model inference.",

    failure:
      "Prediction is withheld when the minimum evidence requirement is not satisfied.",

  },

  top_model_score: {

    icon: Target,

    title: "Top model score",

    explanation:
      "Checks whether the highest-ranked disease category has a sufficiently high model score.",

    failure:
      "Rankings are withheld when the highest model score is below the configured threshold.",

  },

  score_margin: {

    icon: TrendingUp,

    title: "Score margin",

    explanation:
      "Measures the difference between the highest and second-highest model scores.",

    failure:
      "A small margin indicates that the model has difficulty distinguishing its leading categories.",

  },

  model_agreement: {

    icon: Users,

    title: "Model agreement",

    explanation:
      "Measures how many component models agree with the ensemble's highest-ranked category.",

    failure:
      "Rankings are withheld when agreement between component models is insufficient.",

  },

  normalized_entropy: {

    icon: Activity,

    title: "Normalized entropy",

    explanation:
      "Measures how concentrated or dispersed the predicted probability distribution is.",

    failure:
      "Rankings are withheld when normalized entropy exceeds the configured maximum.",

  },

};


/* ========================================
   INDIVIDUAL THRESHOLD CARD
======================================== */

function ThresholdCard({
  threshold,
  index,
}) {

  const config =
    THRESHOLD_CONFIG[threshold.id];

  const Icon =
    config?.icon || ShieldCheck;


  return (

    <article className="v2-threshold-card">

      <div className="v2-threshold-card-header">

        <div className="v2-threshold-card-icon">

          <Icon size={25} />

        </div>

        <span className="v2-threshold-number">

          Check {String(index + 1).padStart(2, "0")}

        </span>

      </div>


      <h3>

        {config?.title || threshold.label}

      </h3>


      <div className="v2-threshold-value">

        {formatThreshold(threshold)}

      </div>


      <span className="v2-threshold-value-label">

        Configured requirement

      </span>


      <p className="v2-threshold-description">

        {config?.explanation ||
          threshold.description}

      </p>


      <div className="v2-threshold-failure">

        <AlertTriangle size={18} />

        <div>

          <strong>When the check fails</strong>

          <p>

            {config?.failure ||
              "The prediction requirements are not satisfied."}

          </p>

        </div>

      </div>

    </article>

  );

}


/* ========================================
   MAIN UNCERTAINTY COMPONENT
======================================== */

export default function UncertaintyThresholds({
  thresholds,
}) {

  const thresholdData =
    getThresholdData(thresholds);

  const summary =
    getThresholdSummary(thresholds);


  const validationStatus =

    summary.validated === true

      ? "Validated"

      : summary.validated === false

        ? "Provisional"

        : "Unknown";


  return (

    <section className="v2-panel v2-uncertainty-thresholds">


      {/* =====================================
          SECTION HEADER
      ===================================== */}

      <div className="v2-reliability-section-header">

        <div className="v2-reliability-section-icon">

          <ShieldCheck size={25} />

        </div>

        <div>

          <h2>Uncertainty threshold analysis</h2>

          <p>
            Explore the configured requirements
            used to determine whether disease
            rankings may be displayed.
          </p>

        </div>

      </div>


      {/* =====================================
          THRESHOLD SUMMARY
      ===================================== */}

      <div className="v2-threshold-summary-grid">

        <article className="v2-threshold-summary-card">

          <ClipboardCheck size={24} />

          <span>Configured checks</span>

          <strong>

            {formatNumber(summary.totalChecks)}

          </strong>

          <p>
            Evidence and uncertainty requirements.
          </p>

        </article>


        <article className="v2-threshold-summary-card">

          <Layers size={24} />

          <span>Minimum active evidence</span>

          <strong>

            {formatNumber(summary.minimumEvidence)}

          </strong>

          <p>
            Required before model inference.
          </p>

        </article>


        <article className="v2-threshold-summary-card">

          <Target size={24} />

          <span>Preferred active evidence</span>

          <strong>

            {formatNumber(summary.preferredEvidence)}

          </strong>

          <p>
            Preferred quantity, not a guarantee
            of sufficient information.
          </p>

        </article>


        <article className="v2-threshold-summary-card">

          <AlertTriangle size={24} />

          <span>Validation status</span>

          <strong>{validationStatus}</strong>

          <p>
            Current threshold validation status
            reported by the backend.
          </p>

        </article>

      </div>


      {/* =====================================
          THRESHOLD CARDS
      ===================================== */}

      {thresholdData.length > 0 ? (

        <div className="v2-threshold-cards-grid">

          {thresholdData.map((threshold, index) => (

            <ThresholdCard

              key={threshold.id}

              threshold={threshold}

              index={index}

            />

          ))}

        </div>

      ) : (

        <div className="v2-reliability-empty">

          <ShieldCheck size={38} />

          <h3>Threshold configuration unavailable</h3>

          <p>
            The current uncertainty requirements
            could not be retrieved.
          </p>

        </div>

      )}


      {/* =====================================
          DECISION POLICY
      ===================================== */}

      <div className="v2-threshold-policy">

        <div className="v2-reliability-section-header">

          <div className="v2-reliability-section-icon">

            <ClipboardCheck size={25} />

          </div>

          <div>

            <h2>Prediction decision policy</h2>

            <p>
              How the configured requirements
              affect prediction visibility.
            </p>

          </div>

        </div>


        <div className="v2-threshold-policy-grid">

          <article className="v2-threshold-policy-card">

            <Layers size={27} />

            <h3>Insufficient evidence</h3>

            <p>
              The minimum active evidence
              requirement is not satisfied.
            </p>

            <strong>Inference not performed</strong>

            <span>
              Disease rankings are not displayed.
            </span>

          </article>


          <article className="v2-threshold-policy-card">

            <AlertTriangle size={27} />

            <h3>Uncertain prediction</h3>

            <p>
              Inference is performed, but one
              or more uncertainty requirements
              are not satisfied.
            </p>

            <strong>Prediction withheld</strong>

            <span>
              Disease rankings remain hidden.
            </span>

          </article>


          <article className="v2-threshold-policy-card">

            <CheckCircle size={27} />

            <h3>Thresholds met</h3>

            <p>
              All configured evidence and
              uncertainty requirements are met.
            </p>

            <strong>Rankings may be displayed</strong>

            <span>
              Educational model output only.
            </span>

          </article>

        </div>

      </div>


      {/* =====================================
          THRESHOLD VALIDATION NOTICE
      ===================================== */}

      <div className="v2-threshold-warning">

        <AlertTriangle size={25} />

        <div>

          <strong>
            Research-based uncertainty controls
          </strong>

          <p>
            The configured requirements are
            designed to reduce the display of
            uncertain model predictions.
          </p>

          {summary.validated === false && (

            <p>
              These thresholds remain provisional
              and have not been clinically validated.
            </p>

          )}

          <p>
            Passing every requirement does not
            guarantee that the highest-ranked
            disease category is correct.
          </p>

        </div>

      </div>


      {/* =====================================
          ADDITIONAL INFORMATION
      ===================================== */}

      <div className="v2-reliability-information">

        <Info size={22} />

        <div>

          <strong>Understanding uncertainty</strong>

          <p>
            Model scores represent the output
            of the machine learning ensemble,
            not clinically validated diagnostic
            probabilities.
          </p>

          <p>
            Model agreement does not establish
            correctness because component models
            can share similar errors.
          </p>

          <p>
            Evidence quantity does not establish
            evidence quality or completeness.
          </p>

          <p>
            Uncertainty controls are not a
            substitute for medical evaluation.
          </p>

        </div>

      </div>

    </section>

  );

}
