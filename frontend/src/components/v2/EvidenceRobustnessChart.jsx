
import {
  ShieldCheck,
  Database,
  BrainCircuit,
  Layers,
  Target,
  Activity,
  TrendingDown,
  SlidersHorizontal,
  AlertTriangle,
  Info,
  ClipboardCheck,
  Gauge,
} from "lucide-react";

import {
  getReliabilityOverview,
  formatPercentage,
  formatNumber,
  formatDecimal,
} from "../../utils/reliabilityUtils";


/* ========================================
   REUSABLE RELIABILITY METRIC CARD
======================================== */

function ReliabilityMetric({
  icon: Icon,
  label,
  value,
  description,
  tone = "default",
}) {

  return (

    <article
      className={`v2-reliability-metric v2-reliability-metric-${tone}`}
    >

      <div className="v2-reliability-metric-header">

        <div className="v2-reliability-metric-icon">

          <Icon size={23} />

        </div>

        <span className="v2-reliability-metric-label">

          {label}

        </span>

      </div>


      <strong className="v2-reliability-metric-value">

        {value}

      </strong>


      <p className="v2-reliability-metric-description">

        {description}

      </p>

    </article>

  );
}


/* ========================================
   MAIN RELIABILITY OVERVIEW
======================================== */

export default function ReliabilityOverview({
  report,
  thresholds,
  health,
}) {

  const overview = getReliabilityOverview(
    report,
    thresholds,
    health
  );


  /* ========================================
     CALIBRATION STATUS
  ======================================== */

  const calibrationStatus =

    overview.calibrationEnabled === true

      ? "Enabled"

      : overview.calibrationEnabled === false

        ? "Disabled"

        : "Unknown";


  /* ========================================
     THRESHOLD VALIDATION STATUS
  ======================================== */

  const thresholdStatus =

    overview.thresholdsValidated === true

      ? "Validated"

      : overview.thresholdsValidated === false

        ? "Provisional"

        : "Unknown";


  /* ========================================
     METRIC CARD DATA
  ======================================== */

  const metrics = [

    {

      icon: Database,

      label: "Robustness test records",

      value: formatNumber(
        overview.robustnessTestRecords
      ),

      description:
        "Synthetic records used in incomplete-evidence evaluation.",

      tone: "default",

    },

    {

      icon: BrainCircuit,

      label: "Models evaluated",

      value: formatNumber(
        overview.totalModels
      ),

      description:
        "Model configurations compared during robustness testing.",

      tone: "default",

    },

    {

      icon: Layers,

      label: "Evidence levels",

      value: formatNumber(
        overview.evidenceLevels
      ),

      description:
        "Distinct simulated evidence availability levels.",

      tone: "default",

    },

    {

      icon: Target,

      label: "Full-evidence accuracy",

      value: formatPercentage(
        overview.fullEvidenceAccuracy,
        3
      ),

      description:
        "Accuracy on the robustness subset without additional masking.",

      tone: "primary",

    },

    {

      icon: Activity,

      label: "50% evidence accuracy",

      value: formatPercentage(
        overview.halfEvidenceAccuracy,
        3
      ),

      description:
        "Benchmark accuracy at the 50% target evidence level.",

      tone: "default",

    },

    {

      icon: AlertTriangle,

      label:
        overview.lowestEvidenceLevel !== null

          ? `${overview.lowestEvidenceLevel}% evidence accuracy`

          : "Lowest evidence accuracy",

      value: formatPercentage(
        overview.lowestEvidenceAccuracy,
        3
      ),

      description:
        "Accuracy at the lowest evaluated evidence availability level.",

      tone: "danger",

    },

    {

      icon: TrendingDown,

      label: "Accuracy degradation",

      value:
        overview.accuracyDrop !== null

          ? `${formatDecimal(
              overview.accuracyDrop,
              3
            )} pp`

          : "N/A",

      description:
        "Accuracy difference between full and lowest evidence levels.",

      tone: "warning",

    },

    {

      icon: Gauge,

      label: "Calibrated ECE",

      value: formatPercentage(
        overview.calibratedECE,
        4
      ),

      description:
        "Expected calibration error from the offline calibration experiment.",

      tone: "primary",

    },

    {

      icon: ClipboardCheck,

      label: "Minimum active evidence",

      value: formatNumber(
        overview.minimumEvidence
      ),

      description:
        "Minimum active evidence groups required before inference.",

      tone: "default",

    },

    {

      icon: Layers,

      label: "Preferred evidence groups",

      value: formatNumber(
        overview.preferredEvidence
      ),

      description:
        "Preferred evidence quantity under the current provisional policy.",

      tone: "default",

    },

    {

      icon: ShieldCheck,

      label: "Uncertainty checks",

      value: formatNumber(
        overview.totalChecks
      ),

      description:
        "Checks used to determine whether model rankings may be displayed.",

      tone: "default",

    },

    {

      icon: SlidersHorizontal,

      label: "Live calibration",

      value: calibrationStatus,

      description:
        "Current calibration status of the prediction API.",

      tone: "warning",

    },

  ];


  return (

    <section className="v2-reliability-overview">


      {/* =====================================
          SECTION HEADER
      ===================================== */}

      <div className="v2-reliability-section-header">

        <div className="v2-reliability-section-icon">

          <ShieldCheck size={25} />

        </div>

        <div>

          <h2>Reliability overview</h2>

          <p>
            Summary of robustness evaluation,
            calibration experiments and current
            uncertainty controls.
          </p>

        </div>

      </div>


      {/* =====================================
          PRIMARY MODEL SUMMARY
      ===================================== */}

      <div className="v2-reliability-primary-model">

        <div className="v2-reliability-primary-icon">

          <BrainCircuit size={32} />

        </div>


        <div className="v2-reliability-primary-details">

          <span>Primary prediction model</span>

          <h3>

            {overview.primaryModel || "N/A"}

          </h3>

          <p>
            Selected using validation performance
            and evaluated under multiple simulated
            evidence availability conditions.
          </p>

        </div>


        <div className="v2-reliability-primary-status">

          <span>Evaluation type</span>

          <strong>Synthetic benchmark</strong>

        </div>

      </div>


      {/* =====================================
          METRIC CARDS
      ===================================== */}

      <div className="v2-reliability-metrics-grid">

        {metrics.map((metric) => (

          <ReliabilityMetric

            key={metric.label}

            icon={metric.icon}

            label={metric.label}

            value={metric.value}

            description={metric.description}

            tone={metric.tone}

          />

        ))}

      </div>


      {/* =====================================
          CURRENT RELIABILITY CONTROLS
      ===================================== */}

      <div className="v2-panel v2-reliability-controls">

        <div className="v2-reliability-section-header">

          <div className="v2-reliability-section-icon">

            <ShieldCheck size={25} />

          </div>

          <div>

            <h2>Current prediction controls</h2>

            <p>
              Configuration reported by the
              running backend.
            </p>

          </div>

        </div>


        <div className="v2-reliability-controls-grid">


          {/* CALIBRATION CONTROL */}

          <article className="v2-reliability-control-card">

            <SlidersHorizontal size={25} />

            <span>Probability calibration</span>

            <strong>

              {calibrationStatus}

            </strong>

            <p>

              {overview.calibrationEnabled === false

                ? "The prediction API returns uncalibrated model scores."

                : overview.calibrationEnabled === true

                  ? "The backend reports that calibration is enabled."

                  : "Calibration status is currently unavailable."}

            </p>

          </article>


          {/* THRESHOLD VALIDATION */}

          <article className="v2-reliability-control-card">

            <ClipboardCheck size={25} />

            <span>Uncertainty thresholds</span>

            <strong>

              {thresholdStatus}

            </strong>

            <p>

              {overview.thresholdsValidated === false

                ? "The thresholds are provisional research rules and are not clinically validated."

                : overview.thresholdsValidated === true

                  ? "The backend reports validated thresholds. This does not establish clinical validation."

                  : "Threshold validation status is unavailable."}

            </p>

          </article>


          {/* PREDICTION WITHHOLDING */}

          <article className="v2-reliability-control-card">

            <ShieldCheck size={25} />

            <span>Prediction withholding</span>

            <strong>Rule-based</strong>

            <p>
              Disease rankings are withheld when
              the configured evidence or uncertainty
              requirements are not satisfied.
            </p>

          </article>


        </div>

      </div>


      {/* =====================================
          IMPORTANT RESEARCH LIMITATIONS
      ===================================== */}

      <div className="v2-reliability-information">

        <Info size={22} />

        <div>

          <strong>
            Interpreting model reliability
          </strong>

          <p>
            The robustness results describe model
            performance under simulated random
            evidence masking. They do not measure
            the completeness of an individual
            patient's information.
          </p>

          <p>
            Full-evidence robustness accuracy is
            calculated on a smaller test subset
            and may differ from the overall clean
            test accuracy.
          </p>

          <p>
            Calibration improvements and
            uncertainty controls do not establish
            clinical safety or guarantee correct
            predictions.
          </p>

        </div>

      </div>


    </section>

  );
}
