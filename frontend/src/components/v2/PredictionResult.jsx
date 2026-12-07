
import {
  BrainCircuit,
  ShieldCheck,
  ShieldAlert,
  ClipboardList,
  Info,
  FlaskConical,
} from "lucide-react";

import PredictionSummary from "./PredictionSummary";
import DiseaseRanking from "./DiseaseRanking";
import ModelAgreement from "./ModelAgreement";
import UncertaintyAssessment from "./UncertaintyAssessment";
import WithheldResult from "./WithheldResult";

import {
  canDisplayPredictions,
  getResultStatus,
  getTopPredictions,
} from "../../utils/resultUtils";

import "../../styles/results.css";


/* ========================================
   MAIN PREDICTION RESULT COMPONENT
======================================== */

export default function PredictionResult({
  result,
}) {

  if (!result) {
    return null;
  }


  /* ========================================
     RESULT CONFIGURATION
  ======================================== */

  const displayPredictions =
    canDisplayPredictions(result) &&
    getTopPredictions(result).length > 0;

  const status = getResultStatus(result.status);

  const insufficient =
    result.status === "insufficient_evidence";

  const inconsistentResult =
    result.status === "thresholds_met" &&
    !displayPredictions;

  const StatusIcon = displayPredictions
    ? ShieldCheck
    : insufficient
      ? ClipboardList
      : ShieldAlert;

  const statusLabel = inconsistentResult
    ? "Unavailable"
    : status.label;

  const hasAssessment =
    result.uncertainty_assessment != null;

  // Fail closed if the response is incomplete.

  const safeResult = inconsistentResult
    ? {
        ...result,
        display_predictions: false,
        prediction: null,
        top_predictions: [],
      }
    : result;


  return (

    <section
      className="v2-results-dashboard"
      id="prediction-results"
      aria-labelledby="prediction-results-title"
    >

      {/* ========================================
          RESULT DASHBOARD HEADER
      ======================================== */}

      <div className="v2-results-page-header">

        <div className="v2-results-page-heading">

          <div className="v2-results-page-icon">

            <BrainCircuit size={30} />

          </div>

          <div>

            <span className="v2-results-eyebrow">

              ENSEMBLE ANALYSIS

            </span>

            <h2 id="prediction-results-title">
              Prediction results
            </h2>

            <p>
              Detailed model output and
              uncertainty assessment.
            </p>

          </div>

        </div>


        {/* RESULT STATUS */}

        <div
          className={`v2-results-header-status ${
            displayPredictions
              ? "v2-results-header-success"
              : "v2-results-header-warning"
          }`}
          role="status"
        >

          <StatusIcon size={19} />

          <span>{statusLabel}</span>

        </div>

      </div>


      {/* ========================================
          ACCEPTED PREDICTION LAYOUT
      ======================================== */}

      {displayPredictions ? (

        <>

          {/* PRIMARY PREDICTION SUMMARY */}

          <PredictionSummary
            result={safeResult}
          />


          {/* RANKING AND AGREEMENT */}

          <div className="v2-results-two-column">

            <DiseaseRanking
              result={safeResult}
            />

            <ModelAgreement
              result={safeResult}
            />

          </div>


          {/* UNCERTAINTY ASSESSMENT */}

          <UncertaintyAssessment
            result={safeResult}
          />

        </>

      ) : (

        /* ========================================
           WITHHELD PREDICTION LAYOUT
        ======================================== */

        <div
          className={`v2-results-withheld-layout ${
            !hasAssessment
              ? "v2-results-withheld-single"
              : ""
          }`}
        >

          <WithheldResult
            result={safeResult}
          />

          {hasAssessment && (

            <UncertaintyAssessment
              result={safeResult}
            />

          )}

        </div>

      )}


      {/* ========================================
          RESEARCH INFORMATION
      ======================================== */}

      <section className="v2-panel v2-result-research">

        <div className="v2-result-research-heading">

          <div className="v2-result-research-icon">

            <FlaskConical size={24} />

          </div>

          <div>

            <h3>Research model information</h3>

            <p>
              MedPredict AI V2 educational
              research prototype
            </p>

          </div>

        </div>


        <div className="v2-result-research-grid">

          <div className="v2-result-research-item">

            <span>Prediction engine</span>

            <strong>
              {result.model || "N/A"}
            </strong>

          </div>


          <div className="v2-result-research-item">

            <span>Model version</span>

            <strong>
              {result.model_version || "N/A"}
            </strong>

          </div>


          <div className="v2-result-research-item">

            <span>Training dataset</span>

            <strong>DDXPlus</strong>

          </div>


          <div className="v2-result-research-item">

            <span>Dataset type</span>

            <strong>
              Simulated patient records
            </strong>

          </div>


          <div className="v2-result-research-item">

            <span>Score calibration</span>

            <strong>

              {result.calibrated === true
                ? "Enabled"
                : result.calibrated === false
                  ? "Disabled"
                  : "N/A"}

            </strong>

          </div>


          <div className="v2-result-research-item">

            <span>Threshold validation</span>

            <strong>

              {result.uncertainty_assessment
                ?.thresholds_validated === true
                ? "Validation reported"
                : "Provisional"}

            </strong>

          </div>

        </div>

      </section>


      {/* ========================================
          BACKEND WARNING
      ======================================== */}

      {result.warning && (

        <div className="v2-result-warning">

          <ShieldAlert size={22} />

          <div>

            <h3>Model limitations</h3>

            <p>{result.warning}</p>

          </div>

        </div>

      )}


      {/* ========================================
          MEDICAL DISCLAIMER
      ======================================== */}

      <div className="v2-result-disclaimer">

        <Info size={22} />

        <div>

          <h3>Important medical disclaimer</h3>

          <p>

            {result.disclaimer ||
              "This application is an educational research prototype trained on simulated patient data. It is not intended for medical diagnosis, treatment decisions or clinical use."}

          </p>

        </div>

      </div>


      {/* ========================================
          RESULT FOOTER
      ======================================== */}

      <div className="v2-results-footer">

        <BrainCircuit size={16} />

        <span>
          MedPredict AI V2 · Ensemble
          Prediction System
        </span>

      </div>

    </section>

  );
}
