
import { useState } from "react";

import {
  BrainCircuit,
  Stethoscope,
  RotateCcw,
  LoaderCircle,
  AlertCircle,
  ShieldCheck,
  Info,
} from "lucide-react";

/* COMPONENTS */
import PredictionResult from "../components/v2/PredictionResult";
import PatientInformation from "../components/v2/PatientInformation";
import EvidenceSelector from "../components/v2/EvidenceSelector";
import SelectedEvidence from "../components/v2/SelectedEvidence";
import EvidenceAssessment from "../components/v2/EvidenceAssessment";
import LoadingState from "../components/v2/LoadingState";
import ErrorState from "../components/v2/ErrorState";

/* API AND HOOKS */

import useApi from "../hooks/useApi";

import {
  getEvidences,
  getThresholds,
  predictDisease,
  getApiError,
} from "../services/apiV2";

/* UTILITIES */

import {
  getEvidenceCounts,
  prepareEvidencePayload,
  validatePatientInformation,
  isEvidenceAnswered,
} from "../utils/evidenceUtils";

/* STYLES */

import "../styles/prediction.css";

export default function PredictionV2() {

  /* ========================================
     PATIENT STATE
  ======================================== */

  const [age, setAge] = useState("");
  const [sex, setSex] = useState("");

  /* ========================================
     EVIDENCE STATE
  ======================================== */

  const [selected, setSelected] = useState({});

  /* ========================================
     PREDICTION STATE
  ======================================== */

  const [predicting, setPredicting] =
    useState(false);

  const [result, setResult] = useState(null);

  const [predictionError, setPredictionError] =
    useState("");

  const [validationErrors, setValidationErrors] =
    useState({});

  /* ========================================
     FETCH EVIDENCE CATALOG
  ======================================== */

  const {
    data: evidenceData,
    loading: evidenceLoading,
    error: evidenceError,
    refetch: refetchEvidence,
  } = useApi(getEvidences);

  /* ========================================
     FETCH THRESHOLDS
  ======================================== */

  const {
    data: thresholdData,
    loading: thresholdLoading,
    error: thresholdError,
    refetch: refetchThresholds,
  } = useApi(getThresholds);

  const evidences = evidenceData?.evidences || [];

  const thresholds = thresholdData || {};

  const counts = getEvidenceCounts(selected);

  const minimumEvidence =
    thresholds.minimum_active_evidence ?? 3;

  const patientValidation =
    validatePatientInformation(age, sex);

  const canPredict =
    patientValidation.valid &&
    counts.active >= minimumEvidence &&
    !predicting &&
    !evidenceLoading &&
    !thresholdLoading &&
    !evidenceError &&
    !thresholdError;

  /* ========================================
     CLEAR OLD PREDICTION
  ======================================== */

  function clearPrediction() {
    setResult(null);
    setPredictionError("");
  }

  /* ========================================
     UPDATE PATIENT INFORMATION
  ======================================== */

  function handleAgeChange(value) {
    setAge(value);

    setValidationErrors((previous) => ({
      ...previous,
      age: undefined,
    }));

    clearPrediction();
  }

  function handleSexChange(value) {
    setSex(value);

    setValidationErrors((previous) => ({
      ...previous,
      sex: undefined,
    }));

    clearPrediction();
  }

  /* ========================================
     UPDATE EVIDENCE
  ======================================== */

  function handleEvidenceChange(id, value) {
    setSelected((previous) => {
      const updated = { ...previous };

      if (!isEvidenceAnswered(value)) {
        delete updated[id];
      } else {
        updated[id] = value;
      }

      return updated;
    });

    clearPrediction();
  }

  /* ========================================
     REMOVE INDIVIDUAL EVIDENCE
  ======================================== */

  function handleRemoveEvidence(id) {
    setSelected((previous) => {
      const updated = { ...previous };

      delete updated[id];

      return updated;
    });

    clearPrediction();
  }

  /* ========================================
     CLEAR ALL EVIDENCE
  ======================================== */

  function handleClearEvidence() {
    setSelected({});
    clearPrediction();
  }

  /* ========================================
     RESET COMPLETE FORM
  ======================================== */

  function handleReset() {
    const confirmed = window.confirm(
      "Reset patient information and all selected evidence?"
    );

    if (!confirmed) {
      return;
    }

    setAge("");
    setSex("");
    setSelected({});
    setResult(null);
    setPredictionError("");
    setValidationErrors({});
  }

  /* ========================================
     VALIDATE AND RUN PREDICTION
  ======================================== */

  async function handlePrediction(event) {
    event.preventDefault();

    if (predicting) {
      return;
    }

    setPredictionError("");
    setResult(null);

    const validation =
      validatePatientInformation(age, sex);

    setValidationErrors(validation.errors);

    if (!validation.valid) {
      setPredictionError(
        "Please enter valid patient information."
      );

      return;
    }

    if (counts.active < minimumEvidence) {
      setPredictionError(
        `At least ${minimumEvidence} active evidence groups are required.`
      );

      return;
    }

    if (!canPredict) {
      return;
    }

    /* PREPARE API PAYLOAD */

    const payload = {
      age: Number(age),
      sex,
      evidences: prepareEvidencePayload(selected),
      top_k: 5,
    };

    try {
      setPredicting(true);

      const response = await predictDisease(
        payload
      );

      setResult(response);

    } catch (error) {
      setPredictionError(
        getApiError(error)
      );

    } finally {
      setPredicting(false);
    }
  }

  /* ========================================
     LOADING STATE
  ======================================== */

  if (evidenceLoading || thresholdLoading) {
    return (
      <LoadingState
        message="Loading prediction system..."
      />
    );
  }

  /* ========================================
     ERROR STATE
  ======================================== */

  if (evidenceError || thresholdError) {
    return (
      <ErrorState
        message={
          evidenceError ||
          thresholdError
        }
        onRetry={() => {
          refetchEvidence();
          refetchThresholds();
        }}
      />
    );
  }

  /* ========================================
     MAIN PAGE
  ======================================== */

  return (
    <div className="v2-prediction-page">

      {/* PAGE HEADER */}

      <div className="v2-prediction-hero">

        <div className="v2-prediction-hero-content">

          <span className="v2-eyebrow">
            <Stethoscope size={16} />
            AI-POWERED RESEARCH SYSTEM
          </span>

          <h1>Disease prediction</h1>

          <p>
            Explore disease classification using
            our five-model machine learning ensemble,
            structured evidence and uncertainty
            assessment.
          </p>

        </div>

        <div className="v2-prediction-hero-icon">
          <BrainCircuit size={70} />
        </div>

      </div>

      {/* RESEARCH NOTICE */}

      <div className="v2-information-notice">

        <Info size={20} />

        <p>
          This system is an educational research
          prototype trained on simulated DDXPlus
          data. It is not a medical diagnostic tool
          and must not replace professional
          medical advice.
        </p>

      </div>

      {/* PREDICTION FORM */}

      <form
        className="v2-prediction-form"
        onSubmit={handlePrediction}
        noValidate
      >

        {/* TWO-COLUMN LAYOUT */}

        <div className="v2-prediction-grid">

          {/* LEFT COLUMN */}

          <div className="v2-prediction-main">

            <PatientInformation
              age={age}
              sex={sex}
              onAgeChange={handleAgeChange}
              onSexChange={handleSexChange}
              errors={validationErrors}
              disabled={predicting}
            />

            <EvidenceSelector
              evidences={evidences}
              selected={selected}
              onEvidenceChange={
                handleEvidenceChange
              }
              disabled={predicting}
            />

          </div>

          {/* RIGHT COLUMN */}

          <div className="v2-prediction-side">

            <SelectedEvidence
              evidences={evidences}
              selected={selected}
              onRemove={handleRemoveEvidence}
              onClearAll={handleClearEvidence}
              disabled={predicting}
            />

            <EvidenceAssessment
              selected={selected}
              thresholds={thresholds}
            />

            {/* ANALYSIS ACTIONS */}

            <section className="v2-panel v2-prediction-actions">

              <div className="v2-section-heading">

                <BrainCircuit size={23} />

                <div>
                  <h2>Run analysis</h2>

                  <p>
                    Five-model ensemble inference
                  </p>
                </div>

              </div>

              {/* VALIDATION MESSAGE */}

              {!patientValidation.valid && (
                <p className="v2-field-hint">
                  Enter age and sex to continue.
                </p>
              )}

              {counts.active < minimumEvidence && (
                <p className="v2-field-hint">
                  Minimum active evidence
                  requirement not met.
                </p>
              )}

              {/* PREDICTION BUTTON */}

              <button
                type="submit"
                className="v2-primary-button v2-predict-button"
                disabled={!canPredict}
              >

                {predicting ? (
                  <>
                    <LoaderCircle
                      size={20}
                      className="v2-spin"
                    />
                    Analyzing evidence...
                  </>
                ) : (
                  <>
                    <BrainCircuit size={20} />
                    Run ensemble analysis
                  </>
                )}

              </button>

              {/* RESET BUTTON */}

              <button
                type="button"
                className="v2-secondary-button v2-reset-button"
                disabled={predicting}
                onClick={handleReset}
              >
                <RotateCcw size={17} />
                Reset form
              </button>

              <div className="v2-analysis-note">
                <ShieldCheck size={16} />

                <span>
                  Backend uncertainty checks
                  control prediction visibility.
                </span>
              </div>

            </section>

          </div>

        </div>

      </form>

      {/* PREDICTION ERROR */}

      {predictionError && (
        <section
          className="v2-panel v2-prediction-error"
          role="alert"
        >
          <AlertCircle size={25} />

          <div>
            <h3>Analysis unavailable</h3>
            <p>{predictionError}</p>
          </div>
        </section>
      )}

      {/* ADVANCED PREDICTION RESULT DASHBOARD */}

      {result && (
        <PredictionResult result={result} />
      )}

    </div>
  );
}
