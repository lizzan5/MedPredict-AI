
import { useState } from "react";

import {
  BrainCircuit,
  Stethoscope,
  RotateCcw,
  LoaderCircle,
  AlertCircle,
  ShieldCheck,
  Info,
  FlaskConical,
  SlidersHorizontal,
  Lock,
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
  getDemoCases,
  predictDemoCase,
  getEvidences,
  getThresholds,
  getSimulationConfig,
  predictSimulation,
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

// ================================================
// 1. SHARED PREDICTION ERROR
// ================================================

function PredictionError({ message }) {
  if (!message) return null;

  return (
    <section
      className="v2-panel v2-prediction-error"
      role="alert"
    >
      <AlertCircle size={25} />

      <div>
        <h3>Analysis unavailable</h3>
        <p>{message}</p>
      </div>
    </section>
  );
}

// ================================================
// 2. CUSTOM SIMULATION COMPONENT
// ================================================

function CustomSimulation({
  configuration,
  onBusyChange,
}) {

  /* FICTIONAL PATIENT STATE */

  const [age, setAge] = useState("");
  const [sex, setSex] = useState("");

  /* EVIDENCE STATE */

  const [selected, setSelected] = useState({});

  /* ACKNOWLEDGEMENT STATE */

  const [acknowledged, setAcknowledged] =
    useState(false);

  /* PREDICTION STATE */

  const [predicting, setPredicting] =
    useState(false);

  const [result, setResult] = useState(null);

  const [predictionError, setPredictionError] =
    useState("");

  const [validationErrors, setValidationErrors] =
    useState({});

  /* FETCH EVIDENCE CATALOG */

  const {
    data: evidenceData,
    loading: evidenceLoading,
    error: evidenceError,
    refetch: refetchEvidence,
  } = useApi(getEvidences);

  /* FETCH UNCERTAINTY THRESHOLDS */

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

  const preferredEvidence =
    thresholds.preferred_active_evidence ?? 5;

  const patientValidation =
    validatePatientInformation(age, sex);

  const simulationEnabled =
    configuration?.enabled === true &&
    configuration?.public_demo === false;

  const canPredict =
    simulationEnabled &&
    patientValidation.valid &&
    counts.active >= minimumEvidence &&
    acknowledged &&
    !predicting &&
    !evidenceLoading &&
    !thresholdLoading &&
    !evidenceError &&
    !thresholdError;

  // ----------------------------------------------
  // Clear old results
  // ----------------------------------------------

  function clearPrediction() {
    setResult(null);
    setPredictionError("");
  }

  // ----------------------------------------------
  // Update fictional age
  // ----------------------------------------------

  function handleAgeChange(value) {
    setAge(value);

    setValidationErrors((previous) => ({
      ...previous,
      age: undefined,
    }));

    clearPrediction();
  }

  // ----------------------------------------------
  // Update fictional sex
  // ----------------------------------------------

  function handleSexChange(value) {
    setSex(value);

    setValidationErrors((previous) => ({
      ...previous,
      sex: undefined,
    }));

    clearPrediction();
  }

  // ----------------------------------------------
  // Update evidence
  // ----------------------------------------------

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

  // ----------------------------------------------
  // Remove individual evidence
  // ----------------------------------------------

  function handleRemoveEvidence(id) {
    setSelected((previous) => {
      const updated = { ...previous };

      delete updated[id];

      return updated;
    });

    clearPrediction();
  }

  // ----------------------------------------------
  // Clear all evidence
  // ----------------------------------------------

  function handleClearEvidence() {
    setSelected({});
    clearPrediction();
  }

  // ----------------------------------------------
  // Reset complete simulation
  // ----------------------------------------------

  function handleReset() {
    const confirmed = window.confirm(
      "Reset fictional patient information and all selected evidence?"
    );

    if (!confirmed) return;

    setAge("");
    setSex("");
    setSelected({});
    setAcknowledged(false);
    setResult(null);
    setPredictionError("");
    setValidationErrors({});
  }

  // ----------------------------------------------
  // Update acknowledgement
  // ----------------------------------------------

  function handleAcknowledgement(event) {
    setAcknowledged(event.target.checked);
    clearPrediction();
  }

  // ----------------------------------------------
  // Run custom simulation
  // ----------------------------------------------

  async function handlePrediction(event) {
    event.preventDefault();

    if (predicting) return;

    setPredictionError("");
    setResult(null);

    if (!simulationEnabled) {
      setPredictionError(
        "Custom simulation is currently unavailable."
      );
      return;
    }

    const validation =
      validatePatientInformation(age, sex);

    setValidationErrors(validation.errors);

    if (!validation.valid) {
      setPredictionError(
        "Please enter valid fictional patient information."
      );
      return;
    }

    if (counts.active < minimumEvidence) {
      setPredictionError(
        `At least ${minimumEvidence} active evidence groups are required.`
      );
      return;
    }

    if (!acknowledged) {
      setPredictionError(
        "Please acknowledge the fictional simulation requirements."
      );
      return;
    }

    if (!canPredict) return;

    const payload = {
      age: Number(age),
      sex,
      evidences: prepareEvidencePayload(selected),
      top_k: 5,
      acknowledge_simulation: acknowledged,
    };

    try {
      setPredicting(true);
      onBusyChange(true);

      const response = await predictSimulation(
        payload
      );

      setResult(response);

    } catch (error) {
      setPredictionError(
        getApiError(error)
      );

    } finally {
      setPredicting(false);
      onBusyChange(false);
    }
  }

  // ----------------------------------------------
  // Loading state
  // ----------------------------------------------

  if (evidenceLoading || thresholdLoading) {
    return (
      <LoadingState
        message="Loading custom simulation system..."
      />
    );
  }

  // ----------------------------------------------
  // Error state
  // ----------------------------------------------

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

  // ----------------------------------------------
  // Simulation interface
  // ----------------------------------------------

  return (
    <>
      {/* SIMULATION RESEARCH NOTICE */}

      <div className="v2-information-notice">
        <FlaskConical size={20} />

        <p>
          Custom Simulation is intended exclusively
          for fictional research scenarios. Do not
          enter real patient information or use
          model outputs for medical decisions.
        </p>
      </div>

      {/* SIMULATION FORM */}

      <form
        className="v2-prediction-form"
        onSubmit={handlePrediction}
        noValidate
      >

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
              onEvidenceChange={handleEvidenceChange}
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

            {/* ACKNOWLEDGEMENT PANEL */}

            <section
              className="v2-panel v2-simulation-acknowledgement"
              style={{ padding: 20 }}
            >

              <div className="v2-section-heading">

                <ShieldCheck size={23} />

                <div>
                  <h2>Research acknowledgement</h2>

                  <p>
                    Required before running simulation
                  </p>
                </div>

              </div>

              <label
                style={{
                  display: "flex",
                  alignItems: "flex-start",
                  gap: 12,
                  padding: 14,
                  marginTop: 16,
                  borderRadius: 10,
                  border: `1px solid ${
                    acknowledged
                      ? "var(--v2-accent)"
                      : "var(--v2-border)"
                  }`,
                  background: "var(--v2-surface-hover)",
                  cursor: predicting
                    ? "default"
                    : "pointer",
                }}
              >

                <input
                  type="checkbox"
                  checked={acknowledged}
                  onChange={handleAcknowledgement}
                  disabled={predicting}
                  required
                  style={{
                    accentColor: "var(--v2-accent)",
                    width: 18,
                    height: 18,
                    flexShrink: 0,
                    marginTop: 3,
                  }}
                />

                <span
                  style={{
                    fontSize: 14,
                    lineHeight: 1.7,
                  }}
                >
                  I confirm that all entered information
                  is fictional and that the simulation
                  results will not be used for medical
                  diagnosis or treatment decisions.
                </span>

              </label>

              <p
                className="v2-field-hint"
                style={{ marginTop: 12 }}
              >
                Simulation history is not stored by
                this prediction endpoint.
              </p>

            </section>

            {/* SIMULATION ACTIONS */}

            <section
              className="v2-panel v2-prediction-actions"
            >

              <div className="v2-section-heading">

                <BrainCircuit size={23} />

                <div>
                  <h2>Run simulation</h2>

                  <p>
                    Five-model ensemble inference
                  </p>
                </div>

              </div>

              {!patientValidation.valid && (
                <p className="v2-field-hint">
                  Enter fictional age and sex to continue.
                </p>
              )}

              {counts.active < minimumEvidence && (
                <p className="v2-field-hint">
                  At least {minimumEvidence} active
                  evidence groups are required.
                </p>
              )}

              {counts.active >= minimumEvidence &&
                counts.active < preferredEvidence && (
                  <p className="v2-field-hint">
                    Additional evidence is required
                    to meet the minimum quantity
                    threshold for displaying classifications.
                  </p>
                )}

              {!acknowledged && (
                <p className="v2-field-hint">
                  Accept the research acknowledgement
                  to enable simulation.
                </p>
              )}

              {/* RUN SIMULATION BUTTON */}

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

                    Running simulation...
                  </>
                ) : (
                  <>
                    <BrainCircuit size={20} />

                    Run custom simulation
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

                Reset simulation

              </button>

              {/* UNCERTAINTY NOTICE */}

              <div className="v2-analysis-note">

                <ShieldCheck size={16} />

                <span>
                  Backend uncertainty checks
                  control classification visibility.
                </span>

              </div>

              {/* RATE LIMIT INFORMATION */}

              <div className="v2-analysis-note">

                <Info size={16} />

                <span>
                  Shared request limit:{" "}
                  {configuration.rate_limit} requests
                  per{" "}
                  {configuration.rate_window_seconds}{" "}
                  seconds.
                </span>

              </div>

            </section>

          </div>

        </div>

      </form>

      {/* SIMULATION ERROR */}

      <PredictionError
        message={predictionError}
      />

      {/* SIMULATION RESULTS */}

      {result && (
        <PredictionResult result={result} />
      )}

    </>
  );
}

// ================================================
// 3. QUICK DEMO COMPONENT
// ================================================

function QuickDemo({
  cases,
  onBusyChange,
}) {

  const [caseId, setCaseId] = useState("");

  const [predicting, setPredicting] =
    useState(false);

  const [result, setResult] = useState(null);

  const [error, setError] = useState("");

  const selectedCase = cases.find(
    (item) => item.id === caseId
  );

  // ----------------------------------------------
  // Run fixed fictional case
  // ----------------------------------------------

  async function runDemo(event) {
    event.preventDefault();

    if (!selectedCase || predicting) return;

    setPredicting(true);
    onBusyChange(true);
    setResult(null);
    setError("");

    try {
      const response = await predictDemoCase(
        selectedCase.id
      );

      setResult(response);

    } catch (err) {
      setError(getApiError(err));

    } finally {
      setPredicting(false);
      onBusyChange(false);
    }
  }

  // ----------------------------------------------
  // Reset selected case
  // ----------------------------------------------

  function resetDemo() {
    setCaseId("");
    setResult(null);
    setError("");
  }

  // ----------------------------------------------
  // Quick Demo interface
  // ----------------------------------------------

  return (
    <>

      <div className="v2-information-notice">

        <ShieldCheck size={20} />

        <p>
          Explore the five-model ensemble using
          predefined fictional cases. No personal
          information is required. This system is
          not a medical diagnostic tool.
        </p>

      </div>

      <form
        className="v2-prediction-form"
        onSubmit={runDemo}
      >

        <div className="v2-prediction-grid">

          {/* LEFT COLUMN */}

          <div className="v2-prediction-main">

            <section
              className="v2-panel"
              style={{ padding: 24 }}
            >

              <div className="v2-section-heading">

                <FlaskConical size={23} />

                <div>

                  <h2>Select a synthetic case</h2>

                  <p>
                    Choose a predefined fictional example.
                  </p>

                </div>

              </div>

              <div
                role="group"
                aria-label="Synthetic cases"
                style={{
                  display: "grid",
                  gap: 12,
                  marginTop: 20,
                }}
              >

                {cases.map((item, index) => (

                  <label
                    key={item.id}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 14,
                      padding: 16,
                      borderRadius: 12,
                      cursor: predicting
                        ? "default"
                        : "pointer",
                      background: "var(--v2-surface-hover)",
                      border: `1px solid ${
                        caseId === item.id
                          ? "var(--v2-accent)"
                          : "var(--v2-border)"
                      }`,
                    }}
                  >

                    <input
                      type="radio"
                      name="demo-case"
                      value={item.id}
                      checked={caseId === item.id}
                      disabled={predicting}
                      onChange={() => {
                        setCaseId(item.id);
                        setResult(null);
                        setError("");
                      }}
                      style={{
                        accentColor: "var(--v2-accent)",
                      }}
                    />

                    <div>

                      <small
                        style={{
                          color: "var(--v2-muted)",
                        }}
                      >
                        CASE{" "}
                        {String(index + 1).padStart(2, "0")}
                      </small>

                      <h3 style={{ margin: "5px 0" }}>
                        {item.title}
                      </h3>

                      <p
                        style={{
                          color: "var(--v2-muted)",
                        }}
                      >
                        {
                          Object.keys(
                            item.evidences || {}
                          ).length
                        }{" "}
                        predefined evidence groups
                      </p>

                    </div>

                  </label>

                ))}

              </div>

            </section>

          </div>

          {/* RIGHT COLUMN */}

          <div className="v2-prediction-side">

            {/* SELECTED CASE SUMMARY */}

            {selectedCase && (

              <section
                className="v2-panel"
                style={{ padding: 20 }}
              >

                <div className="v2-section-heading">

                  <Stethoscope size={23} />

                  <div>
                    <h2>Selected case</h2>
                    <p>Fictional case information</p>
                  </div>

                </div>

                <h3
                  style={{
                    marginTop: 18,
                    marginBottom: 16,
                  }}
                >
                  {selectedCase.title}
                </h3>

                <div
                  style={{
                    display: "grid",
                    gap: 12,
                  }}
                >

                  {[
                    [
                      "Fictional age",
                      `${selectedCase.age} years`,
                    ],
                    [
                      "Fictional sex",
                      selectedCase.sex === "M"
                        ? "Male"
                        : selectedCase.sex === "F"
                          ? "Female"
                          : "Not specified",
                    ],
                    [
                      "Evidence groups",
                      Object.keys(
                        selectedCase.evidences || {}
                      ).length,
                    ],
                    [
                      "Maximum rankings",
                      selectedCase.top_k || 5,
                    ],
                  ].map(([label, value]) => (

                    <div
                      key={label}
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        gap: 12,
                        paddingBottom: 10,
                        borderBottom:
                          "1px solid var(--v2-border)",
                      }}
                    >

                      <span
                        style={{
                          color: "var(--v2-muted)",
                          fontSize: 14,
                        }}
                      >
                        {label}
                      </span>

                      <strong>{value}</strong>

                    </div>

                  ))}

                </div>

              </section>

            )}

            {/* DEMO ACTIONS */}

            <section
              className="v2-panel v2-prediction-actions"
            >

              <div className="v2-section-heading">

                <BrainCircuit size={23} />

                <div>
                  <h2>Run analysis</h2>

                  <p>
                    Five-model ensemble inference
                  </p>
                </div>

              </div>

              <p className="v2-field-hint">
                {selectedCase
                  ? selectedCase.title
                  : "Select a synthetic case to continue."}
              </p>

              <button
                type="submit"
                className="v2-primary-button v2-predict-button"
                disabled={!selectedCase || predicting}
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

                    Run synthetic prediction
                  </>
                )}

              </button>

              <button
                type="button"
                className="v2-secondary-button v2-reset-button"
                disabled={predicting}
                onClick={resetDemo}
              >

                <RotateCcw size={17} />

                Reset selection

              </button>

              <div className="v2-analysis-note">

                <ShieldCheck size={16} />

                <span>
                  Backend uncertainty checks
                  control classification visibility.
                </span>

              </div>

            </section>

          </div>

        </div>

      </form>

      <PredictionError message={error} />

      {result && (
        <PredictionResult result={result} />
      )}

    </>
  );
}

// ================================================
// 4. SIMULATION UNAVAILABLE COMPONENT
// ================================================

function SimulationUnavailable({
  configuration,
  configurationError,
  onRetry,
  onBack,
}) {

  return (
    <section
      className="v2-panel"
      style={{
        padding: 40,
        textAlign: "center",
      }}
    >

      <div
        style={{
          width: 72,
          height: 72,
          borderRadius: 18,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          margin: "0 auto 20px",
          background: "var(--v2-surface-hover)",
          color: "var(--v2-accent)",
        }}
      >

        <Lock size={32} />

      </div>

      <h2>Custom Simulation unavailable</h2>

      <p
        style={{
          maxWidth: 540,
          margin: "14px auto 24px",
          lineHeight: 1.8,
          color: "var(--v2-muted)",
        }}
      >

        {configurationError
          ? (
            "Unable to verify simulation availability. " +
            "Please retry or use Quick Demo."
          )
          : configuration?.public_demo === true
            ? (
              "Custom Simulation is restricted to the " +
              "controlled local research environment. " +
              "The public demonstration supports four " +
              "predefined fictional cases."
            )
            : (
              "Custom Simulation is currently disabled " +
              "by the backend configuration."
            )}

      </p>

      <div
        style={{
          display: "flex",
          justifyContent: "center",
          flexWrap: "wrap",
          gap: 12,
        }}
      >

        <button
          type="button"
          className="v2-primary-button"
          onClick={onBack}
        >

          <FlaskConical size={18} />

          Open Quick Demo

        </button>

        {configurationError && (

          <button
            type="button"
            className="v2-secondary-button"
            onClick={onRetry}
          >

            <RotateCcw size={18} />

            Retry configuration

          </button>

        )}

      </div>

    </section>
  );
}

// ================================================
// 5. PREDICTION MODE SELECTOR
// ================================================

function PredictionModeSelector({
  mode,
  onModeChange,
  simulationEnabled,
  busy,
}) {

  const modes = [
    {
      id: "demo",
      title: "Quick Demo",
      description: "Predefined fictional cases",
      Icon: FlaskConical,
      status: "Available",
    },
    {
      id: "simulation",
      title: "Custom Simulation",
      description: "Interactive research environment",
      Icon: SlidersHorizontal,
      status: simulationEnabled
        ? "Available"
        : "Restricted",
    },
  ];

  return (
    <div
      className="v2-prediction-mode-selector"
      role="group"
      aria-label="Prediction mode"
      style={{
        display: "grid",
        gridTemplateColumns:
          "repeat(auto-fit, minmax(230px, 1fr))",
        gap: 14,
        marginBottom: 24,
      }}
    >

      {modes.map((item) => {

        const active = mode === item.id;

        const Icon = item.Icon;

        return (
          <button
            key={item.id}
            type="button"
            aria-pressed={active}
            disabled={busy}
            onClick={() => onModeChange(item.id)}
            className={
              `v2-prediction-mode-button ${
                active ? "active" : ""
              }`
            }
            style={{
              display: "flex",
              alignItems: "center",
              gap: 16,
              textAlign: "left",
              padding: 20,
              borderRadius: 14,
              border: `1px solid ${
                active
                  ? "var(--v2-accent)"
                  : "var(--v2-border)"
              }`,
              background: "var(--v2-surface-hover)",
              color: "inherit",
              cursor: busy
                ? "not-allowed"
                : "pointer",
              opacity: busy ? 0.7 : 1,
            }}
          >

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                width: 46,
                height: 46,
                borderRadius: 12,
                flexShrink: 0,
                background: "rgba(20, 184, 166, 0.10)",
                color: active
                  ? "var(--v2-accent)"
                  : "var(--v2-muted)",
              }}
            >

              <Icon size={25} />

            </div>

            <div style={{ flex: 1 }}>

              <strong
                style={{
                  display: "block",
                  fontSize: 16,
                  marginBottom: 5,
                }}
              >
                {item.title}
              </strong>

              <span
                style={{
                  display: "block",
                  fontSize: 12,
                  lineHeight: 1.6,
                  color: "var(--v2-muted)",
                }}
              >
                {item.description}
              </span>

              <small
                style={{
                  display: "inline-block",
                  marginTop: 8,
                  fontSize: 11,
                  color:
                    item.status === "Available"
                      ? "var(--v2-accent)"
                      : "var(--v2-muted)",
                }}
              >
                {item.status}
              </small>

            </div>

            {item.id === "simulation" &&
              !simulationEnabled && (
                <Lock
                  size={17}
                  style={{
                    color: "var(--v2-muted)",
                    flexShrink: 0,
                  }}
                />
              )}

          </button>
        );
      })}

    </div>
  );
}

// ================================================
// 6. MAIN PREDICTION PAGE
// ================================================

export default function PredictionV2() {

  const [mode, setMode] = useState("demo");

  const [busy, setBusy] = useState(false);

  // ----------------------------------------------
  // Fetch existing demo cases
  // ----------------------------------------------

  const {
    data: demoData,
    loading: demoLoading,
    error: demoError,
    refetch: refetchDemo,
  } = useApi(getDemoCases);

  // ----------------------------------------------
  // Fetch simulation configuration
  // ----------------------------------------------

  const {
    data: simulationConfig,
    loading: simulationLoading,
    error: simulationError,
    refetch: refetchSimulation,
  } = useApi(getSimulationConfig);

  // ----------------------------------------------
  // Verify backend availability
  // ----------------------------------------------

  if (demoLoading) {
    return (
      <LoadingState
        message="Loading prediction system..."
      />
    );
  }

  if (
    demoError ||
    typeof demoData?.public_demo !== "boolean"
  ) {
    return (
      <ErrorState
        message={
          demoError ||
          "Unable to verify prediction mode."
        }
        onRetry={refetchDemo}
      />
    );
  }

  // ----------------------------------------------
  // Validate fixed demo catalog
  // ----------------------------------------------

  const validCases =
    Array.isArray(demoData.cases) &&
    demoData.cases.length > 0 &&
    demoData.cases.every(
      (item) =>
        item &&
        typeof item.id === "string" &&
        typeof item.title === "string"
    );

  if (!validCases) {
    return (
      <ErrorState
        message="Synthetic cases are unavailable."
        onRetry={refetchDemo}
      />
    );
  }

  // ----------------------------------------------
  // Fail-closed simulation availability
  // ----------------------------------------------

  const simulationEnabled =
    !simulationLoading &&
    !simulationError &&
    demoData.public_demo === false &&
    simulationConfig?.public_demo === false &&
    simulationConfig?.enabled === true &&
    simulationConfig?.fictional_inputs_only === true;

  // ----------------------------------------------
  // Switch prediction modes
  // ----------------------------------------------

  function handleModeChange(nextMode) {
    if (busy) return;

    setMode(nextMode);
  }

  // ----------------------------------------------
  // Main interface
  // ----------------------------------------------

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

      {/* EDUCATIONAL RESEARCH NOTICE */}

      <div className="v2-information-notice">

        <Info size={20} />

        <p>
          MedPredict AI is an educational research
          prototype trained on simulated DDXPlus
          data. It is not a medical diagnostic tool
          and must not replace professional
          medical advice.
        </p>

      </div>

      {/* PREDICTION MODE SELECTOR */}

      <PredictionModeSelector
        mode={mode}
        onModeChange={handleModeChange}
        simulationEnabled={simulationEnabled}
        busy={busy}
      />

      {/* QUICK DEMO */}

      {mode === "demo" && (

        <QuickDemo
          cases={demoData.cases}
          onBusyChange={setBusy}
        />

      )}

      {/* CUSTOM SIMULATION */}

      {mode === "simulation" && (

        simulationLoading ? (

          <LoadingState
            message="Checking simulation availability..."
          />

        ) : simulationEnabled ? (

          <CustomSimulation
            configuration={simulationConfig}
            onBusyChange={setBusy}
          />

        ) : (

          <SimulationUnavailable
            configuration={simulationConfig}
            configurationError={simulationError}
            onRetry={refetchSimulation}
            onBack={() => setMode("demo")}
          />

        )

      )}

    </div>
  );
}