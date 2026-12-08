import { useState } from "react";
import { Link } from "react-router-dom";

import {
  ShieldCheck,
  ShieldAlert,
  RefreshCw,
  ArrowRight,
  FlaskConical,
  Activity,
  Info,
} from "lucide-react";

import useApi from "../hooks/useApi";

import {
  getPerformance,
  getThresholds,
  getHealth,
} from "../services/apiV2";

import LoadingState from "../components/v2/LoadingState";
import ErrorState from "../components/v2/ErrorState";


import RobustnessChart from "../components/v2/EvidenceRobustnessChart";
import RobustnessComparisonTable from "../components/v2/RobustnessComparisonTable";

import CalibrationAnalysis from "../components/v2/CalibrationAnalysis";
import UncertaintyThresholds from "../components/v2/UncertaintyThresholds";
import PredictionWithholding from "../components/v2/PredictionWithholding";
import ReliabilityLimitations from "../components/v2/ReliabilityLimitations";

import "../styles/reliability.css";


function percent(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${(value * 100).toFixed(2)}%` : "N/A";
}

function count(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString("en-US") : "N/A";
}

function OptimizedReliability({ report }) {
  const [level, setLevel] = useState("5");
  const experiment = report.optimized_reliability;
  const rows = Array.isArray(experiment?.results) ? experiment.results : [];
  const levels = ["3", "5", "7", "10", "all"];
  const selected = rows.find(row => String(row.evidence_level) === level);
  if (!rows.length) return <section className="v2-panel">Optimized reliability results unavailable.</section>;
  return (
    <section className="v2-panel" style={{ padding: 24 }}>
      <h2>Optimized ensemble reliability — V{experiment.model_version}</h2>
      <p>Random evidence-count masking on {count(experiment.validation_records)} synthetic validation records. Not live inference or clinical validation.</p>
      <div style={{ overflowX: "auto", margin: "20px 0" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", textAlign: "left" }}>
          <thead><tr>{["Evidence groups", "Raw accuracy", "Accepted accuracy", "Coverage", "Incorrect accepted"].map(label => <th key={label} style={{padding: 12}}>{label}</th>)}</tr></thead>
          <tbody>{levels.map(key => {
            const row = rows.find(r => String(r.evidence_level) === key);
            if (!row) return null;
            return <tr key={key} style={{borderTop: "1px solid #263449"}}>
              <td style={{padding: 12}}>{key === "all" ? "All available" : key}</td>
              <td style={{padding: 12}}>{percent(row.raw_accuracy)}</td>
              <td style={{padding: 12}}>{percent(row.accepted_accuracy)}</td>
              <td style={{padding: 12}}>{percent(row.coverage)}</td>
              <td style={{padding: 12}}>{count(row.incorrect_accepted)}</td>
            </tr>;
          })}</tbody>
        </table>
      </div>
      <h3>Evidence-count benchmark explorer</h3>
      <label htmlFor="optimized-evidence-level">Evidence groups: </label>
      <select id="optimized-evidence-level" value={level} onChange={e => setLevel(e.target.value)} style={{background: "#131e30", color: "#f1f5f9", padding: 10, border: "1px solid #263449", borderRadius: 8}}>
        {levels.map(key => <option key={key} value={key}>{key === "all" ? "All available" : key}</option>)}
      </select>
      {selected && <>
        <div style={{display: "grid", gap: 12, marginTop: 20}}>
          {[["Raw accuracy", selected.raw_accuracy], ["Accepted accuracy", selected.accepted_accuracy], ["Coverage", selected.coverage]].map(([label, value]) => <div key={label}>
            <div style={{display: "flex", justifyContent: "space-between"}}><span>{label}</span><strong>{percent(value)}</strong></div>
            {typeof value === "number" && Number.isFinite(value) && <div style={{height: 9, background: "#263449", borderRadius: 8, marginTop: 8}}><div style={{height: "100%", width: `${Math.max(0, Math.min(100, value * 100))}%`, background: "#14b8a6", borderRadius: 8}} /></div>}
          </div>)}
        </div>
        <p>Accepted: {count(selected.accepted_predictions)} · Withheld: {count(selected.withheld_predictions)} · Incorrect accepted: {count(selected.incorrect_accepted)}</p>
        <p>Average active groups: {typeof selected.average_active_evidence === "number" ? selected.average_active_evidence.toFixed(2) : "N/A"}</p>
      </>}
      <p>Accepted accuracy excludes withheld predictions. N/A means no predictions were accepted or the metric is unavailable. The thresholds remain provisional.</p>
    </section>
  );
}

export default function Reliability() {

  /* ========================================
     FETCH PERFORMANCE REPORT
  ======================================== */

  const {
    data: report,
    loading: reportLoading,
    error: reportError,
    refetch: refetchReport,
  } = useApi(getPerformance);


  /* ========================================
     FETCH UNCERTAINTY THRESHOLDS
  ======================================== */

  const {
    data: thresholds,
    loading: thresholdsLoading,
    error: thresholdsError,
    refetch: refetchThresholds,
  } = useApi(getThresholds);


  /* ========================================
     FETCH BACKEND HEALTH
  ======================================== */

  const {
    data: health,
    loading: healthLoading,
    error: healthError,
    refetch: refetchHealth,
  } = useApi(getHealth);


  /* ========================================
     COMBINED LOADING STATE
  ======================================== */

  const loading =
    reportLoading ||
    thresholdsLoading ||
    healthLoading;


  /* ========================================
     REFRESH ALL DATA
  ======================================== */

  function refreshAll() {

    refetchReport();

    refetchThresholds();

    refetchHealth();

  }


  /* ========================================
     LOADING AND ERROR HANDLING
  ======================================== */

  if (loading) {

    return (

      <LoadingState
        message="Loading reliability and uncertainty analysis..."
      />

    );

  }


  if (reportError || !report) {

    return (

      <ErrorState
        message={
          reportError ||
          "Reliability report is unavailable."
        }
        onRetry={refreshAll}
      />

    );

  }


  /* ========================================
     BACKEND STATUS
  ======================================== */

  const calibrationStatus =

    healthError

      ? "Unknown"

      : health?.calibration_enabled === true

        ? "Enabled"

        : health?.calibration_enabled === false

          ? "Disabled"

          : "Unknown";


  const thresholdStatus =

    thresholdsError

      ? "Unknown"

      : thresholds?.validated === true

        ? "Validated"

        : thresholds?.validated === false

          ? "Provisional"

          : "Unknown";


  return (

    <div className="v2-reliability-page">


      {/* =====================================
          HERO SECTION
      ===================================== */}

      <section className="v2-reliability-hero">

        <div className="v2-reliability-hero-content">

          <div className="v2-reliability-hero-label">

            <ShieldCheck size={17} />

            <span>Responsible AI & Model Evaluation</span>

          </div>


          <h1>Reliability & Safety</h1>

          <p>
            Explore model robustness, confidence
            calibration, uncertainty assessment
            and prediction withholding mechanisms.
          </p>

          <p>
            Understand how incomplete information
            affects machine learning performance
            and the limitations of synthetic
            benchmark evaluation.
          </p>


          <div className="v2-reliability-hero-actions">

            <button
              type="button"
              className="v2-secondary-button"
              onClick={refreshAll}
              disabled={loading}
            >

              <RefreshCw size={18} />

              Refresh data

            </button>


            <Link
              to="/performance"
              className="v2-primary-button"
            >

              View model performance

              <ArrowRight size={18} />

            </Link>

          </div>

        </div>


        <div className="v2-reliability-hero-visual">

          <ShieldCheck size={95} strokeWidth={1.3} />

          <div className="v2-reliability-hero-status">

            <span>Live calibration</span>

            <strong>{calibrationStatus}</strong>

          </div>

          <div className="v2-reliability-hero-status">

            <span>Uncertainty thresholds</span>

            <strong>{thresholdStatus}</strong>

          </div>

        </div>

      </section>


      {/* =====================================
          RESEARCH NOTICE
      ===================================== */}

      <div className="v2-reliability-research-notice">

        <FlaskConical size={26} />

        <div>

          <strong>Synthetic benchmark evaluation</strong>

          <p>
            All reported evaluation metrics are
            based on simulated DDXPlus records.
            They do not establish clinical
            diagnostic accuracy or patient safety.
          </p>

        </div>

      </div>


      {/* =====================================
          PARTIAL API ERRORS
      ===================================== */}

      {(thresholdsError || healthError) && (

        <div className="v2-reliability-partial-error">

          <ShieldAlert size={24} />

          <div>

            <strong>
              Some live configuration data is unavailable
            </strong>

            {thresholdsError && (

              <p>
                The current uncertainty thresholds
                could not be retrieved.
              </p>

            )}

            {healthError && (

              <p>
                The current backend health status
                could not be retrieved.
              </p>

            )}

            <p>
              Stored benchmark results remain
              available for review.
            </p>

          </div>

          <button
            type="button"
            className="v2-secondary-button"
            onClick={refreshAll}
          >

            <RefreshCw size={16} />

            Retry

          </button>

        </div>

      )}


      {/* =====================================
          1. RELIABILITY OVERVIEW
      ===================================== */}

      <OptimizedReliability report={report} />

      {report.historical_research && (
        <section className="v2-panel" style={{ padding: 24 }}>
          <h2>Historical research — V2.0 (200 trees)</h2>
          <p>Percentage-based masking on 20,000 synthetic test records and historical calibration results. These are not V2.1.0 measurements. Calibration remains disabled for the optimized model.</p>
          <RobustnessChart report={{ ...report, ...report.historical_research, version: "2.0.0", primary_model: { ...report.primary_model, random_forest_trees: 200, optimized: false } }} />
          <RobustnessComparisonTable report={{ ...report, ...report.historical_research, version: "2.0.0", primary_model: { ...report.primary_model, random_forest_trees: 200, optimized: false } }} />
          <CalibrationAnalysis report={{ ...report, ...report.historical_research, version: "2.0.0", primary_model: { ...report.primary_model, random_forest_trees: 200, optimized: false } }} health={healthError ? null : health} />
        </section>
      )}

      {/* =====================================
          6. UNCERTAINTY THRESHOLDS
      ===================================== */}

      {!thresholdsError && thresholds ? (

        <UncertaintyThresholds
          thresholds={thresholds}
        />

      ) : (

        <ErrorState
          message="Uncertainty threshold configuration is unavailable."
          onRetry={refetchThresholds}
        />

      )}


      {/* =====================================
          7. PREDICTION WITHHOLDING
      ===================================== */}

      {!thresholdsError && thresholds ? (

        <PredictionWithholding
          thresholds={thresholds}
        />

      ) : (

        <div className="v2-panel v2-reliability-empty">

          <ShieldAlert size={38} />

          <h3>Prediction guard simulator unavailable</h3>

          <p>
            The simulator requires the current
            backend threshold configuration.
          </p>

        </div>

      )}


      {/* =====================================
          8. RELIABILITY LIMITATIONS
      ===================================== */}

      <ReliabilityLimitations
        report={report}
      />


      {/* =====================================
          NAVIGATION SECTION
      ===================================== */}

      <section className="v2-panel v2-reliability-navigation">

        <div>

          <Activity size={28} />

          <h3>Explore MedPredict AI</h3>

          <p>
            Review the model evaluation results
            or explore the educational prediction
            interface.
          </p>

        </div>

        <div className="v2-reliability-navigation-actions">

          <Link
            to="/performance"
            className="v2-secondary-button"
          >

            Model performance

            <ArrowRight size={17} />

          </Link>

          <Link
            to="/prediction"
            className="v2-primary-button"
          >

            Prediction interface

            <ArrowRight size={17} />

          </Link>

        </div>

      </section>


      {/* =====================================
          PAGE FOOTER
      ===================================== */}

      <div className="v2-reliability-footer">

        <Info size={18} />

        <p>
          MedPredict AI V2 — Educational machine
          learning research project. Model scores
          and benchmark metrics must not be used
          for medical diagnosis or treatment.
        </p>

      </div>

    </div>

  );

}
