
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

import ReliabilityOverview from "../components/v2/ReliabilityOverview";
import RobustnessChart from "../components/v2/EvidenceRobustnessChart";
import RobustnessComparisonTable from "../components/v2/RobustnessComparisonTable";
import EvidenceSimulator from "../components/v2/EvidenceSimulator";
import CalibrationAnalysis from "../components/v2/CalibrationAnalysis";
import UncertaintyThresholds from "../components/v2/UncertaintyThresholds";
import PredictionWithholding from "../components/v2/PredictionWithholding";
import ReliabilityLimitations from "../components/v2/ReliabilityLimitations";

import "../styles/reliability.css";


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

      <ReliabilityOverview
        report={report}
        thresholds={thresholdsError ? null : thresholds}
        health={healthError ? null : health}
      />


      {/* =====================================
          2. EVIDENCE ROBUSTNESS CHART
      ===================================== */}

      <RobustnessChart
        report={report}
      />


      {/* =====================================
          3. ROBUSTNESS COMPARISON TABLE
      ===================================== */}

      <RobustnessComparisonTable
        report={report}
      />


      {/* =====================================
          4. INTERACTIVE EVIDENCE SIMULATOR
      ===================================== */}

      <EvidenceSimulator
        report={report}
      />


      {/* =====================================
          5. CONFIDENCE CALIBRATION
      ===================================== */}

      <CalibrationAnalysis
        report={report}
        health={healthError ? null : health}
      />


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
