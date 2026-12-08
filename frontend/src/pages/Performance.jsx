import {
  BarChart3,
  BrainCircuit,
  Database,
  ShieldCheck,
  RefreshCw,
  Info,
  ArrowRight,
  Activity,
} from "lucide-react";

import { Link } from "react-router-dom";


// Performance components

import PerformanceOverview from "../components/v2/PerformanceOverview";

import ModelComparisonTable from "../components/v2/ModelComparisonTable";

import ModelAccuracyChart from "../components/v2/ModelAccuracyChart";

import EvaluationMetricsChart from "../components/v2/EvaluationMetricsChart";

import PredictionOutcomeChart from "../components/v2/PredictionOutcomeChart";

import DiseasePerformance from "../components/v2/DiseasePerformance";


// Common components

import LoadingState from "../components/v2/LoadingState";

import ErrorState from "../components/v2/ErrorState";


// API and hooks

import useApi from "../hooks/useApi";

import { getPerformance } from "../services/apiV2";


// Utility functions

import {
  getPerformanceOverview,
  formatPercentage,
  formatNumber,
} from "../utils/performanceUtils";


// Styles

import "../styles/performance.css";


/* ========================================
   MAIN PERFORMANCE PAGE
======================================== */

export default function Performance() {

  const {
    data: report,
    loading,
    error,
    refetch,
  } = useApi(getPerformance);


  /* ========================================
     LOADING STATE
  ======================================== */

  if (loading) {

    return (

      <LoadingState
        message="Loading model performance..."
      />

    );
  }


  /* ========================================
     ERROR STATE
  ======================================== */

  if (error || !report) {

    return (

      <ErrorState
        message={
          error ||
          "The model performance report is unavailable."
        }
        onRetry={refetch}
      />

    );
  }


  /* ========================================
     PREPARE REPORT DATA
  ======================================== */

  const overview =
    getPerformanceOverview(report);

  const dataset =
    report.dataset || {};

  const primaryModel =
    report.primary_model || {};

  const limitations =
    Array.isArray(report.limitations)
      ? report.limitations
      : [];


  const uncertainty = report.uncertainty || {};
  const percentage = (value) => Number.isFinite(value) ? formatPercentage(value, 4) : "N/A";
  const count = (value) => Number.isFinite(value) ? formatNumber(value) : "N/A";

  return (

    <div className="v2-performance-page">


      {/* =====================================
          PERFORMANCE HERO
      ===================================== */}

      <section className="v2-performance-hero">

        <div className="v2-performance-hero-content">

          <div className="v2-performance-eyebrow">

            <Activity size={16} />

            <span>
              MODEL EVALUATION
            </span>

          </div>


          <h1>Model Performance</h1>

          <p>
            Explore the evaluation results,
            classification metrics, model
            comparisons and disease-level
            limitations of MedPredict AI model {report.version || "N/A"}.
          </p>


          <div className="v2-performance-hero-tags">

            <span>

              <Database size={16} />

              {dataset.name || "DDXPlus"}

            </span>

            <span>

              <BrainCircuit size={16} />

              {overview.primaryModel}

            </span>

            <span>

              <ShieldCheck size={16} />

              Synthetic benchmark

            </span>

          </div>


          <div className="v2-performance-hero-actions">

            <button
              type="button"
              className="v2-secondary-button"
              onClick={refetch}
            >

              <RefreshCw size={18} />

              Refresh report

            </button>


            <Link
              to="/reliability"
              className="v2-primary-button"
            >

              View reliability

              <ArrowRight size={18} />

            </Link>

          </div>

        </div>


        <div className="v2-performance-hero-visual">

          <div className="v2-performance-hero-ring">

            <BarChart3 size={65} />

          </div>

          <span>Clean test accuracy</span>

          <strong>

            {formatPercentage(
              overview.accuracy, 4
            )}

          </strong>

          <p>

            {formatNumber(
              overview.testRecords
            )}

            {" "}evaluated records

          </p>

        </div>

      </section>


      {/* =====================================
          BENCHMARK INFORMATION
      ===================================== */}

      <div className="v2-performance-benchmark-notice">

        <Info size={23} />

        <div>

          <strong>
            Research benchmark evaluation
          </strong>

          <p>
            All performance results shown on
            this page are based on simulated
            DDXPlus records. They do not
            represent clinically validated
            diagnostic accuracy or live
            patient outcomes.
          </p>

        </div>

      </div>


      {/* =====================================
          1. PERFORMANCE OVERVIEW
      ===================================== */}

      <PerformanceOverview
        report={report}
      />


      {/* =====================================
          2. MODEL COMPARISON TABLE
      ===================================== */}

      <div className="v2-performance-benchmark-notice">
        <Info size={23} />
        <div>
          <strong>Benchmark scope</strong>
          <p>The five-model ensemble now uses {primaryModel.random_forest_trees ?? "N/A"} Random Forest trees. Unchanged comparison models retain their original clean-test results. Unavailable metrics are not measured for this release. Official unfiltered test accuracy: {percentage(report.performance?.official_test_accuracy)}. Calibration is disabled; historical calibration and percentage-masking experiments refer to V2.0.</p>
        </div>
      </div>

      <ModelComparisonTable
        report={report}
      />


      {/* =====================================
          3. MODEL ACCURACY CHART
      ===================================== */}

      <ModelAccuracyChart
        report={report}
      />


      {/* =====================================
          4. EVALUATION METRICS
      ===================================== */}

      <EvaluationMetricsChart
        report={report}
      />


      {/* =====================================
          5. PREDICTION OUTCOMES
      ===================================== */}

      <PredictionOutcomeChart
        report={report}
      />


      {/* =====================================
          6. DISEASE-WISE PERFORMANCE
      ===================================== */}

      <section className="v2-panel v2-performance-methodology">
        <div className="v2-performance-section-header">
          <div className="v2-performance-section-icon"><ShieldCheck size={25} /></div>
          <div><h2>Uncertainty evaluation</h2><p>Simulated threshold policy on the clean synthetic test dataset</p></div>
        </div>
        <div className="v2-methodology-grid">
          {[
            ["Coverage", percentage(uncertainty.coverage)],
            ["Accepted accuracy", percentage(uncertainty.accepted_accuracy)],
            ["Accepted predictions", count(uncertainty.accepted_predictions)],
            ["Withheld predictions", count(uncertainty.withheld_predictions)],
            ["Correct accepted", count(uncertainty.correct_accepted)],
            ["Incorrect accepted", count(uncertainty.incorrect_accepted)],
          ].map(([label, value]) => (
            <article className="v2-methodology-card" key={label}>
              <h3>{label}</h3><strong>{value}</strong>
            </article>
          ))}
        </div>
        <div className="v2-performance-information">
          <Info size={21} /><div><strong>Research limitations</strong><p>Accepted accuracy excludes withheld predictions. Thresholds are provisional and not clinically validated. This offline simulation uses unrounded scores; live decisions may differ near thresholds.</p></div>
        </div>
      </section>

      <DiseasePerformance
        report={report}
      />


      {/* =====================================
          EVALUATION METHODOLOGY
      ===================================== */}

      <section className="v2-panel v2-performance-methodology">

        <div className="v2-performance-section-header">

          <div className="v2-performance-section-icon">

            <BrainCircuit size={25} />

          </div>

          <div>

            <h2>Evaluation methodology</h2>

            <p>
              Model selection and final
              benchmark evaluation process.
            </p>

          </div>

        </div>


        <div className="v2-methodology-grid">

          <article className="v2-methodology-card">

            <span>01</span>

            <h3>Model training</h3>

            <strong>

              {formatNumber(
                overview.trainingRecords
              )}

            </strong>

            <p>
              Training records were used
              to fit the individual machine
              learning models.
            </p>

          </article>


          <article className="v2-methodology-card">

            <span>02</span>

            <h3>Model validation</h3>

            <strong>

              {formatNumber(
                overview.validationRecords
              )}

            </strong>

            <p>
              Clean validation records were
              used for model comparison,
              tuning and ensemble selection.
            </p>

          </article>


          <article className="v2-methodology-card">

            <span>03</span>

            <h3>Primary model selection</h3>

            <strong>

              {primaryModel.name || "N/A"}

            </strong>

            <p>

              Selection basis:{" "}

              {primaryModel.selection_basis ||
                "Validation performance"}

              .

            </p>

          </article>


          <article className="v2-methodology-card">

            <span>04</span>

            <h3>Final test evaluation</h3>

            <strong>

              {formatNumber(
                overview.testRecords
              )}

            </strong>

            <p>
              Held-out test records were
              evaluated after duplicate
              and overlap checks.
            </p>

          </article>

        </div>


        <div className="v2-performance-information">

          <ShieldCheck size={21} />

          <div>

            <strong>
              Evaluation integrity
            </strong>

            <p>
              The optimized model was selected using validation performance and local memory measurements. The clean test set was previously used for comparative research; it is not a new independent evaluation. Final test results were not used for additional model tuning.
            </p>

          </div>

        </div>

      </section>


      {/* =====================================
          MODEL LIMITATIONS
      ===================================== */}

      <section className="v2-panel v2-performance-limitations">

        <div className="v2-performance-section-header">

          <div className="v2-performance-section-icon">

            <Info size={25} />

          </div>

          <div>

            <h2>Model limitations</h2>

            <p>
              Important considerations when
              interpreting evaluation results.
            </p>

          </div>

        </div>


        {limitations.length > 0 ? (

          <div className="v2-limitations-list">

            {limitations.map(
              (limitation, index) => (

                <article
                  key={index}
                  className="v2-limitation-item"
                >

                  <Info size={19} />

                  <p>{limitation}</p>

                </article>

              )
            )}

          </div>

        ) : (

          <p>
            Detailed limitations are not
            available in the current report.
            This model is intended for
            educational research only.
          </p>

        )}


        <Link
          to="/reliability"
          className="v2-performance-text-link"
        >

          Explore robustness and reliability

          <ArrowRight size={17} />

        </Link>

      </section>


      {/* =====================================
          PERFORMANCE FOOTER
      ===================================== */}

      <div className="v2-performance-footer">

        <div>

          <span>Model version</span>

          <strong>

            {report.version || "N/A"}

          </strong>

        </div>


        <div>

          <span>Evaluation dataset</span>

          <strong>

            {dataset.name || "N/A"}

          </strong>

        </div>


        <div>

          <span>Primary model</span>

          <strong>

            {overview.primaryModel}

          </strong>

        </div>


        <div>

          <span>Project type</span>

          <strong>
            Educational research
          </strong>

        </div>

      </div>


    </div>

  );
}
