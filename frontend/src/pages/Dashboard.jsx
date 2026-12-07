
import { Link } from "react-router-dom";

import {
  Activity,
  ArrowRight,
  BrainCircuit,
  HeartPulse,
  Database,
  Target,
  ClipboardList,
  Layers,
  ShieldCheck,
  BarChart3,
  CheckCircle,
  AlertTriangle,
} from "lucide-react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

import MetricCard from "../components/v2/MetricCard";
import LoadingState from "../components/v2/LoadingState";
import ErrorState from "../components/v2/ErrorState";

import useApi from "../hooks/useApi";

import { getPerformance } from "../services/apiV2";

import {
  formatPercentage,
  formatNumber,
  formatDecimal,
} from "../utils/formatters";

import "../styles/dashboard.css";

export default function Dashboard() {
  const {
    data: report,
    loading,
    error,
    refetch,
  } = useApi(getPerformance);

  if (loading) {
    return (
      <LoadingState
        message="Loading research dashboard..."
      />
    );
  }

  if (error || !report) {
    return (
      <ErrorState
        message={error || "Model report unavailable."}
        onRetry={refetch}
      />
    );
  }

  const dataset = report.dataset;
  const performance = report.performance;
  const primaryModel = report.primary_model;
  const calibration = report.calibration;

  const modelNames = primaryModel.components || [];
  const modelWeights = primaryModel.weights || [];

  const chartData = (
    report.model_comparison || []
  ).map((item) => ({
    name: item.model,
    Accuracy: Number(
      (item.accuracy * 100).toFixed(4)
    ),
  }));

  const metrics = [
    {
      icon: Target,
      label: "Benchmark accuracy",
      value: formatPercentage(
        performance.clean_test_accuracy
      ),
      description: "Clean synthetic test dataset",
    },
    {
      icon: HeartPulse,
      label: "Disease categories",
      value: formatNumber(
        dataset.disease_categories
      ),
      description: "Supported classification labels",
    },
    {
      icon: ClipboardList,
      label: "Evidence categories",
      value: formatNumber(
        dataset.evidence_categories
      ),
      description: "Symptoms and medical antecedents",
    },
    {
      icon: Database,
      label: "Clean test records",
      value: formatNumber(
        dataset.clean_test_records
      ),
      description: "Held-out benchmark evaluation",
    },
    {
      icon: BrainCircuit,
      label: "Ensemble models",
      value: modelNames.length,
      description: "Weighted soft voting",
    },
    {
      icon: Layers,
      label: "Encoded features",
      value: formatNumber(
        dataset.encoded_features
      ),
      description: "Machine learning input dimensions",
    },
  ];

  return (
    <div className="v2-dashboard">

      {/* HERO SECTION */}

      <section className="v2-dashboard-hero">
        <div className="v2-hero-content">

          <span className="v2-eyebrow">
            ADVANCED MACHINE LEARNING PLATFORM
          </span>

          <h1>
            Intelligence meets
            <span> healthcare research.</span>
          </h1>

          <p>
            Explore evidence-based disease
            classification using advanced
            ensemble learning, probability
            analysis and uncertainty handling.
          </p>

          <div className="v2-hero-actions">
            <Link
              to="/prediction"
              className="v2-primary-button"
            >
              Start analysis
              <ArrowRight size={18} />
            </Link>

            <Link
              to="/performance"
              className="v2-secondary-button"
            >
              <BarChart3 size={18} />
              View performance
            </Link>
          </div>
        </div>

        <div
          className="v2-hero-visual"
          aria-hidden="true"
        >
          <div className="v2-hero-ring ring-one" />
          <div className="v2-hero-ring ring-two" />
          <div className="v2-hero-ring ring-three" />

          <BrainCircuit size={105} />
        </div>
      </section>

      {/* STATISTICS */}

      <section className="v2-metrics-grid">
        {metrics.map((metric) => (
          <MetricCard
            key={metric.label}
            {...metric}
          />
        ))}
      </section>

      {/* MODEL ARCHITECTURE */}

      <div className="v2-dashboard-two-column">

        <section className="v2-panel">

          <div className="v2-section-heading">
            <BrainCircuit size={23} />

            <div>
              <h2>Ensemble architecture</h2>
              <p>Five-model weighted soft voting</p>
            </div>
          </div>

          <div className="v2-ensemble-list">

            {modelNames.map((name, index) => {
              const weight =
                modelWeights[index] ?? 0;

              return (
                <div
                  className="v2-ensemble-row"
                  key={name}
                >
                  <div className="v2-ensemble-label">
                    <span>{name}</span>

                    <strong>
                      {formatPercentage(weight, 0)}
                    </strong>
                  </div>

                  <div className="v2-weight-track">
                    <div
                      className="v2-weight-fill"
                      style={{
                        width: `${weight * 100}%`,
                      }}
                    />
                  </div>
                </div>
              );
            })}

          </div>

          <div className="v2-ensemble-output">
            <Activity size={22} />

            <div>
              <strong>{primaryModel.name}</strong>
              <p>{primaryModel.method}</p>
            </div>
          </div>
        </section>

        {/* PERFORMANCE SUMMARY */}

        <section className="v2-panel">

          <div className="v2-section-heading">
            <Target size={23} />

            <div>
              <h2>Evaluation summary</h2>
              <p>Clean test benchmark results</p>
            </div>
          </div>

          <div className="v2-summary-list">
            {[
              [
                "Accuracy",
                formatPercentage(
                  performance.clean_test_accuracy,
                  4
                ),
              ],
              [
                "Macro precision",
                formatPercentage(
                  performance.macro_precision,
                  4
                ),
              ],
              [
                "Macro recall",
                formatPercentage(
                  performance.macro_recall,
                  4
                ),
              ],
              [
                "Macro F1-score",
                formatPercentage(
                  performance.macro_f1,
                  4
                ),
              ],
              [
                "Top-3 accuracy",
                formatPercentage(
                  performance.top3_accuracy
                ),
              ],
              [
                "Top-5 accuracy",
                formatPercentage(
                  performance.top5_accuracy
                ),
              ],
            ].map(([label, value]) => (
              <div
                className="v2-summary-row"
                key={label}
              >
                <span>{label}</span>
                <strong>{value}</strong>
              </div>
            ))}
          </div>

          <div className="v2-prediction-counts">

            <div className="v2-correct-count">
              <CheckCircle size={19} />

              <strong>
                {formatNumber(
                  performance.correct_predictions
                )}
              </strong>

              <span>Correct</span>
            </div>

            <div className="v2-incorrect-count">
              <AlertTriangle size={19} />

              <strong>
                {formatNumber(
                  performance.incorrect_predictions
                )}
              </strong>

              <span>Incorrect</span>
            </div>

          </div>
        </section>
      </div>

      {/* MODEL COMPARISON CHART */}

      <section className="v2-panel">

        <div className="v2-section-heading">
          <BarChart3 size={23} />

          <div>
            <h2>Model comparison</h2>

            <p>
              Accuracy across evaluated models
              on the clean synthetic test dataset
            </p>
          </div>
        </div>

        <div className="v2-dashboard-chart">

          <ResponsiveContainer
            width="100%"
            height="100%"
          >
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{
                top: 10,
                right: 25,
                left: 10,
                bottom: 10,
              }}
            >
              <CartesianGrid
                stroke="#263449"
                strokeDasharray="3 3"
              />

              <XAxis
                type="number"
                domain={[0, 100]}
                unit="%"
                stroke="#94a3b8"
                fontSize={12}
              />

              <YAxis
                type="category"
                dataKey="name"
                width={150}
                stroke="#94a3b8"
                fontSize={11}
              />

              <Tooltip
                cursor={{
                  fill: "rgba(45,212,191,0.06)",
                }}
                contentStyle={{
                  background: "#111d30",
                  border: "1px solid #263449",
                  borderRadius: "10px",
                  color: "#f8fafc",
                }}
                labelStyle={{
                  color: "#f8fafc",
                }}
                formatter={(value) => [
                  `${Number(value).toFixed(4)}%`,
                  "Accuracy",
                ]}
              />

              <Bar
                dataKey="Accuracy"
                fill="#14b8a6"
                radius={[0, 5, 5, 0]}
                barSize={20}
              />
            </BarChart>
          </ResponsiveContainer>

        </div>

        <p className="v2-chart-note">
          Accuracy differences between models
          are small. Hover over each bar to
          view its exact benchmark accuracy.
        </p>

        <Link
          to="/performance"
          className="v2-text-link"
        >
          Explore detailed performance
          <ArrowRight size={17} />
        </Link>

      </section>

      {/* RELIABILITY AND CALIBRATION */}

      <div className="v2-dashboard-two-column">

        <section className="v2-panel">

          <div className="v2-section-heading">
            <ShieldCheck size={23} />

            <div>
              <h2>Uncertainty-aware inference</h2>
              <p>Conservative output handling</p>
            </div>
          </div>

          <div className="v2-safety-features">
            {[
              "Minimum evidence requirement",
              "Model agreement assessment",
              "Prediction score margin",
              "Normalized entropy assessment",
              "Withholding uncertain predictions",
            ].map((feature) => (
              <div key={feature}>
                <CheckCircle size={17} />
                <span>{feature}</span>
              </div>
            ))}
          </div>

          <p className="v2-chart-note">
            These safeguards use provisional
            research thresholds. They have not
            been clinically validated.
          </p>

          <Link
            to="/reliability"
            className="v2-text-link"
          >
            Explore model reliability
            <ArrowRight size={17} />
          </Link>

        </section>

        <section className="v2-panel">

          <div className="v2-section-heading">
            <Activity size={23} />

            <div>
              <h2>Calibration research</h2>
              <p>
                Full-evidence experimental results
              </p>
            </div>
          </div>

          <div className="v2-summary-list">

            <div className="v2-summary-row">
              <span>Original log loss</span>

              <strong>
                {formatDecimal(
                  calibration.original_log_loss,
                  6
                )}
              </strong>
            </div>

            <div className="v2-summary-row">
              <span>Calibrated log loss</span>

              <strong>
                {formatDecimal(
                  calibration.calibrated_log_loss,
                  6
                )}
              </strong>
            </div>

            <div className="v2-summary-row">
              <span>Original ECE</span>

              <strong>
                {formatPercentage(
                  calibration.original_ece,
                  4
                )}
              </strong>
            </div>

            <div className="v2-summary-row">
              <span>Calibrated ECE</span>

              <strong>
                {formatPercentage(
                  calibration.calibrated_ece,
                  4
                )}
              </strong>
            </div>

          </div>

          <div className="v2-calibration-notice">
            <AlertTriangle size={19} />

            <p>
              Calibration is disabled in live
              predictions because real input
              completeness is unknown.
            </p>
          </div>

        </section>
      </div>
    </div>
  );
}
