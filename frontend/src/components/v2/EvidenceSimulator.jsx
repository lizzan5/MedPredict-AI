
import { useState } from "react";

import {
  SlidersHorizontal,
  Target,
  Activity,
  Database,
  CheckCircle,
  XCircle,
  TrendingDown,
  RotateCcw,
  Info,
  Layers,
} from "lucide-react";

import {
  getRobustnessModels,
  getModelRobustness,
  getPrimaryModelName,
  getEvidenceSimulation,
  formatPercentage,
  formatNumber,
  formatDecimal,
  isValidNumber,
} from "../../utils/reliabilityUtils";


/* ========================================
   ACCURACY GAUGE
======================================== */

function AccuracyGauge({ accuracy }) {

  const valid =

    isValidNumber(accuracy) &&
    accuracy >= 0 &&
    accuracy <= 1;

  const percentage =
    valid ? accuracy * 100 : 0;

  const color =

    percentage >= 95

      ? "#2dd4bf"

      : percentage >= 80

        ? "#f59e0b"

        : "#ef4444";


  return (

    <div className="v2-simulator-gauge">

      <svg
        viewBox="0 0 300 180"
        width="100%"
        role="img"
        aria-label={
          `Benchmark accuracy: ${formatPercentage(accuracy)}`
        }
      >

        {/* BACKGROUND TRACK */}

        <path
          d="M 40 145 A 110 110 0 0 1 260 145"
          fill="none"
          stroke="#263449"
          strokeWidth="20"
          strokeLinecap="round"
        />


        {/* ACCURACY ARC */}

        {valid && percentage > 0 && (

          <path
            d="M 40 145 A 110 110 0 0 1 260 145"
            fill="none"
            stroke={color}
            strokeWidth="20"
            strokeLinecap="round"
            pathLength="100"
            strokeDasharray={`${percentage} 100`}
            style={{
              transition:
                "stroke-dasharray 0.4s ease",
            }}
          />

        )}


        {/* ACCURACY VALUE */}

        <text
          x="150"
          y="112"
          textAnchor="middle"
          fontSize="32"
          fontWeight="700"
          fill={valid ? color : "#94a3b8"}
        >

          {formatPercentage(accuracy, 2)}

        </text>


        <text
          x="150"
          y="135"
          textAnchor="middle"
          fontSize="12"
          fill="#94a3b8"
        >

          Benchmark accuracy

        </text>


        <text
          x="40"
          y="175"
          textAnchor="middle"
          fontSize="11"
          fill="#94a3b8"
        >

          0%

        </text>


        <text
          x="260"
          y="175"
          textAnchor="middle"
          fontSize="11"
          fill="#94a3b8"
        >

          100%

        </text>

      </svg>

    </div>

  );

}


/* ========================================
   METRIC PROGRESS BAR
======================================== */

function SimulatorMetricBar({
  label,
  value,
  color,
}) {

  const valid =

    isValidNumber(value) &&
    value >= 0 &&
    value <= 1;

  const percentage =
    valid ? value * 100 : 0;


  return (

    <div className="v2-simulator-metric-bar">

      <div className="v2-simulator-metric-heading">

        <span>{label}</span>

        <strong>

          {formatPercentage(value, 3)}

        </strong>

      </div>


      <div
        className="v2-simulator-metric-track"
        role={valid ? "progressbar" : undefined}
        aria-label={label}
        aria-valuemin={valid ? 0 : undefined}
        aria-valuemax={valid ? 100 : undefined}
        aria-valuenow={valid ? percentage : undefined}
        style={{
          height: 10,
          borderRadius: 8,
          backgroundColor: "#263449",
          overflow: "hidden",
        }}
      >

        <div
          className="v2-simulator-metric-fill"
          style={{
            width: `${percentage}%`,
            height: "100%",
            backgroundColor: color,
            borderRadius: 8,
            transition: "width 0.4s ease",
          }}
        />

      </div>

    </div>

  );

}


/* ========================================
   SIMULATOR STATISTIC CARD
======================================== */

function SimulatorStat({
  icon: Icon,
  label,
  value,
  description,
  tone = "default",
}) {

  return (

    <article
      className={`v2-simulator-stat v2-simulator-stat-${tone}`}
    >

      <div className="v2-simulator-stat-icon">

        <Icon size={23} />

      </div>

      <span>{label}</span>

      <strong>{value}</strong>

      <p>{description}</p>

    </article>

  );

}


/* ========================================
   MAIN EVIDENCE SIMULATOR
======================================== */

export default function EvidenceSimulator({
  report,
}) {

  const models =
    getRobustnessModels(report);

  const primaryModel =
    getPrimaryModelName(report);


  const defaultModel =

    models.includes(primaryModel)

      ? primaryModel

      : models[0] || "";


  const [selectedModel, setSelectedModel] =
    useState("");

  const [selectedLevel, setSelectedLevel] =
    useState(50);


  /* ========================================
     RESOLVE AVAILABLE MODEL
  ======================================== */

  const activeModel =

    models.includes(selectedModel)

      ? selectedModel

      : defaultModel;


  const modelRecords =
    getModelRobustness(report, activeModel);


  const evidenceLevels = [

    ...new Set(

      modelRecords.map(
        (record) => record.evidenceLevel
      )

    ),

  ].sort((a, b) => a - b);


  const activeLevel =

    evidenceLevels.includes(selectedLevel)

      ? selectedLevel

      : evidenceLevels.includes(50)

        ? 50

        : evidenceLevels[
            evidenceLevels.length - 1
          ];


  /* ========================================
     RETRIEVE STORED BENCHMARK RESULTS
  ======================================== */

  const simulation = getEvidenceSimulation(

    report,

    activeModel,

    activeLevel

  );


  /* ========================================
     RESET SIMULATOR
  ======================================== */

  function resetSimulator() {

    setSelectedModel(defaultModel);

    setSelectedLevel(50);

  }


  /* ========================================
     PERFORMANCE METRICS
  ======================================== */

  const metricBars = simulation

    ? [

        {

          label: "Top-1 accuracy",

          value: simulation.accuracy,

          color: "#2dd4bf",

        },

        {

          label: "Macro F1-score",

          value: simulation.macroF1,

          color: "#a78bfa",

        },

        {

          label: "Top-3 accuracy",

          value: simulation.top3Accuracy,

          color: "#60a5fa",

        },

        {

          label: "Top-5 accuracy",

          value: simulation.top5Accuracy,

          color: "#22c55e",

        },

      ]

    : [];


  /* ========================================
     STATISTIC CARDS
  ======================================== */

  const statistics = simulation

    ? [

        {

          icon: Database,

          label: "Test records",

          value: formatNumber(
            simulation.totalRecords
          ),

          description:
            "Synthetic robustness test records.",

        },

        {

          icon: CheckCircle,

          label: "Correct predictions",

          value: formatNumber(
            simulation.correctPredictions
          ),

          description:
            "Correct raw top-1 classifications.",

          tone: "success",

        },

        {

          icon: XCircle,

          label: "Incorrect predictions",

          value: formatNumber(
            simulation.incorrectPredictions
          ),

          description:
            "Raw classification errors before withholding.",

          tone: "danger",

        },

        {

          icon: TrendingDown,

          label: "Accuracy degradation",

          value:

            isValidNumber(simulation.accuracyDrop)

              ? `${formatDecimal(
                  simulation.accuracyDrop,
                  3
                )} pp`

              : "N/A",

          description:
            "Difference from the model's full-evidence baseline.",

          tone: "warning",

        },

        {

          icon: Target,

          label: "Accuracy retention",

          value:

            isValidNumber(simulation.accuracyRetention)

              ? `${formatDecimal(
                  simulation.accuracyRetention,
                  2
                )}%`

              : "N/A",

          description:
            "Accuracy retained relative to the full-evidence baseline.",

        },

        {

          icon: Layers,

          label: "Actual retained evidence",

          value:

            isValidNumber(simulation.actualEvidenceLevel)

              ? `${formatDecimal(
                  simulation.actualEvidenceLevel,
                  4
                )}%`

              : "N/A",

          description:
            "Measured evidence retention after experimental masking.",

        },

      ]

    : [];


  return (

    <section className="v2-panel v2-evidence-simulator">


      {/* =====================================
          SECTION HEADER
      ===================================== */}

      <div className="v2-reliability-section-header">

        <div className="v2-reliability-section-icon">

          <SlidersHorizontal size={25} />

        </div>

        <div>

          <h2>Interactive evidence simulator</h2>

          <p>
            Explore how model performance changes
            across previously evaluated evidence
            availability levels.
          </p>

        </div>

      </div>


      {/* =====================================
          SIMULATOR CONTROLS
      ===================================== */}

      <div className="v2-simulator-controls">

        <div className="v2-reliability-control-group">

          <label htmlFor="simulator-model">

            Select model configuration

          </label>

          <select
            id="simulator-model"
            value={activeModel}
            disabled={models.length === 0}
            onChange={(event) =>
              setSelectedModel(event.target.value)
            }
          >

            {models.length === 0 && (

              <option value="">

                No models available

              </option>

            )}

            {models.map((model) => (

              <option
                key={model}
                value={model}
              >

                {model}

                {model === primaryModel
                  ? " (Primary)"
                  : ""}

              </option>

            ))}

          </select>

        </div>


        <button
          type="button"
          className="v2-secondary-button"
          onClick={resetSimulator}
          disabled={models.length === 0}
        >

          <RotateCcw size={17} />

          Reset simulator

        </button>

      </div>


      {/* =====================================
          EVIDENCE LEVEL SELECTOR
      ===================================== */}

      <div className="v2-simulator-evidence-selector">

        <div className="v2-simulator-evidence-heading">

          <div>

            <h3>Target evidence availability</h3>

            <p>
              Select an evaluated masking level.
            </p>

          </div>

          <strong>

            {isValidNumber(activeLevel)

              ? `${activeLevel}%`

              : "N/A"}

          </strong>

        </div>


        <div
          className="v2-simulator-level-buttons"
          role="group"
          aria-label="Target evidence availability"
        >

          {evidenceLevels.map((level) => (

            <button
              key={level}
              type="button"
              aria-pressed={activeLevel === level}
              className={
                `v2-simulator-level-button ${
                  activeLevel === level
                    ? "v2-simulator-level-active"
                    : ""
                }`
              }
              onClick={() => setSelectedLevel(level)}
            >

              {level}%

            </button>

          ))}

        </div>

        <div className="v2-simulator-level-labels">

          <span>Less available evidence</span>

          <span>More available evidence</span>

        </div>

      </div>


      {/* =====================================
          SIMULATION RESULTS
      ===================================== */}

      {simulation ? (

        <>

          <div
            className="v2-simulator-results-header"
            aria-live="polite"
          >

            <div>

              <span>Selected benchmark configuration</span>

              <h3>{simulation.modelName}</h3>

            </div>

            <span className="v2-simulator-benchmark-label">

              Stored benchmark results

            </span>

          </div>


          <div className="v2-simulator-results-grid">


            {/* ACCURACY GAUGE */}

            <div className="v2-simulator-gauge-card">

              <h3>Top-1 accuracy</h3>

              <AccuracyGauge
                accuracy={simulation.accuracy}
              />

              <p>

                At {simulation.evidenceLevel}%
                {" "}target evidence availability

              </p>

            </div>


            {/* PERFORMANCE BARS */}

            <div className="v2-simulator-metrics-card">

              <h3>Evaluation metrics</h3>

              {metricBars.map((metric) => (

                <SimulatorMetricBar
                  key={metric.label}
                  label={metric.label}
                  value={metric.value}
                  color={metric.color}
                />

              ))}

            </div>

          </div>


          {/* STATISTIC CARDS */}

          <div className="v2-simulator-statistics-grid">

            {statistics.map((statistic) => (

              <SimulatorStat
                key={statistic.label}
                {...statistic}
              />

            ))}

          </div>


          {/* TARGET VS ACTUAL EVIDENCE */}

          <div className="v2-simulator-retention">

            <h3>Evidence retention comparison</h3>

            <SimulatorMetricBar

              label="Target evidence availability"

              value={
                isValidNumber(simulation.evidenceLevel)

                  ? simulation.evidenceLevel / 100

                  : null
              }

              color="#94a3b8"

            />


            <SimulatorMetricBar

              label="Actual retained evidence"

              value={
                isValidNumber(simulation.actualEvidenceLevel)

                  ? simulation.actualEvidenceLevel / 100

                  : null
              }

              color="#0d9488"

            />

            <p>
              Actual retained evidence can differ
              from the target because evidence
              groups are discrete.
            </p>

          </div>

        </>

      ) : (

        <div className="v2-reliability-empty">

          <Activity size={38} />

          <h3>Simulation results unavailable</h3>

          <p>
            No stored benchmark result is available
            for this configuration.
          </p>

        </div>

      )}


      {/* =====================================
          IMPORTANT LIMITATIONS
      ===================================== */}

      <div className="v2-reliability-information">

        <Info size={22} />

        <div>

          <strong>
            Understanding this simulator
          </strong>

          <p>
            This interactive tool retrieves stored
            results from the incomplete-evidence
            benchmark. It does not perform live
            model inference.
          </p>

          <p>
            Only previously evaluated evidence
            availability levels can be selected.
            Untested results are not interpolated
            or estimated.
          </p>

          <p>
            The displayed metrics represent raw
            classification performance before
            applying prediction withholding.
          </p>

          <p>
            These synthetic benchmark results
            cannot determine an individual
            patient's diagnostic accuracy or
            establish clinical reliability.
          </p>

        </div>

      </div>


    </section>

  );

}
