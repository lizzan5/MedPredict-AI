
import {
  CheckCircle,
  XCircle,
  Target,
  Database,
  PieChart as PieChartIcon,
  Info,
} from "lucide-react";

import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

import {
  getPredictionOutcomeData,
  getOutcomeSummary,
  formatPercentage,
  formatNumber,
} from "../../utils/performanceUtils";


/* ========================================
   CUSTOM OUTCOME TOOLTIP
======================================== */

function OutcomeTooltip({
  active,
  payload,
  total,
}) {

  if (!active || !payload?.length) {
    return null;
  }

  const item = payload[0].payload;

  const percentage =
    total > 0
      ? item.value / total
      : null;

  return (

    <div className="v2-performance-tooltip">

      <h4>{item.name}</h4>

      <div className="v2-tooltip-row">

        <span>Records</span>

        <strong>
          {formatNumber(item.value)}
        </strong>

      </div>

      <div className="v2-tooltip-row">

        <span>Percentage</span>

        <strong>
          {formatPercentage(percentage, 4)}
        </strong>

      </div>

    </div>

  );
}


/* ========================================
   OUTCOME METRIC CARD
======================================== */

function OutcomeMetric({
  icon: Icon,
  label,
  value,
  description,
  tone = "default",
}) {

  return (

    <article
      className={`v2-outcome-metric v2-outcome-metric-${tone}`}
    >

      <div className="v2-outcome-metric-icon">

        <Icon size={23} />

      </div>

      <span>{label}</span>

      <strong>{value}</strong>

      <p>{description}</p>

    </article>

  );
}


/* ========================================
   MAIN PREDICTION OUTCOME CHART
======================================== */

export default function PredictionOutcomeChart({
  report,
}) {

  const chartData =
    getPredictionOutcomeData(report);

  const summary =
    getOutcomeSummary(report);

  const hasData =
    chartData.length === 2 &&
    summary.total > 0;


  /* ========================================
     OUTCOME METRIC CONFIGURATION
  ======================================== */

  const metrics = [

    {
      icon: Database,
      label: "Total test records",
      value: formatNumber(summary.total),
      description:
        "Evaluated clean synthetic test records",
      tone: "default",
    },

    {
      icon: CheckCircle,
      label: "Correct predictions",
      value: formatNumber(summary.correct),
      description: formatPercentage(
        summary.accuracy, 4
      ) + " of evaluated records",
      tone: "success",
    },

    {
      icon: XCircle,
      label: "Incorrect predictions",
      value: formatNumber(summary.incorrect),
      description: formatPercentage(
        summary.errorRate, 4
      ) + " of evaluated records",
      tone: "danger",
    },

    {
      icon: Target,
      label: "Error rate",
      value: formatPercentage(
        summary.errorRate, 4
      ),
      description:
        "Incorrect predictions divided by total records",
      tone: "warning",
    },

  ];


  return (

    <section className="v2-panel v2-prediction-outcomes">

      {/* SECTION HEADER */}

      <div className="v2-performance-section-header">

        <div className="v2-performance-section-icon">

          <PieChartIcon size={25} />

        </div>

        <div>

          <h2>Prediction outcomes</h2>

          <p>
            Distribution of correct and incorrect
            benchmark predictions.
          </p>

        </div>

      </div>


      {/* OUTCOME METRIC CARDS */}

      <div className="v2-outcome-metrics-grid">

        {metrics.map((metric) => (

          <OutcomeMetric
            key={metric.label}
            {...metric}
          />

        ))}

      </div>


      {/* DOUGHNUT CHART */}

      {hasData ? (

        <div className="v2-outcome-chart-layout">

          <div
            className="v2-outcome-chart-container"
            role="region"
            aria-label="Correct and incorrect prediction distribution"
          >

            <div
              className="v2-outcome-chart"
              style={{
                width: "100%",
                height: 320,
                position: "relative",
              }}
            >

              <ResponsiveContainer
                width="100%"
                height="100%"
              >

                <PieChart>

                  <Pie
                    data={chartData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius="65%"
                    outerRadius="88%"
                    startAngle={90}
                    endAngle={-270}
                    paddingAngle={0}
                    minAngle={0}
                    stroke="none"
                    animationDuration={800}
                  >

                    {chartData.map((item) => (

                      <Cell
                        key={item.name}
                        fill={item.color}
                      />

                    ))}

                  </Pie>


                  <Tooltip
                    content={
                      <OutcomeTooltip
                        total={summary.total}
                      />
                    }
                  />

                </PieChart>

              </ResponsiveContainer>


              {/* DOUGHNUT CENTER LABEL */}

              <div
                className="v2-outcome-chart-center"
                style={{
                  position: "absolute",
                  top: "50%",
                  left: "50%",
                  transform: "translate(-50%, -50%)",
                  pointerEvents: "none",
                  textAlign: "center",
                }}
              >

                <span>Test accuracy</span>

                <strong>

                  {formatPercentage(
                    summary.accuracy, 2
                  )}

                </strong>

                <p>
                  Clean test dataset
                </p>

              </div>

            </div>

          </div>


          {/* CHART LEGEND */}

          <div className="v2-outcome-legend">

            {chartData.map((item) => (

              <article
                key={item.name}
                className="v2-outcome-legend-item"
              >

                <div className="v2-outcome-legend-heading">

                  <span
                    className="v2-outcome-legend-dot"
                    style={{
                      backgroundColor: item.color,
                    }}
                  />

                  <h3>{item.name}</h3>

                </div>

                <strong>

                  {formatNumber(item.value)}

                </strong>

                <p>

                  {formatPercentage(
                    item.value / summary.total,
                    4
                  )}

                  {" "}of evaluated records

                </p>


                <div className="v2-outcome-legend-track">

                  <div
                    className="v2-outcome-legend-fill"
                    style={{
                      width: `${
                        item.value /
                        summary.total *
                        100
                      }%`,
                      backgroundColor: item.color,
                    }}
                  />

                </div>

              </article>

            ))}

          </div>

        </div>

      ) : (

        <div className="v2-comparison-empty">

          <PieChartIcon size={35} />

          <h3>No prediction outcome data</h3>

          <p>
            Valid prediction counts could not
            be found in the model report.
          </p>

        </div>

      )}


      {/* ACCURACY AND ERROR DISTRIBUTION */}

      {hasData && (

        <div className="v2-outcome-distribution">

          <h3>Prediction distribution</h3>

          <div
            className="v2-outcome-distribution-track"
            role="img"
            aria-label={`Correct predictions: ${
              formatPercentage(summary.accuracy, 4)
            }, incorrect predictions: ${
              formatPercentage(summary.errorRate, 4)
            }`}
            style={{
              display: "flex",
              overflow: "hidden",
              height: 14,
              borderRadius: 8,
            }}
          >

            <div
              className="v2-outcome-correct-fill"
              style={{
                width: `${summary.accuracy * 100}%`,
                backgroundColor: "#0d9488",
              }}
            />

            <div
              className="v2-outcome-incorrect-fill"
              style={{
                width: `${summary.errorRate * 100}%`,
                backgroundColor: "#ef4444",
              }}
            />

          </div>


          <div className="v2-outcome-distribution-labels">

            <span>

              Correct:{" "}

              {formatPercentage(
                summary.accuracy, 4
              )}

            </span>

            <span>

              Incorrect:{" "}

              {formatPercentage(
                summary.errorRate, 4
              )}

            </span>

          </div>

        </div>

      )}


      {/* RESEARCH LIMITATIONS */}

      <div className="v2-performance-information">

        <Info size={21} />

        <div>

          <strong>
            Understanding prediction outcomes
          </strong>

          <p>
            A correct prediction means the model's
            highest-ranked disease category matches
            the reference category in the dataset.
          </p>

          <p>
            An incorrect prediction means the
            highest-ranked category differs from
            the reference category.
          </p>

          <p>
            The chart represents actual proportions
            without artificially enlarging the
            incorrect prediction segment.
          </p>

          <p>
            These counts describe offline evaluation
            on simulated DDXPlus records. They are
            not live user prediction statistics or
            clinically validated diagnostic outcomes.
          </p>

        </div>

      </div>

    </section>

  );
}
