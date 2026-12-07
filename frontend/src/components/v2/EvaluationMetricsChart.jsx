
import {
  Activity,
  Target,
  Info,
  Layers,
  BarChart3,
} from "lucide-react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  LabelList,
} from "recharts";

import {
  getEvaluationMetricsData,
  getPerformanceOverview,
  formatPercentage,
  getPrimaryModelName,
} from "../../utils/performanceUtils";


/* ========================================
   METRIC DESCRIPTIONS
======================================== */

const METRIC_DESCRIPTIONS = {
  Accuracy:
    "Proportion of correctly classified test records.",

  "Macro Precision":
    "Average precision across all disease categories.",

  "Macro Recall":
    "Average recall across all disease categories.",

  "Macro F1-score":
    "Average class-level harmonic mean of precision and recall.",

  "Weighted F1-score":
    "F1-score weighted by the number of records in each category.",

  "Top-3 Accuracy":
    "Reference disease category appears within the top three rankings.",

  "Top-5 Accuracy":
    "Reference disease category appears within the top five rankings.",
};


/* ========================================
   CUSTOM TOOLTIP
======================================== */

function EvaluationTooltip({
  active,
  payload,
}) {

  if (!active || !payload?.length) {
    return null;
  }

  const metric = payload[0].payload;

  return (

    <div className="v2-performance-tooltip">

      <h4>{metric.name}</h4>

      <div className="v2-tooltip-row">

        <span>Reported value</span>

        <strong>
          {metric.value.toFixed(4)}%
        </strong>

      </div>

      <p>
        {METRIC_DESCRIPTIONS[metric.name]}
      </p>

    </div>

  );
}


/* ========================================
   MAIN EVALUATION METRICS COMPONENT
======================================== */

export default function EvaluationMetricsChart({
  report,
}) {

  const chartData =
    getEvaluationMetricsData(report);

  const overview =
    getPerformanceOverview(report);

  const primaryModel =
    getPrimaryModelName(report);


  return (

    <section className="v2-panel v2-evaluation-metrics">

      {/* SECTION HEADER */}

      <div className="v2-performance-section-header">

        <div className="v2-performance-section-icon">

          <Activity size={25} />

        </div>

        <div>

          <h2>Evaluation metrics</h2>

          <p>
            Detailed classification performance
            of the selected primary model.
          </p>

        </div>

      </div>


      {/* PRIMARY MODEL LABEL */}

      <div className="v2-evaluation-model-label">

        <Target size={19} />

        <div>

          <span>Evaluated model</span>

          <strong>{primaryModel}</strong>

        </div>

      </div>


      {/* METRICS CHART */}

      {chartData.length > 0 ? (

        <div
          className="v2-evaluation-chart-container"
          role="region"
          aria-label="Primary model evaluation metrics chart"
          style={{
            height: Math.max(
              360,
              chartData.length * 48 + 70
            ),
          }}
        >

          <ResponsiveContainer
            width="100%"
            height="100%"
          >

            <BarChart
              data={chartData}
              layout="vertical"
              margin={{
                top: 15,
                right: 85,
                bottom: 20,
                left: 5,
              }}
            >

              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#263449"
                horizontal={false}
              />

              <XAxis
                type="number"
                domain={[0, 100]}
                ticks={[0, 25, 50, 75, 100]}
                tick={{
                  fill: "#94a3b8",
                  fontSize: 11,
                }}
                tickLine={false}
                axisLine={{
                  stroke: "#334155",
                }}
                tickFormatter={(value) =>
                  `${value}%`
                }
              />

              <YAxis
                type="category"
                dataKey="name"
                width={130}
                interval={0}
                tick={{
                  fill: "#cbd5e1",
                  fontSize: 11,
                }}
                axisLine={false}
                tickLine={false}
              />

              <Tooltip
                cursor={{
                  fill: "rgba(148, 163, 184, 0.08)",
                }}
                content={<EvaluationTooltip />}
              />

              <Bar
                dataKey="value"
                name="Evaluation score"
                barSize={24}
                radius={[0, 5, 5, 0]}
                animationDuration={700}
              >

                {chartData.map((metric) => (

                  <Cell
                    key={metric.name}
                    fill={metric.color}
                  />

                ))}

                <LabelList
                  dataKey="value"
                  position="right"
                  fill="#e2e8f0"
                  fontSize={11}
                  formatter={(value) =>
                    typeof value === "number"
                      ? `${value.toFixed(4)}%`
                      : "N/A"
                  }
                />

              </Bar>

            </BarChart>

          </ResponsiveContainer>

        </div>

      ) : (

        <div className="v2-comparison-empty">

          <BarChart3 size={35} />

          <h3>No evaluation data available</h3>

          <p>
            Evaluation metrics could not be
            found in the model report.
          </p>

        </div>

      )}


      {/* METRIC DETAILS */}

      <div className="v2-evaluation-metric-list">

        {chartData.map((metric) => (

          <article
            key={metric.name}
            className="v2-evaluation-metric-item"
          >

            <div className="v2-evaluation-metric-heading">

              <span
                className="v2-evaluation-metric-dot"
                style={{
                  backgroundColor: metric.color,
                }}
              />

              <h3>{metric.name}</h3>

              <strong>
                {metric.value.toFixed(4)}%
              </strong>

            </div>


            <div
              className="v2-evaluation-metric-track"
              role="progressbar"
              aria-label={metric.name}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={metric.value}
            >

              <div
                className="v2-evaluation-metric-fill"
                style={{
                  width: `${Math.max(
                    0,
                    Math.min(100, metric.value)
                  )}%`,
                  backgroundColor: metric.color,
                }}
              />

            </div>


            <p>
              {METRIC_DESCRIPTIONS[metric.name]}
            </p>

          </article>

        ))}

      </div>


      {/* TOP-K ACCURACY SECTION */}

      <div className="v2-evaluation-topk">

        <div className="v2-performance-section-header">

          <div className="v2-performance-section-icon">

            <Layers size={24} />

          </div>

          <div>

            <h2>Top-k accuracy</h2>

            <p>
              Performance across ranked
              disease categories.
            </p>

          </div>

        </div>


        <div className="v2-evaluation-topk-grid">

          <article className="v2-evaluation-topk-card">

            <span>Top-1 accuracy</span>

            <strong>
              {formatPercentage(
                overview.accuracy, 4
              )}
            </strong>

            <p>
              Reference category is the
              highest-ranked prediction.
            </p>

          </article>


          <article className="v2-evaluation-topk-card">

            <span>Top-3 accuracy</span>

            <strong>
              {formatPercentage(
                overview.top3Accuracy, 4
              )}
            </strong>

            <p>
              Reference category appears
              within the first three rankings.
            </p>

          </article>


          <article className="v2-evaluation-topk-card">

            <span>Top-5 accuracy</span>

            <strong>
              {formatPercentage(
                overview.top5Accuracy, 4
              )}
            </strong>

            <p>
              Reference category appears
              within the first five rankings.
            </p>

          </article>

        </div>

      </div>


      {/* RESEARCH LIMITATIONS */}

      <div className="v2-performance-information">

        <Info size={21} />

        <div>

          <strong>
            Understanding evaluation results
          </strong>

          <p>
            Macro-averaged metrics give equal
            importance to each disease category,
            while weighted metrics account for
            the number of records in each category.
          </p>

          <p>
            Top-k accuracy evaluates whether the
            reference disease category appears
            within the model's highest-ranked
            predictions.
          </p>

          <p>
            These results were measured on simulated
            DDXPlus records using the available
            dataset evidence. They do not establish
            clinical accuracy or diagnostic certainty.
          </p>

          <p>
            The reported metrics describe benchmark
            model performance, not the accuracy or
            coverage of the guarded prediction
            interface.
          </p>

        </div>

      </div>

    </section>

  );
}
