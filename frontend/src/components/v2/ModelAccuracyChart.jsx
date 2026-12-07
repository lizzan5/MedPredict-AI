
import { useState, useMemo } from "react";

import {
  BarChart3,
  Target,
  TrendingUp,
  Info,
  Trophy,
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
} from "recharts";

import {
  getAccuracyChartData,
  getPrimaryModelName,
  getBestModel,
  formatPercentage,
  getAccuracyImprovement,
  isValidNumber,
} from "../../utils/performanceUtils";


/* ========================================
   CUSTOM CHART TOOLTIP
======================================== */

function AccuracyTooltip({
  active,
  payload,
  metric,
}) {

  if (!active || !payload?.length) {
    return null;
  }

  const model = payload[0].payload;

  return (

    <div className="v2-performance-tooltip">

      <h4>{model.name}</h4>

      {model.isPrimary && (

        <span className="v2-tooltip-primary">
          Primary model
        </span>

      )}

      <div className="v2-tooltip-row">

        <span>Accuracy</span>

        <strong>
          {isValidNumber(model.accuracy)
            ? `${model.accuracy.toFixed(4)}%`
            : "N/A"}
        </strong>

      </div>

      <div className="v2-tooltip-row">

        <span>Macro F1-score</span>

        <strong>
          {isValidNumber(model.macroF1)
            ? `${model.macroF1.toFixed(4)}%`
            : "N/A"}
        </strong>

      </div>

      <p>
        Displaying{" "}
        {metric === "accuracy"
          ? "accuracy"
          : "macro F1-score"}
      </p>

    </div>

  );
}


/* ========================================
   MAIN ACCURACY CHART
======================================== */

export default function ModelAccuracyChart({
  report,
}) {

  const [metric, setMetric] =
    useState("accuracy");

  const [scale, setScale] =
    useState("expanded");


  /* ========================================
     PREPARE CHART DATA
  ======================================== */

  const chartData = useMemo(() => {

    return getAccuracyChartData(report)
      .filter((model) =>
        isValidNumber(model[metric])
      )
      .sort(
        (a, b) => b[metric] - a[metric]
      );

  }, [report, metric]);


  const primaryModelName =
    getPrimaryModelName(report);

  const bestModel = getBestModel(
    report,
    metric === "accuracy"
      ? "accuracy"
      : "macro_f1"
  );


  const primaryModel = chartData.find(
    (model) => model.isPrimary
  );

  const highestModel = chartData[0];

  const lowestModel =
    chartData[chartData.length - 1];


  /* ========================================
     CALCULATE CHART DOMAIN
  ======================================== */

  const domain = useMemo(() => {

    if (
      scale === "full" ||
      chartData.length === 0
    ) {
      return [0, 100];
    }

    const values = chartData.map(
      (model) => model[metric]
    );

    const minimum = Math.min(...values);

    const maximum = Math.max(...values);

    const padding = Math.max(
      (maximum - minimum) * 0.15,
      0.01
    );

    const lower = Math.max(
      0,
      Math.floor(
        (minimum - padding) * 100
      ) / 100
    );

    const upper = Math.min(
      100,
      Math.ceil(
        (maximum + padding) * 100
      ) / 100
    );

    return [lower, upper];

  }, [chartData, metric, scale]);


  /* ========================================
     ACCURACY SPREAD
  ======================================== */

  const accuracyModels =
    getAccuracyChartData(report);

  const accuracySpread =
    accuracyModels.length > 0
      ? getAccuracyImprovement(
          accuracyModels[0].accuracy / 100,
          accuracyModels[
            accuracyModels.length - 1
          ].accuracy / 100
        )
      : null;


  const metricLabel =
    metric === "accuracy"
      ? "Accuracy"
      : "Macro F1-score";


  return (

    <section className="v2-panel v2-model-accuracy-chart">

      {/* SECTION HEADER */}

      <div className="v2-performance-section-header">

        <div className="v2-performance-section-icon">

          <BarChart3 size={25} />

        </div>

        <div>

          <h2>Model accuracy comparison</h2>

          <p>
            Compare evaluation results across
            individual models and ensembles.
          </p>

        </div>

      </div>


      {/* CHART CONTROLS */}

      <div className="v2-accuracy-chart-controls">

        <div className="v2-chart-control-group">

          <label htmlFor="accuracy-metric">
            Evaluation metric
          </label>

          <select
            id="accuracy-metric"
            value={metric}
            onChange={(event) =>
              setMetric(event.target.value)
            }
          >

            <option value="accuracy">
              Accuracy
            </option>

            <option value="macroF1">
              Macro F1-score
            </option>

          </select>

        </div>


        <div className="v2-chart-control-group">

          <label htmlFor="accuracy-scale">
            Chart scale
          </label>

          <select
            id="accuracy-scale"
            value={scale}
            onChange={(event) =>
              setScale(event.target.value)
            }
          >

            <option value="expanded">
              Expanded scale
            </option>

            <option value="full">
              Full scale (0–100%)
            </option>

          </select>

        </div>

      </div>


      {/* CHART SUMMARY CARDS */}

      <div className="v2-accuracy-summary-grid">

        <article className="v2-accuracy-summary-card">

          <Trophy size={22} />

          <span>Highest reported {metricLabel}</span>

          <strong>

            {formatPercentage(
              bestModel?.[
                metric === "accuracy"
                  ? "accuracy"
                  : "macro_f1"
              ],
              4
            )}

          </strong>

          <p>
            {bestModel?.model || "N/A"}
          </p>

        </article>


        <article className="v2-accuracy-summary-card">

          <Target size={22} />

          <span>Primary model {metricLabel}</span>

          <strong>

            {isValidNumber(
              primaryModel?.[metric]
            )
              ? `${primaryModel[metric].toFixed(4)}%`
              : "N/A"}

          </strong>

          <p>{primaryModelName}</p>

        </article>


        <article className="v2-accuracy-summary-card">

          <TrendingUp size={22} />

          <span>Accuracy spread</span>

          <strong>

            {accuracySpread === null
              ? "N/A"
              : `${accuracySpread.toFixed(4)} pp`}

          </strong>

          <p>
            Highest minus lowest model accuracy
          </p>

        </article>

      </div>


      {/* SCALE INFORMATION */}

      <div className="v2-accuracy-scale-notice">

        <Info size={18} />

        <p>

          {scale === "expanded"
            ? `Expanded axis: ${domain[0].toFixed(2)}%–${domain[1].toFixed(2)}%. The axis does not start at zero, so small differences appear larger.`
            : "Full axis: 0–100%. This view shows the absolute magnitude of model performance."}

        </p>

      </div>


      {/* ACCURACY BAR CHART */}

      {chartData.length > 0 ? (

        <div
          className="v2-accuracy-chart-container"
          role="region"
          aria-label={`${metricLabel} comparison chart`}
          style={{
            height: Math.max(
              400,
              chartData.length * 44 + 70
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
                right: 25,
                bottom: 20,
                left: 10,
              }}
            >

              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#263449"
                horizontal={false}
              />

              <XAxis
                type="number"
                domain={domain}
                allowDataOverflow={true}
                tick={{
                  fill: "#94a3b8",
                  fontSize: 11,
                }}
                axisLine={{
                  stroke: "#334155",
                }}
                tickLine={false}
                tickFormatter={(value) =>
                  `${value.toFixed(
                    scale === "expanded" ? 2 : 0
                  )}%`
                }
              />

              <YAxis
                type="category"
                dataKey="name"
                width={165}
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
                content={
                  <AccuracyTooltip
                    metric={metric}
                  />
                }
              />

              <Bar
                dataKey={metric}
                name={metricLabel}
                barSize={22}
                radius={[0, 5, 5, 0]}
                animationDuration={700}
              >

                {chartData.map((model) => (

                  <Cell
                    key={model.name}
                    fill={model.color}
                    fillOpacity={
                      model.isPrimary ? 1 : 0.8
                    }
                    stroke={
                      model.isPrimary
                        ? "#99f6e4"
                        : "none"
                    }
                    strokeWidth={
                      model.isPrimary ? 1 : 0
                    }
                  />

                ))}

              </Bar>

            </BarChart>

          </ResponsiveContainer>

        </div>

      ) : (

        <div className="v2-comparison-empty">

          <BarChart3 size={35} />

          <h3>No chart data available</h3>

          <p>
            Evaluation metrics could not be found
            in the model report.
          </p>

        </div>

      )}


      {/* MODEL COLOUR LEGEND */}

      <div className="v2-accuracy-chart-legend">

        {chartData.map((model) => (

          <div
            key={model.name}
            className="v2-accuracy-legend-item"
          >

            <span
              className="v2-accuracy-legend-dot"
              style={{
                backgroundColor: model.color,
              }}
            />

            <span>{model.name}</span>

            {model.isPrimary && (

              <span className="v2-accuracy-legend-primary">
                Primary
              </span>

            )}

          </div>

        ))}

      </div>


      {/* HIGHEST AND LOWEST VALUES */}

      {highestModel && lowestModel && (

        <div className="v2-accuracy-range-summary">

          <div>

            <span>
              Highest {metricLabel}
            </span>

            <strong>
              {highestModel.name}
            </strong>

            <p>
              {highestModel[metric].toFixed(4)}%
            </p>

          </div>

          <div>

            <span>
              Lowest {metricLabel}
            </span>

            <strong>
              {lowestModel.name}
            </strong>

            <p>
              {lowestModel[metric].toFixed(4)}%
            </p>

          </div>

        </div>

      )}


      {/* RESEARCH LIMITATIONS */}

      <div className="v2-performance-information">

        <Info size={21} />

        <div>

          <strong>
            Interpreting model performance
          </strong>

          <p>
            All configurations were evaluated on
            the same clean synthetic test dataset.
            The primary ensemble was selected using
            validation performance before final
            test evaluation.
          </p>

          <p>
            Expanded-scale charts emphasize small
            numerical differences. Use the full-scale
            view to understand their absolute size.
          </p>

          <p>
            These differences do not establish
            statistical significance or clinical
            superiority.
          </p>

        </div>

      </div>

    </section>

  );
}
