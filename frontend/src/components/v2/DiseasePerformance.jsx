
import { useState, useMemo } from "react";

import {
  Activity,
  AlertTriangle,
  Stethoscope,
  Database,
  Target,
  Info,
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
  getDiseasePerformance,
  formatPercentage,
  formatNumber,
  isValidNumber,
} from "../../utils/performanceUtils";


/* ========================================
   METRIC CONFIGURATION
======================================== */

const METRICS = {
  recall: {
    label: "Recall",
    chartKey: "recallPercentage",
  },

  precision: {
    label: "Precision",
    chartKey: "precisionPercentage",
  },

  f1Score: {
    label: "F1-score",
    chartKey: "f1Percentage",
  },
};


/* ========================================
   METRIC COLOUR
======================================== */

function getMetricColor(value) {

  if (!isValidNumber(value)) {
    return "#64748b";
  }

  if (value < 90) {
    return "#ef4444";
  }

  if (value < 99) {
    return "#f59e0b";
  }

  return "#0d9488";
}


/* ========================================
   CUSTOM TOOLTIP
======================================== */

function DiseaseTooltip({
  active,
  payload,
}) {

  if (!active || !payload?.length) {
    return null;
  }

  const disease = payload[0].payload;

  return (

    <div className="v2-performance-tooltip">

      <h4>{disease.disease}</h4>

      <div className="v2-tooltip-row">

        <span>Precision</span>

        <strong>
          {formatPercentage(
            disease.precision, 4
          )}
        </strong>

      </div>

      <div className="v2-tooltip-row">

        <span>Recall</span>

        <strong>
          {formatPercentage(
            disease.recall, 4
          )}
        </strong>

      </div>

      <div className="v2-tooltip-row">

        <span>F1-score</span>

        <strong>
          {formatPercentage(
            disease.f1Score, 4
          )}
        </strong>

      </div>

      <div className="v2-tooltip-row">

        <span>Support</span>

        <strong>
          {formatNumber(disease.support)}
        </strong>

      </div>

    </div>

  );
}


/* ========================================
   METRIC TABLE CELL
======================================== */

function DiseaseMetricCell({ value }) {

  const percentage = isValidNumber(value)
    ? value * 100
    : null;

  return (

    <div className="v2-disease-metric-cell">

      <strong
        style={{
          color: getMetricColor(percentage),
        }}
      >

        {formatPercentage(value, 4)}

      </strong>

      <div className="v2-disease-metric-track">

        <div
          className="v2-disease-metric-fill"
          style={{
            width: `${
              percentage === null
                ? 0
                : Math.max(
                    0,
                    Math.min(100, percentage)
                  )
            }%`,

            backgroundColor:
              getMetricColor(percentage),
          }}
        />

      </div>

    </div>

  );
}


/* ========================================
   MAIN DISEASE PERFORMANCE COMPONENT
======================================== */

export default function DiseasePerformance({
  report,
}) {

  const [metric, setMetric] =
    useState("recall");


  /* ========================================
     PREPARE DISEASE DATA
  ======================================== */

  const diseases = useMemo(
    () => getDiseasePerformance(report),
    [report]
  );

  const metricConfig = METRICS[metric];

  const chartData = useMemo(() => {

    return diseases
      .filter((disease) =>
        isValidNumber(disease[metric])
      )
      .sort(
        (a, b) => a[metric] - b[metric]
      );

  }, [diseases, metric]);


  /* ========================================
     SUMMARY STATISTICS
  ======================================== */

  const weakestDisease =
    diseases[0] || null;

  const totalDiseaseCategories =
    report?.dataset?.disease_categories;

  const below99Recall = diseases.filter(
    (disease) => disease.recall < 0.99
  ).length;

  const totalSupport = diseases.reduce(
    (total, disease) =>
      total + (
        Number.isInteger(disease.support) &&
        disease.support >= 0
          ? disease.support
          : 0
      ),
    0
  );

  const hasValidSupport = diseases.every(
    (disease) =>
      Number.isInteger(disease.support) &&
      disease.support >= 0
  );


  return (

    <section className="v2-panel v2-disease-performance">

      {/* SECTION HEADER */}

      <div className="v2-performance-section-header">

        <div className="v2-performance-section-icon">

          <Stethoscope size={25} />

        </div>

        <div>

          <h2>Disease-wise performance</h2>

          <p>
            Analysis of the lowest-recall disease
            categories in the final model report.
          </p>

        </div>

      </div>


      {/* SUMMARY CARDS */}

      <div className="v2-disease-summary-grid">

        <article className="v2-disease-summary-card">

          <Stethoscope size={23} />

          <span>Supported categories</span>

          <strong>

            {formatNumber(
              totalDiseaseCategories
            )}

          </strong>

          <p>
            Total classification categories
          </p>

        </article>


        <article className="v2-disease-summary-card">

          <AlertTriangle size={23} />

          <span>Categories shown</span>

          <strong>{diseases.length}</strong>

          <p>
            Lowest-recall categories in the report
          </p>

        </article>


        <article className="v2-disease-summary-card">

          <Target size={23} />

          <span>Recall below 99%</span>

          <strong>{below99Recall}</strong>

          <p>
            Among the displayed categories
          </p>

        </article>


        <article className="v2-disease-summary-card">

          <Database size={23} />

          <span>Combined sample support</span>

          <strong>

            {formatNumber(
              diseases.length > 0 &&
              hasValidSupport
                ? totalSupport
                : null
            )}

          </strong>

          <p>
            Test records in displayed categories
          </p>

        </article>

      </div>


      {/* WEAKEST DISEASE CATEGORY */}

      {weakestDisease && (

        <div className="v2-disease-weakest-card">

          <div className="v2-disease-weakest-icon">

            <AlertTriangle size={30} />

          </div>

          <div className="v2-disease-weakest-details">

            <span>Lowest reported recall</span>

            <h3>{weakestDisease.disease}</h3>

            <p>

              Evaluated using{" "}

              {formatNumber(
                weakestDisease.support
              )}

              {" "}synthetic test records.

            </p>

          </div>

          <div className="v2-disease-weakest-score">

            <span>Recall</span>

            <strong
              style={{
                color: getMetricColor(
                  weakestDisease.recall * 100
                ),
              }}
            >

              {formatPercentage(
                weakestDisease.recall, 4
              )}

            </strong>

          </div>

        </div>

      )}


      {/* CHART CONTROLS */}

      <div className="v2-disease-chart-controls">

        <div>

          <h3>Category performance comparison</h3>

          <p>
            Sorted from lowest to highest
            selected metric.
          </p>

        </div>

        <div className="v2-chart-control-group">

          <label htmlFor="disease-metric">

            Evaluation metric

          </label>

          <select
            id="disease-metric"
            value={metric}
            onChange={(event) =>
              setMetric(event.target.value)
            }
          >

            <option value="recall">
              Recall
            </option>

            <option value="precision">
              Precision
            </option>

            <option value="f1Score">
              F1-score
            </option>

          </select>

        </div>

      </div>


      {/* DISEASE PERFORMANCE CHART */}

      {chartData.length > 0 ? (

        <div
          className="v2-disease-chart-container"
          role="region"
          aria-label={`Disease category ${metricConfig.label} chart`}
          style={{
            height: Math.max(
              340,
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
                right: 25,
                bottom: 20,
                left: 5,
              }}
            >

              <CartesianGrid
                stroke="#263449"
                strokeDasharray="3 3"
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
                tickFormatter={(value) =>
                  `${value}%`
                }
              />

              <YAxis
                type="category"
                dataKey="disease"
                width={170}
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
                content={<DiseaseTooltip />}
              />

              <Bar
                dataKey={metricConfig.chartKey}
                name={metricConfig.label}
                barSize={24}
                radius={[0, 5, 5, 0]}
                animationDuration={700}
              >

                {chartData.map((disease) => (

                  <Cell
                    key={disease.disease}
                    fill={getMetricColor(
                      disease[metricConfig.chartKey]
                    )}
                  />

                ))}

              </Bar>

            </BarChart>

          </ResponsiveContainer>

        </div>

      ) : (

        <div className="v2-comparison-empty">

          <Activity size={35} />

          <h3>No disease performance data</h3>

          <p>
            The selected metric is not available
            in the model report.
          </p>

        </div>

      )}


      {/* COLOUR LEGEND */}

      <div className="v2-disease-colour-legend">

        <span>

          <i style={{
            backgroundColor: "#0d9488",
          }} />

          99% and above

        </span>

        <span>

          <i style={{
            backgroundColor: "#f59e0b",
          }} />

          90% to below 99%

        </span>

        <span>

          <i style={{
            backgroundColor: "#ef4444",
          }} />

          Below 90%

        </span>

      </div>


      {/* DISEASE PERFORMANCE TABLE */}

      {diseases.length > 0 && (

        <div
          className="v2-comparison-table-wrapper"
          role="region"
          tabIndex={0}
          aria-label="Disease performance metrics table"
        >

          <table className="v2-comparison-table v2-disease-table">

            <thead>

              <tr>

                <th scope="col">Disease category</th>

                <th scope="col">Precision</th>

                <th scope="col">Recall</th>

                <th scope="col">F1-score</th>

                <th scope="col">Support</th>

              </tr>

            </thead>


            <tbody>

              {chartData.map((disease) => (

                <tr key={disease.disease}>

                  <th scope="row">

                    {disease.disease}

                  </th>

                  <td>

                    <DiseaseMetricCell
                      value={disease.precision}
                    />

                  </td>

                  <td>

                    <DiseaseMetricCell
                      value={disease.recall}
                    />

                  </td>

                  <td>

                    <DiseaseMetricCell
                      value={disease.f1Score}
                    />

                  </td>

                  <td>

                    {formatNumber(
                      disease.support
                    )}

                  </td>

                </tr>

              ))}

            </tbody>

          </table>

        </div>

      )}


      {/* RESEARCH LIMITATIONS */}

      <div className="v2-performance-information">

        <Info size={21} />

        <div>

          <strong>
            Understanding disease-level limitations
          </strong>

          <p>
            Overall accuracy can hide weaker
            performance in individual categories.
            Recall measures the proportion of
            reference records belonging to a
            category that were correctly classified.
          </p>

          <p>
            Support represents the number of
            reference test records belonging
            to each category.
          </p>

          <p>
            This section displays only the
            lowest-recall categories included
            in the backend report, not every
            supported disease category.
          </p>

          <p>
            The colour thresholds are visual
            conventions for benchmark analysis,
            not clinically validated safety
            thresholds.
          </p>

          <p>
            These results come from simulated
            DDXPlus records and must not be
            interpreted as clinical diagnostic
            performance.
          </p>

        </div>

      </div>

    </section>

  );
}
