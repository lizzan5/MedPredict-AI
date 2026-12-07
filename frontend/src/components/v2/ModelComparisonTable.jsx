
import { useState, useMemo } from "react";

import {
  Table2,
  Search,
  ArrowUp,
  ArrowDown,
  ArrowUpDown,
  Trophy,
  Filter,
  Info,
  BrainCircuit,
} from "lucide-react";

import {
  getModelComparison,
  sortModels,
  getModelType,
  getPrimaryModelName,
  getAccuracyImprovement,
  formatPercentage,
  formatDecimal,
  formatNumber,
  isValidNumber,
} from "../../utils/performanceUtils";


/* ========================================
   TABLE COLUMN CONFIGURATION
======================================== */

const COLUMNS = [
  {
    key: "accuracy",
    label: "Accuracy",
    type: "percentage",
  },
  {
    key: "macro_precision",
    label: "Precision",
    type: "percentage",
  },
  {
    key: "macro_recall",
    label: "Recall",
    type: "percentage",
  },
  {
    key: "macro_f1",
    label: "Macro F1",
    type: "percentage",
  },
  {
    key: "weighted_f1",
    label: "Weighted F1",
    type: "percentage",
  },
  {
    key: "top3_accuracy",
    label: "Top-3",
    type: "percentage",
  },
  {
    key: "top5_accuracy",
    label: "Top-5",
    type: "percentage",
  },
  {
    key: "log_loss",
    label: "Log loss",
    type: "decimal",
  },
  {
    key: "incorrect_predictions",
    label: "Errors",
    type: "number",
  },
];


/* ========================================
   FORMAT TABLE CELL
======================================== */

function formatCell(value, type) {

  if (type === "percentage") {
    return formatPercentage(value, 4);
  }

  if (type === "decimal") {
    return formatDecimal(value, 6);
  }

  if (type === "number") {
    return formatNumber(value);
  }

  return value ?? "N/A";
}


/* ========================================
   SORTABLE TABLE HEADER
======================================== */

function SortableHeader({
  column,
  sortMetric,
  sortDirection,
  onSort,
}) {

  const active = sortMetric === column.key;

  const SortIcon = active
    ? sortDirection === "asc"
      ? ArrowUp
      : ArrowDown
    : ArrowUpDown;

  return (

    <th
      scope="col"
      aria-sort={
        active
          ? sortDirection === "asc"
            ? "ascending"
            : "descending"
          : "none"
      }
    >

      <button
        type="button"
        className={`v2-table-sort-button ${
          active ? "v2-table-sort-active" : ""
        }`}
        onClick={() => onSort(column.key)}
      >

        <span>{column.label}</span>

        <SortIcon size={14} />

      </button>

    </th>

  );
}


/* ========================================
   MAIN MODEL COMPARISON TABLE
======================================== */

export default function ModelComparisonTable({
  report,
}) {

  const [search, setSearch] = useState("");

  const [modelFilter, setModelFilter] =
    useState("all");

  const [sortMetric, setSortMetric] =
    useState("accuracy");

  const [sortDirection, setSortDirection] =
    useState("desc");


  /* ========================================
     PREPARE MODEL DATA
  ======================================== */

  const models = useMemo(
    () => getModelComparison(report),
    [report]
  );

  const primaryModelName =
    getPrimaryModelName(report);

  const primaryModel = models.find(
    (model) => model.model === primaryModelName
  );


  /* ========================================
     FILTER AND SORT MODELS
  ======================================== */

  const filteredModels = useMemo(() => {

    const query = search.trim().toLowerCase();

    const filtered = models.filter((model) => {

      const type = getModelType(model.model);

      const matchesSearch =
        model.model.toLowerCase().includes(query) ||
        type.toLowerCase().includes(query);

      const isEnsemble = type === "Ensemble";

      let matchesFilter = true;

      if (modelFilter === "ensemble") {
        matchesFilter = isEnsemble;
      }

      if (modelFilter === "individual") {
        matchesFilter = !isEnsemble;
      }

      return matchesSearch && matchesFilter;

    });

    return sortModels(
      filtered,
      sortMetric,
      sortDirection
    );

  }, [
    models,
    search,
    modelFilter,
    sortMetric,
    sortDirection,
  ]);


  /* ========================================
     BEST METRIC VALUES
  ======================================== */

  const bestValues = useMemo(() => {

    const values = {};

    COLUMNS.forEach((column) => {

      const validValues = models
        .map((model) => model[column.key])
        .filter(isValidNumber);

      if (validValues.length === 0) {
        values[column.key] = null;
        return;
      }

      const lowerIsBetter = [
        "log_loss",
        "incorrect_predictions",
      ].includes(column.key);

      values[column.key] = lowerIsBetter
        ? Math.min(...validValues)
        : Math.max(...validValues);

    });

    return values;

  }, [models]);


  /* ========================================
     SORT HANDLER
  ======================================== */

  function handleSort(metric) {

    if (sortMetric === metric) {

      setSortDirection((previous) =>
        previous === "asc" ? "desc" : "asc"
      );

      return;
    }

    setSortMetric(metric);

    const lowerIsBetter = [
      "log_loss",
      "incorrect_predictions",
    ].includes(metric);

    setSortDirection(
      lowerIsBetter ? "asc" : "desc"
    );
  }


  /* ========================================
     RESET FILTERS
  ======================================== */

  function handleReset() {

    setSearch("");
    setModelFilter("all");
    setSortMetric("accuracy");
    setSortDirection("desc");

  }


  return (

    <section className="v2-panel v2-model-comparison">

      {/* SECTION HEADER */}

      <div className="v2-performance-section-header">

        <div className="v2-performance-section-icon">

          <Table2 size={25} />

        </div>

        <div>

          <h2>Model comparison</h2>

          <p>
            Compare individual models and ensemble
            configurations on the clean test dataset.
          </p>

        </div>

      </div>


      {/* SEARCH AND FILTER CONTROLS */}

      <div className="v2-comparison-controls">

        <div className="v2-comparison-search">

          <Search size={19} />

          <input
            type="search"
            placeholder="Search models..."
            aria-label="Search evaluated models"
            value={search}
            onChange={(event) =>
              setSearch(event.target.value)
            }
          />

        </div>


        <div className="v2-comparison-filter">

          <Filter size={18} />

          <select
            aria-label="Filter model type"
            value={modelFilter}
            onChange={(event) =>
              setModelFilter(event.target.value)
            }
          >

            <option value="all">
              All models
            </option>

            <option value="ensemble">
              Ensemble models
            </option>

            <option value="individual">
              Individual models
            </option>

          </select>

        </div>


        <button
          type="button"
          className="v2-secondary-button"
          onClick={handleReset}
        >
          Reset filters
        </button>

      </div>


      {/* MODEL COUNT AND LEGEND */}

      <div className="v2-comparison-meta">

        <span>

          Showing {filteredModels.length} of{" "}
          {models.length} evaluated configurations

        </span>

        <div className="v2-comparison-legend">

          <Trophy size={15} />

          <span>Best reported metric</span>

        </div>

      </div>


      {/* COMPARISON TABLE */}

      {filteredModels.length > 0 ? (

        <div
          className="v2-comparison-table-wrapper"
          tabIndex={0}
          role="region"
          aria-label="Scrollable model comparison table"
        >

          <table className="v2-comparison-table">

            <thead>

              <tr>

                <th scope="col">Model</th>

                <th scope="col">Type</th>

                {COLUMNS.map((column) => (

                  <SortableHeader
                    key={column.key}
                    column={column}
                    sortMetric={sortMetric}
                    sortDirection={sortDirection}
                    onSort={handleSort}
                  />

                ))}

                <th scope="col">
                  Primary accuracy gap
                </th>

              </tr>

            </thead>


            <tbody>

              {filteredModels.map((model) => {

                const accuracyGap =
                  getAccuracyImprovement(
                    primaryModel?.accuracy,
                    model.accuracy
                  );

                return (

                  <tr
                    key={model.model}
                    className={
                      model.isPrimary
                        ? "v2-comparison-primary-row"
                        : ""
                    }
                  >

                    {/* MODEL NAME */}

                    <th scope="row">

                      <div className="v2-comparison-model">

                        <span
                          className="v2-comparison-model-dot"
                          style={{
                            backgroundColor: model.color,
                          }}
                        />

                        <div>

                          <strong>
                            {model.model}
                          </strong>

                          {model.isPrimary && (

                            <span className="v2-comparison-primary-badge">

                              <BrainCircuit size={13} />

                              Primary model

                            </span>

                          )}

                        </div>

                      </div>

                    </th>


                    {/* MODEL TYPE */}

                    <td>

                      <span className="v2-comparison-type">

                        {getModelType(model.model)}

                      </span>

                    </td>


                    {/* EVALUATION METRICS */}

                    {COLUMNS.map((column) => {

                      const value = model[column.key];

                      const isBest =
                        isValidNumber(value) &&
                        value === bestValues[column.key];

                      return (

                        <td
                          key={column.key}
                          className={
                            isBest
                              ? "v2-comparison-best-cell"
                              : ""
                          }
                        >

                          <div className="v2-comparison-cell-value">

                            {isBest && (

                              <Trophy
                                size={13}
                                aria-label="Best reported value"
                              />

                            )}

                            <span>

                              {formatCell(
                                value,
                                column.type
                              )}

                            </span>

                          </div>

                        </td>

                      );

                    })}


                    {/* ACCURACY GAP */}

                    <td>

                      <span
                        className={`v2-comparison-gap ${
                          accuracyGap > 0
                            ? "v2-comparison-gap-positive"
                            : accuracyGap < 0
                              ? "v2-comparison-gap-negative"
                              : "v2-comparison-gap-neutral"
                        }`}
                      >

                        {accuracyGap === null
                          ? "N/A"
                          : `${accuracyGap > 0 ? "+" : ""}${accuracyGap.toFixed(4)} pp`}

                      </span>

                    </td>

                  </tr>

                );

              })}

            </tbody>

          </table>

        </div>

      ) : (

        <div className="v2-comparison-empty">

          <Search size={35} />

          <h3>No matching models</h3>

          <p>
            Try another search or change the model filter.
          </p>

          <button
            type="button"
            className="v2-secondary-button"
            onClick={handleReset}
          >
            Clear filters
          </button>

        </div>

      )}


      {/* TABLE EXPLANATION */}

      <div className="v2-performance-information">

        <Info size={21} />

        <div>

          <strong>
            Understanding the comparison
          </strong>

          <p>
            Higher accuracy, precision, recall and
            F1-scores are generally better. Lower
            log loss and fewer incorrect predictions
            are better.
          </p>

          <p>
            The primary accuracy gap is calculated
            as primary model accuracy minus the
            compared model accuracy, expressed in
            percentage points.
          </p>

          <p>
            Trophy icons identify the best reported
            value across all evaluated configurations,
            including ties. The primary model was
            selected using validation performance,
            not final test rankings.
          </p>

          <p>
            These are synthetic benchmark results.
            Small numerical differences do not
            establish statistically significant or
            clinically meaningful improvements.
          </p>

        </div>

      </div>

    </section>

  );
}
