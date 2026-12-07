
import { useState, useMemo } from "react";

import {
  Table2,
  Filter,
  ArrowUp,
  ArrowDown,
  ArrowUpDown,
  RotateCcw,
  Info,
  Search,
} from "lucide-react";

import {
  getRobustnessResults,
  getRobustnessModels,
  getAvailableEvidenceLevels,
  getPrimaryModelName,
  getAccuracyDrop,
  formatPercentage,
  formatNumber,
  formatDecimal,
  isValidNumber,
} from "../../utils/reliabilityUtils";


/* ========================================
   TABLE COLUMNS
======================================== */

const COLUMNS = [

  {
    key: "evidenceLevel",
    label: "Target evidence",
  },

  {
    key: "actualEvidenceLevel",
    label: "Actual evidence",
  },

  {
    key: "accuracy",
    label: "Accuracy",
  },

  {
    key: "macro_f1",
    label: "Macro F1",
  },

  {
    key: "top3_accuracy",
    label: "Top-3 accuracy",
  },

  {
    key: "top5_accuracy",
    label: "Top-5 accuracy",
  },

  {
    key: "incorrect_predictions",
    label: "Incorrect predictions",
  },

  {
    key: "accuracyDrop",
    label: "Accuracy drop",
  },

];


/* ========================================
   FORMAT TABLE VALUES
======================================== */

function formatCell(key, value) {

  if (!isValidNumber(value)) {

    return "N/A";

  }

  switch (key) {

    case "evidenceLevel":

      return `${value}%`;

    case "actualEvidenceLevel":

      return `${value.toFixed(2)}%`;

    case "incorrect_predictions":

      return formatNumber(value);

    case "accuracyDrop":

      return `${formatDecimal(value, 3)} pp`;

    default:

      return formatPercentage(value, 3);

  }

}


/* ========================================
   SORTABLE TABLE HEADER
======================================== */

function SortableHeader({
  column,
  sortKey,
  sortDirection,
  onSort,
}) {

  const active = sortKey === column.key;

  const SortIcon = !active

    ? ArrowUpDown

    : sortDirection === "asc"

      ? ArrowUp

      : ArrowDown;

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
        className={`v2-robustness-sort-button ${
          active
            ? "v2-robustness-sort-active"
            : ""
        }`}
        onClick={() => onSort(column.key)}
      >

        {column.label}

        <SortIcon size={14} />

      </button>

    </th>

  );

}


/* ========================================
   MAIN COMPONENT
======================================== */

export default function RobustnessComparisonTable({
  report,
}) {

  const [selectedModel, setSelectedModel] =
    useState("all");

  const [selectedEvidence, setSelectedEvidence] =
    useState("all");

  const [search, setSearch] =
    useState("");

  const [sortKey, setSortKey] =
    useState("accuracy");

  const [sortDirection, setSortDirection] =
    useState("desc");


  /* ========================================
     AVAILABLE MODELS AND EVIDENCE LEVELS
  ======================================== */

  const models = useMemo(

    () => getRobustnessModels(report),

    [report]

  );

  const evidenceLevels = useMemo(

    () => getAvailableEvidenceLevels(report),

    [report]

  );

  const primaryModel =
    getPrimaryModelName(report);


  /* ========================================
     PREPARE TABLE RECORDS
  ======================================== */

  const records = useMemo(() => {

    const results =
      getRobustnessResults(report);

    const baselines = new Map();

    results.forEach((record) => {

      if (record.evidenceLevel === 100) {

        baselines.set(
          record.model,
          record.accuracy
        );

      }

    });

    return results.map((record) => ({

      ...record,

      accuracyDrop: getAccuracyDrop(

        baselines.get(record.model),

        record.accuracy

      ),

      isPrimary:
        record.model === primaryModel,

    }));

  }, [report, primaryModel]);


  /* ========================================
     FILTER AND SORT RECORDS
  ======================================== */

  const filteredRecords = useMemo(() => {

    const query =
      search.trim().toLowerCase();

    const filtered = records.filter((record) => {

      const matchesModel =

        selectedModel === "all" ||

        record.model === selectedModel;

      const matchesEvidence =

        selectedEvidence === "all" ||

        record.evidenceLevel ===
          Number(selectedEvidence);

      const matchesSearch =

        !query ||

        record.model
          .toLowerCase()
          .includes(query);

      return (

        matchesModel &&

        matchesEvidence &&

        matchesSearch

      );

    });

    return filtered.sort((a, b) => {

      const first = a[sortKey];

      const second = b[sortKey];

      const firstValid =
        isValidNumber(first);

      const secondValid =
        isValidNumber(second);

      if (!firstValid && !secondValid) {

        return 0;

      }

      if (!firstValid) {

        return 1;

      }

      if (!secondValid) {

        return -1;

      }

      return sortDirection === "asc"

        ? first - second

        : second - first;

    });

  }, [

    records,

    selectedModel,

    selectedEvidence,

    search,

    sortKey,

    sortDirection,

  ]);


  /* ========================================
     SORT HANDLER
  ======================================== */

  function handleSort(key) {

    if (sortKey === key) {

      setSortDirection((previous) =>

        previous === "asc"

          ? "desc"

          : "asc"

      );

      return;

    }

    setSortKey(key);

    const lowerIsBetter = [

      "incorrect_predictions",

      "accuracyDrop",

    ].includes(key);

    setSortDirection(

      lowerIsBetter

        ? "asc"

        : "desc"

    );

  }


  /* ========================================
     RESET FILTERS
  ======================================== */

  function resetFilters() {

    setSelectedModel("all");

    setSelectedEvidence("all");

    setSearch("");

    setSortKey("accuracy");

    setSortDirection("desc");

  }


  return (

    <section className="v2-panel v2-robustness-comparison">


      {/* SECTION HEADER */}

      <div className="v2-reliability-section-header">

        <div className="v2-reliability-section-icon">

          <Table2 size={25} />

        </div>

        <div>

          <h2>Robustness comparison</h2>

          <p>
            Explore detailed evaluation metrics
            across models and simulated evidence
            availability levels.
          </p>

        </div>

      </div>


      {/* FILTER CONTROLS */}

      <div className="v2-robustness-table-controls">


        {/* SEARCH */}

        <div className="v2-robustness-search">

          <Search size={19} />

          <input
            type="search"
            placeholder="Search models..."
            aria-label="Search robustness models"
            value={search}
            onChange={(event) =>
              setSearch(event.target.value)
            }
          />

        </div>


        {/* MODEL FILTER */}

        <div className="v2-reliability-control-group">

          <label htmlFor="robustness-model-filter">

            Model configuration

          </label>

          <select
            id="robustness-model-filter"
            value={selectedModel}
            onChange={(event) =>
              setSelectedModel(event.target.value)
            }
          >

            <option value="all">

              All models

            </option>

            {models.map((model) => (

              <option
                key={model}
                value={model}
              >

                {model}

              </option>

            ))}

          </select>

        </div>


        {/* EVIDENCE FILTER */}

        <div className="v2-reliability-control-group">

          <label htmlFor="robustness-evidence-filter">

            Evidence availability

          </label>

          <select
            id="robustness-evidence-filter"
            value={selectedEvidence}
            onChange={(event) =>
              setSelectedEvidence(event.target.value)
            }
          >

            <option value="all">

              All evidence levels

            </option>

            {evidenceLevels.map((level) => (

              <option
                key={level}
                value={String(level)}
              >

                {level}% evidence

              </option>

            ))}

          </select>

        </div>


        {/* RESET BUTTON */}

        <button
          type="button"
          className="v2-secondary-button"
          onClick={resetFilters}
        >

          <RotateCcw size={17} />

          Reset filters

        </button>

      </div>


      {/* RECORD COUNT */}

      <div className="v2-robustness-table-meta">

        <div>

          <Filter size={16} />

          <span aria-live="polite">

            Showing {filteredRecords.length}
            {" "}of {records.length} results

          </span>

        </div>

        <span>

          Click a column heading to sort

        </span>

      </div>


      {/* COMPARISON TABLE */}

      {filteredRecords.length > 0 ? (

        <div
          className="v2-robustness-table-wrapper"
          role="region"
          aria-label="Robustness comparison results"
          tabIndex={0}
        >

          <table className="v2-robustness-table">

            <thead>

              <tr>

                <th scope="col">

                  Model

                </th>

                {COLUMNS.map((column) => (

                  <SortableHeader
                    key={column.key}
                    column={column}
                    sortKey={sortKey}
                    sortDirection={sortDirection}
                    onSort={handleSort}
                  />

                ))}

              </tr>

            </thead>


            <tbody>

              {filteredRecords.map((record, index) => (

                <tr
                  key={`${record.model}-${record.evidenceLevel}-${index}`}
                  className={
                    record.isPrimary

                      ? "v2-robustness-primary-row"

                      : ""
                  }
                >


                  {/* MODEL NAME */}

                  <td>

                    <div className="v2-robustness-table-model">

                      <span
                        className="v2-robustness-model-dot"
                        style={{
                          backgroundColor: record.color,
                        }}
                      />

                      <div>

                        <strong>

                          {record.model}

                        </strong>

                        {record.isPrimary && (

                          <span className="v2-robustness-primary-badge">

                            Primary model

                          </span>

                        )}

                      </div>

                    </div>

                  </td>


                  {/* METRIC CELLS */}

                  {COLUMNS.map((column) => (

                    <td
                      key={column.key}
                      className={

                        column.key === "accuracy"

                          ? "v2-robustness-accuracy-cell"

                          : column.key === "accuracyDrop"

                            ? "v2-robustness-drop-cell"

                            : ""

                      }
                    >

                      {formatCell(

                        column.key,

                        record[column.key]

                      )}

                    </td>

                  ))}

                </tr>

              ))}

            </tbody>

          </table>

        </div>

      ) : (

        <div className="v2-reliability-empty">

          <Search size={38} />

          <h3>No matching results</h3>

          <p>
            Try changing the selected model,
            evidence level or search query.
          </p>

          <button
            type="button"
            className="v2-secondary-button"
            onClick={resetFilters}
          >

            Reset filters

          </button>

        </div>

      )}


      {/* TABLE EXPLANATION */}

      <div className="v2-reliability-information">

        <Info size={22} />

        <div>

          <strong>Understanding the comparison</strong>

          <p>
            Target evidence represents the
            requested experimental masking level.
            Actual evidence represents the
            measured retained evidence percentage
            after masking.
          </p>

          <p>
            Accuracy drop is measured in percentage
            points relative to each model's own
            full-evidence robustness baseline.
          </p>

          <p>
            Incorrect predictions refer to raw
            top-1 classification errors before
            applying prediction withholding.
          </p>

          <p>
            These comparisons describe synthetic
            benchmark performance and are not used
            to automatically switch prediction
            models or estimate clinical accuracy.
          </p>

        </div>

      </div>


    </section>

  );

}
