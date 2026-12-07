
import { useState, useMemo } from "react";

import {
  Search,
  ListFilter,
  ChevronDown,
  ChevronUp,
  CheckCircle,
  ClipboardList,
  SearchX,
} from "lucide-react";

import EvidenceInput from "./EvidenceInput";

import {
  filterEvidences,
  getEvidenceTypeLabel,
  getEvidenceCategory,
  isEvidenceAnswered,
  formatEvidenceValue,
} from "../../utils/evidenceUtils";

const PAGE_SIZE = 12;

const FILTERS = [
  { value: "all", label: "All evidence" },
  { value: "symptoms", label: "Symptoms" },
  { value: "history", label: "Medical history" },
  { value: "selected", label: "Answered" },
];

export default function EvidenceSelector({
  evidences = [],
  selected = {},
  onEvidenceChange,
  disabled = false,
}) {
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("all");
  const [expandedId, setExpandedId] = useState(null);
  const [visibleCount, setVisibleCount] =
    useState(PAGE_SIZE);

  /* FILTER EVIDENCE */

  const filteredEvidences = useMemo(() => {
    return filterEvidences(
      evidences,
      search,
      category,
      selected
    );
  }, [evidences, search, category, selected]);

  const visibleEvidences =
    filteredEvidences.slice(0, visibleCount);

  /* SEARCH HANDLER */

  function handleSearch(value) {
    setSearch(value);
    setVisibleCount(PAGE_SIZE);
    setExpandedId(null);
  }

  /* CATEGORY HANDLER */

  function handleCategory(value) {
    setCategory(value);
    setVisibleCount(PAGE_SIZE);
    setExpandedId(null);
  }

  /* EXPAND OR COLLAPSE QUESTION */

  function toggleEvidence(id) {
    setExpandedId((current) =>
      current === id ? null : id
    );
  }

  return (
    <section className="v2-panel v2-evidence-panel">

      {/* SECTION HEADING */}

      <div className="v2-section-heading">
        <ClipboardList size={23} />

        <div>
          <h2>Clinical evidence</h2>

          <p>
            Search and answer relevant symptoms
            and medical history questions.
          </p>
        </div>
      </div>

      {/* SEARCH INPUT */}

      <div className="v2-evidence-search">
        <Search size={20} />

        <input
          type="search"
          value={search}
          disabled={disabled}
          placeholder={`Search ${evidences.length} evidence categories...`}
          aria-label="Search evidence categories"
          onChange={(event) =>
            handleSearch(event.target.value)
          }
        />
      </div>

      {/* CATEGORY FILTERS */}

      <div className="v2-evidence-filters">

        <ListFilter size={17} />

        {FILTERS.map((filter) => (
          <button
            key={filter.value}
            type="button"
            disabled={disabled}
            aria-pressed={
              category === filter.value
            }
            className={`v2-filter-button ${
              category === filter.value
                ? "v2-filter-active"
                : ""
            }`}
            onClick={() =>
              handleCategory(filter.value)
            }
          >
            {filter.label}
          </button>
        ))}

      </div>

      {/* SEARCH RESULTS COUNT */}

      <div
        className="v2-evidence-results-count"
        aria-live="polite"
      >
        Showing {visibleEvidences.length} of{" "}
        {filteredEvidences.length} matching
        evidence categories
      </div>

      {/* EVIDENCE LIST */}

      <div className="v2-evidence-list">

        {visibleEvidences.map((evidence) => {
          const value = selected[evidence.id];

          const answered =
            isEvidenceAnswered(value);

          const expanded =
            expandedId === evidence.id;

          return (
            <article
              key={evidence.id}
              className={`v2-evidence-card ${
                answered
                  ? "v2-evidence-answered"
                  : ""
              } ${
                expanded
                  ? "v2-evidence-expanded"
                  : ""
              }`}
            >

              {/* QUESTION HEADER */}

              <button
                type="button"
                className="v2-evidence-header"
                disabled={disabled}
                aria-expanded={expanded}
                aria-controls={`evidence-${evidence.id}`}
                onClick={() =>
                  toggleEvidence(evidence.id)
                }
              >

                <div className="v2-evidence-details">

                  <div className="v2-evidence-question">
                    {answered && (
                      <CheckCircle
                        size={17}
                        className="v2-answered-icon"
                      />
                    )}

                    <span>
                      {evidence.question}
                    </span>
                  </div>

                  <div className="v2-evidence-meta">

                    <span className="v2-evidence-tag">
                      {getEvidenceCategory(evidence)}
                    </span>

                    <span className="v2-evidence-tag">
                      {getEvidenceTypeLabel(
                        evidence.type
                      )}
                    </span>

                    <span className="v2-evidence-id">
                      {evidence.id}
                    </span>

                  </div>

                  {answered && (
                    <div className="v2-evidence-answer">
                      Answer:{" "}
                      {formatEvidenceValue(
                        evidence,
                        value
                      )}
                    </div>
                  )}

                </div>

                {expanded ? (
                  <ChevronUp size={19} />
                ) : (
                  <ChevronDown size={19} />
                )}

              </button>

              {/* DYNAMIC INPUT */}

              {expanded && (
                <div
                  id={`evidence-${evidence.id}`}
                  className="v2-evidence-body"
                >
                  <EvidenceInput
                    evidence={evidence}
                    value={value}
                    disabled={disabled}
                    onChange={(newValue) =>
                      onEvidenceChange(
                        evidence.id,
                        newValue
                      )
                    }
                  />
                </div>
              )}

            </article>
          );
        })}

      </div>

      {/* EMPTY SEARCH RESULTS */}

      {filteredEvidences.length === 0 && (
        <div className="v2-evidence-empty">

          <SearchX size={38} />

          <h3>No matching evidence</h3>

          <p>
            Try another search term or change
            the selected category.
          </p>

          <button
            type="button"
            className="v2-secondary-button"
            disabled={disabled}
            onClick={() => {
              setSearch("");
              setCategory("all");
              setVisibleCount(PAGE_SIZE);
              setExpandedId(null);
            }}
          >
            Reset filters
          </button>

        </div>
      )}

      {/* LOAD MORE BUTTON */}

      {visibleCount < filteredEvidences.length && (
        <div className="v2-load-more">

          <button
            type="button"
            className="v2-secondary-button"
            disabled={disabled}
            onClick={() =>
              setVisibleCount(
                (current) => current + PAGE_SIZE
              )
            }
          >
            Load more evidence

            <ChevronDown size={17} />
          </button>

          <span className="v2-field-hint">
            {filteredEvidences.length -
              visibleEvidences.length}{" "}
            remaining
          </span>

        </div>
      )}

    </section>
  );
}
