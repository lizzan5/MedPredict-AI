
import {
  ClipboardCheck,
  Trash2,
  X,
  CheckCircle,
  MinusCircle,
  ClipboardList,
} from "lucide-react";

import {
  getSelectedEvidenceList,
  getEvidenceCounts,
  getEvidenceCategory,
} from "../../utils/evidenceUtils";

export default function SelectedEvidence({
  evidences = [],
  selected = {},
  onRemove,
  onClearAll,
  disabled = false,
}) {
  const selectedList = getSelectedEvidenceList(
    evidences,
    selected
  );

  const counts = getEvidenceCounts(selected);

  /* CLEAR ALL ANSWERS */

  function handleClearAll() {
    const confirmed = window.confirm(
      "Are you sure you want to clear all selected evidence?"
    );

    if (confirmed) {
      onClearAll();
    }
  }

  return (
    <section className="v2-panel v2-selected-panel">

      {/* SECTION HEADING */}

      <div className="v2-section-heading">
        <ClipboardCheck size={23} />

        <div>
          <h2>Selected evidence</h2>

          <p>
            Review your answers before
            running the analysis.
          </p>
        </div>
      </div>

      {/* EVIDENCE STATISTICS */}

      <div className="v2-evidence-statistics">

        <div className="v2-evidence-stat">
          <span>Answered</span>
          <strong>{counts.answered}</strong>
        </div>

        <div className="v2-evidence-stat v2-active-stat">
          <span>Active</span>
          <strong>{counts.active}</strong>
        </div>

        <div className="v2-evidence-stat v2-negative-stat">
          <span>Negative</span>
          <strong>{counts.negative}</strong>
        </div>

      </div>

      {/* EMPTY STATE */}

      {selectedList.length === 0 && (
        <div className="v2-selected-empty">

          <ClipboardList size={42} />

          <h3>No evidence selected</h3>

          <p>
            Search for relevant evidence and
            answer questions to begin.
          </p>

        </div>
      )}

      {/* SELECTED EVIDENCE LIST */}

      {selectedList.length > 0 && (
        <>
          <div className="v2-selected-list">

            {selectedList.map((evidence) => (
              <article
                key={evidence.id}
                className="v2-selected-item"
              >

                {/* STATUS ICON */}

                <div
                  className={`v2-selected-status ${
                    evidence.active
                      ? "v2-selected-active"
                      : "v2-selected-negative"
                  }`}
                >
                  {evidence.active ? (
                    <CheckCircle size={19} />
                  ) : (
                    <MinusCircle size={19} />
                  )}
                </div>

                {/* EVIDENCE DETAILS */}

                <div className="v2-selected-details">

                  <h4>{evidence.question}</h4>

                  <span className="v2-selected-category">
                    {getEvidenceCategory(evidence)}
                  </span>

                  <p className="v2-selected-value">
                    {evidence.displayValue}
                  </p>

                </div>

                {/* REMOVE BUTTON */}

                <button
                  type="button"
                  className="v2-remove-evidence"
                  disabled={disabled}
                  title="Remove answer"
                  aria-label={`Remove answer: ${evidence.question}`}
                  onClick={() =>
                    onRemove(evidence.id)
                  }
                >
                  <X size={17} />
                </button>

              </article>
            ))}

          </div>

          {/* CLEAR ALL BUTTON */}

          <div className="v2-selected-footer">

            <span>
              {counts.answered} evidence
              group(s) answered
            </span>

            <button
              type="button"
              className="v2-clear-all-button"
              disabled={disabled}
              onClick={handleClearAll}
            >
              <Trash2 size={15} />
              Clear all
            </button>

          </div>
        </>
      )}

      {/* INFORMATION NOTE */}

      <p className="v2-selected-note">
        Negative binary answers are recorded
        but do not count toward the minimum
        active evidence requirement.
        To edit an answer, reopen its question
        in the evidence selector.
      </p>

    </section>
  );
}
