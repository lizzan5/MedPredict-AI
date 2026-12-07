
import {
  Check,
  X,
  RotateCcw,
  AlertCircle,
} from "lucide-react";

import {
  isEvidenceAnswered,
} from "../../utils/evidenceUtils";

export default function EvidenceInput({
  evidence,
  value,
  onChange,
  disabled = false,
}) {
  const options = (evidence.options || []).filter(
    (option) => option.supported !== false
  );

  const answered = isEvidenceAnswered(value);

  function handleMultipleChoice(optionValue) {
    const currentValues = Array.isArray(value)
      ? value
      : [];

    const alreadySelected =
      currentValues.includes(optionValue);

    const updatedValues = alreadySelected
      ? currentValues.filter(
          (item) => item !== optionValue
        )
      : [...currentValues, optionValue];

    onChange(updatedValues);
  }

  function renderInput() {

    /* BINARY EVIDENCE */

    if (evidence.type === "B") {
      return (
        <div className="v2-binary-options">

          <button
            type="button"
            disabled={disabled}
            aria-pressed={value === true}
            className={`v2-binary-button ${
              value === true
                ? "v2-binary-yes-active"
                : ""
            }`}
            onClick={() => onChange(true)}
          >
            <Check size={17} />
            Yes
          </button>

          <button
            type="button"
            disabled={disabled}
            aria-pressed={value === false}
            className={`v2-binary-button ${
              value === false
                ? "v2-binary-no-active"
                : ""
            }`}
            onClick={() => onChange(false)}
          >
            <X size={17} />
            No
          </button>

        </div>
      );
    }

    /* CATEGORICAL EVIDENCE */

    if (evidence.type === "C") {
      const selectedIndex = options.findIndex(
        (option) => option.value === value
      );

      return (
        <select
          className="v2-form-input"
          aria-label={evidence.question}
          disabled={disabled}
          value={
            selectedIndex === -1
              ? ""
              : String(selectedIndex)
          }
          onChange={(event) => {
            const index = event.target.value;

            if (index === "") {
              onChange(null);
              return;
            }

            onChange(
              options[Number(index)].value
            );
          }}
        >
          <option value="">
            Select an answer
          </option>

          {options.map((option, index) => (
            <option
              key={index}
              value={String(index)}
            >
              {option.label}
            </option>
          ))}
        </select>
      );
    }

    /* MULTIPLE-CHOICE EVIDENCE */

    if (evidence.type === "M") {
      const selectedValues = Array.isArray(value)
        ? value
        : [];

      return (
        <div className="v2-multiple-options">

          <p className="v2-field-hint">
            Select all applicable options.
          </p>

          <div className="v2-checkbox-list">

            {options.map((option, index) => {
              const checked =
                selectedValues.includes(
                  option.value
                );

              return (
                <label
                  key={index}
                  className={`v2-checkbox-option ${
                    checked
                      ? "v2-checkbox-selected"
                      : ""
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={disabled}
                    onChange={() =>
                      handleMultipleChoice(
                        option.value
                      )
                    }
                  />

                  <span>{option.label}</span>
                </label>
              );
            })}

          </div>

          <span className="v2-field-hint">
            {selectedValues.length} option(s)
            selected
          </span>

        </div>
      );
    }

    /* UNSUPPORTED EVIDENCE TYPE */

    return (
      <div className="v2-information-notice">
        <AlertCircle size={18} />

        <p>
          This evidence type is not supported.
        </p>
      </div>
    );
  }

  return (
    <div className="v2-evidence-input">

      {renderInput()}

      {answered && (
        <button
          type="button"
          className="v2-clear-answer"
          disabled={disabled}
          onClick={() => onChange(null)}
        >
          <RotateCcw size={14} />
          Clear answer
        </button>
      )}

    </div>
  );
}
