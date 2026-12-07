
import {
  UserRound,
  CalendarDays,
  Info,
} from "lucide-react";

export default function PatientInformation({
  age,
  sex,
  onAgeChange,
  onSexChange,
  errors = {},
  disabled = false,
}) {
  return (
    <section className="v2-panel v2-patient-panel">

      {/* SECTION HEADING */}

      <div className="v2-section-heading">
        <UserRound size={23} />

        <div>
          <h2>Patient information</h2>

          <p>
            Enter demographic information
            for the research analysis.
          </p>
        </div>
      </div>

      {/* PATIENT INPUTS */}

      <div className="v2-patient-grid">

        {/* AGE INPUT */}

        <div className="v2-form-group">

          <label htmlFor="patient-age">
            <CalendarDays size={16} />
            Age (years)
            <span className="v2-required">*</span>
          </label>

          <input
            id="patient-age"
            type="number"
            min="0"
            max="120"
            step="any"
            value={age}
            placeholder="Enter age"
            disabled={disabled}
            onChange={(event) =>
              onAgeChange(event.target.value)
            }
            className={
              errors.age
                ? "v2-form-input v2-input-error"
                : "v2-form-input"
            }
            aria-invalid={Boolean(errors.age)}
            aria-describedby={
              errors.age ? "patient-age-error" : undefined
            }
          />

          {errors.age && (
            <span
              id="patient-age-error"
              className="v2-field-error"
            >
              {errors.age}
            </span>
          )}

          <span className="v2-field-hint">
            Supported range: 0–120 years
          </span>

        </div>

        {/* SEX INPUT */}

        <div className="v2-form-group">

          <label htmlFor="patient-sex">
            <UserRound size={16} />
            Sex
            <span className="v2-required">*</span>
          </label>

          <select
            id="patient-sex"
            value={sex}
            disabled={disabled}
            onChange={(event) =>
              onSexChange(event.target.value)
            }
            className={
              errors.sex
                ? "v2-form-input v2-input-error"
                : "v2-form-input"
            }
            aria-invalid={Boolean(errors.sex)}
            aria-describedby={
              errors.sex ? "patient-sex-error" : undefined
            }
          >
            <option value="">
              Select sex
            </option>

            <option value="M">
              Male
            </option>

            <option value="F">
              Female
            </option>
          </select>

          {errors.sex && (
            <span
              id="patient-sex-error"
              className="v2-field-error"
            >
              {errors.sex}
            </span>
          )}

          <span className="v2-field-hint">
            Based on supported dataset categories
          </span>

        </div>

      </div>

      {/* INFORMATION NOTICE */}

      <div className="v2-information-notice">
        <Info size={18} />

        <p>
          Age and sex are input features used
          by the machine learning models.
          The available sex categories reflect
          the limitations of the DDXPlus dataset.
          Do not enter personally identifying
          information.
        </p>
      </div>

    </section>
  );
}
