
import { useEffect, useState } from "react";

import {
  Search,
  X,
  BrainCircuit,
  Stethoscope,
  ShieldAlert,
  CheckCircle2,
  LoaderCircle,
  RotateCcw,
} from "lucide-react";

import api from "../api";
import "./Prediction.css";

function formatSymptom(text) {
  return text
    .replaceAll("_", " ")
    .replace(/\s+/g, " ")
    .trim();
}

function Prediction() {
  const [symptoms, setSymptoms] = useState([]);
  const [selected, setSelected] = useState([]);
  const [search, setSearch] = useState("");
  const [result, setResult] = useState(null);
  const [saveHistory, setSaveHistory] = useState(false);
  const [loading, setLoading] = useState(false);
  const [fetching, setFetching] = useState(true);
  const [error, setError] = useState("");

  // Fetch symptoms from FastAPI
  useEffect(() => {
    async function fetchSymptoms() {
      try {
        const response = await api.get("/api/symptoms");

        setSymptoms(response.data.symptoms);
      } catch {
        setError(
          "Unable to load symptoms. Check the backend server."
        );
      } finally {
        setFetching(false);
      }
    }

    fetchSymptoms();
  }, []);

  // Add or remove a symptom
  function toggleSymptom(symptom) {
    if (loading) return;

    setResult(null);
    setError("");

    setSelected((previous) =>
      previous.includes(symptom)
        ? previous.filter((item) => item !== symptom)
        : [...previous, symptom]
    );
  }

  // Search symptoms
  const filteredSymptoms = symptoms.filter((symptom) =>
    formatSymptom(symptom)
      .toLowerCase()
      .includes(search.trim().toLowerCase())
  );

  // Clear selected symptoms
  function clearSelection() {
    setSelected([]);
    setResult(null);
    setError("");
    setSearch("");
  }

  // Send prediction request
  async function handlePrediction() {
    if (selected.length === 0) {
      setError("Please select at least one symptom.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await api.post("/api/predict", {
        symptoms: selected,
        save_history: saveHistory,
      });

      setResult(response.data);
    } catch (err) {
      const detail = err.response?.data?.detail;

      setError(
        typeof detail === "string"
          ? detail
          : "Prediction failed. Check the backend server."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="prediction-page">

      {/* PAGE HEADING */}

      <div className="prediction-heading">
        <div>
          <span className="eyebrow">
            AI CLASSIFICATION
          </span>

          <h1>Symptom analysis</h1>

          <p>
            Explore disease classification using the
            trained Machine Learning model.
          </p>
        </div>

        <button
          className="reset-button"
          onClick={clearSelection}
          disabled={loading}
        >
          <RotateCcw size={17} />
          Reset
        </button>
      </div>

      {/* DISCLAIMER */}

      <div className="prediction-warning">
        <ShieldAlert size={22} />

        <p>
          Use fictional demonstration data only.
          This application cannot diagnose medical
          conditions.
        </p>
      </div>

      {error && (
        <div className="error-message" role="alert">
          {error}
        </div>
      )}

      <div className="prediction-grid">

        {/* LEFT PANEL */}

        <section className="panel symptom-panel">

          <div className="prediction-panel-heading">
            <div className="prediction-icon">
              <Stethoscope size={23} />
            </div>

            <div>
              <h2>Select symptoms</h2>
              <p>
                Choose from {symptoms.length} available symptoms
              </p>
            </div>
          </div>

          {/* SEARCH */}

          <div className="symptom-search">
            <Search size={20} />

            <input
              type="text"
              aria-label="Search symptoms"
              placeholder="Search symptoms..."
              value={search}
              onChange={(event) =>
                setSearch(event.target.value)
              }
            />

            {search && (
              <button
                onClick={() => setSearch("")}
                aria-label="Clear search"
              >
                <X size={17} />
              </button>
            )}
          </div>

          {/* SELECTED COUNT */}

          <div className="selected-header">
            <span>
              {selected.length} symptoms selected
            </span>

            <button
              className="clear-button"
              onClick={clearSelection}
              disabled={loading}
            >
              Clear all
            </button>
          </div>

          {/* SELECTED SYMPTOM TAGS */}

          <div className="selected-tags">
            {selected.map((symptom) => (
              <button
                key={symptom}
                className="symptom-tag"
                disabled={loading}
                onClick={() => toggleSymptom(symptom)}
              >
                {formatSymptom(symptom)}

                <X size={14} />
              </button>
            ))}
          </div>

          {/* SYMPTOM LIST */}

          <div className="symptom-list">

            {fetching ? (
              <p className="muted">
                Loading symptoms...
              </p>
            ) : (
              <>
                {filteredSymptoms.map((symptom) => (
                  <label
                    key={symptom}
                    className={`symptom-option ${
                      selected.includes(symptom)
                        ? "selected"
                        : ""
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={selected.includes(symptom)}
                      disabled={loading}
                      onChange={() =>
                        toggleSymptom(symptom)
                      }
                    />

                    <span>
                      {formatSymptom(symptom)}
                    </span>
                  </label>
                ))}

                {filteredSymptoms.length === 0 && (
                  <p className="no-symptoms">
                    No matching symptoms found.
                  </p>
                )}
              </>
            )}
          </div>

          {/* SAVE HISTORY */}

          <label className="save-option">
            <input
              type="checkbox"
              checked={saveHistory}
              disabled={loading}
              onChange={(event) =>
                setSaveHistory(event.target.checked)
              }
            />

            Save fictional demonstration to history
          </label>

          {/* PREDICT BUTTON */}

          <button
            className="primary-button analyze-button"
            disabled={
              loading ||
              fetching ||
              selected.length === 0
            }
            onClick={handlePrediction}
          >
            {loading ? (
              <>
                <LoaderCircle
                  size={20}
                  className="spinner"
                />
                Analyzing symptoms...
              </>
            ) : (
              <>
                <BrainCircuit size={20} />
                Analyze symptoms
              </>
            )}
          </button>

        </section>

        {/* RIGHT PANEL */}

        <section className="panel result-panel">

          <div className="prediction-panel-heading">
            <div className="prediction-icon">
              <BrainCircuit size={23} />
            </div>

            <div>
              <h2>Analysis results</h2>
              <p>Machine Learning model output</p>
            </div>
          </div>

          {loading ? (
            <div className="prediction-empty">
              <LoaderCircle
                size={55}
                className="spinner"
              />

              <h3>Analyzing symptoms</h3>

              <p>
                Processing the selected symptom pattern.
              </p>
            </div>
          ) : result ? (
            <div className="prediction-result">

              {/* MAIN PREDICTION */}

              <div className="result-highlight">
                <span>HIGHEST-SCORING MODEL CLASS</span>

                <h2>{result.prediction}</h2>

                <p>Logistic Regression output</p>
              </div>

              {/* TOP THREE PREDICTIONS */}

              <h3 className="scores-heading">
                Top three model scores
              </h3>

              {result.top_predictions.map(
                (item, index) => (
                  <div
                    className="score-item"
                    key={item.disease}
                  >
                    <div className="score-label">
                      <span>{item.disease}</span>

                      <strong>
                        {Number(item.score).toFixed(2)}%
                      </strong>
                    </div>

                    <div className="progress-track">
                      <div
                        className={`progress-fill rank-${index}`}
                        style={{
                          width: `${Math.min(
                            100,
                            Math.max(0, Number(item.score))
                          )}%`,
                        }}
                      />
                    </div>
                  </div>
                )
              )}

              {result.saved && (
                <div className="saved-message">
                  <CheckCircle2 size={18} />
                  Demonstration saved to history.
                </div>
              )}

              <div className="notice">
                These scores are model outputs, not
                clinically validated probabilities.
                Do not use them for medical decisions.
              </div>

            </div>
          ) : (
            <div className="prediction-empty">

              <div className="empty-icon">
                <Stethoscope size={48} />
              </div>

              <h3>No analysis yet</h3>

              <p>
                Select symptoms and click Analyze symptoms
                to view the model predictions.
              </p>

            </div>
          )}

        </section>

      </div>
    </div>
  );
}

export default Prediction;
