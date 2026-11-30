
import { useEffect, useState } from "react";

import {
  History as HistoryIcon,
  Search,
  Download,
  Trash2,
  Database,
  HeartPulse,
  BarChart3,
  RefreshCw,
  LoaderCircle,
  AlertTriangle,
  X,
} from "lucide-react";

import api from "../api";
import "./History.css";

// Convert database records into a consistent format
function normalizeRecord(record) {
  if (Array.isArray(record)) {
    return {
      id: record[0],
      symptoms: record[1],
      prediction: record[2],
      score: record[3],
      timestamp: record[4],
    };
  }

  return {
    id: record.id,
    symptoms: record.symptoms,
    prediction:
      record.prediction ??
      record.predicted_disease ??
      record.disease,
    score:
      record.score ??
      record.confidence ??
      record.model_score,
    timestamp:
      record.timestamp ??
      record.created_at ??
      record.date,
  };
}

// Format symptom names
function formatSymptoms(value) {
  const text = Array.isArray(value)
    ? value.join(", ")
    : String(value ?? "");

  return text.replaceAll("_", " ");
}

// Format model score
function formatScore(score) {
  if (score == null || !Number.isFinite(Number(score))) {
    return "—";
  }

  return `${Number(score).toFixed(2)}%`;
}

function History() {
  const [records, setRecords] = useState([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [deleting, setDeleting] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  // Fetch prediction history
  async function fetchHistory() {
    setLoading(true);
    setError("");

    try {
      const response = await api.get("/api/history");

      const data = Array.isArray(response.data)
        ? response.data
        : response.data.history ?? response.data.records;

      if (!Array.isArray(data)) {
        throw new Error("Unexpected history response");
      }

      setRecords(data.map(normalizeRecord));
    } catch {
      setError(
        "Unable to load prediction history."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    fetchHistory();
  }, []);

  // Filter records
  const filteredRecords = records.filter((record) => {
    const query = search.trim().toLowerCase();

    return [
      record.id,
      formatSymptoms(record.symptoms),
      record.prediction,
      record.timestamp,
    ].some((value) =>
      String(value ?? "")
        .toLowerCase()
        .includes(query)
    );
  });

  // Calculate statistics
  const uniqueDiseases = new Set(
    records.map((record) => record.prediction)
      .filter(Boolean)
  ).size;

  const validScores = records
    .filter(
      (record) =>
        record.score != null &&
        Number.isFinite(Number(record.score))
    )
    .map((record) => Number(record.score));

  const averageScore = validScores.length
    ? validScores.reduce((sum, score) => sum + score, 0) /
      validScores.length
    : null;

  // Download CSV
  function downloadCSV() {
    const headers = [
      "ID",
      "Symptoms",
      "Predicted Class",
      "Model Score (%)",
      "Date and Time",
    ];

    function escapeCSV(value) {
      let text = String(value ?? "");

      // Prevent spreadsheet formula injection
      if (/^[=+\-@\t\r\n]/.test(text.trimStart())) {
        text = "'" + text;
      }

      return `"${text.replaceAll('"', '""')}"`;
    }

    const rows = filteredRecords.map((record) => [
      record.id,
      formatSymptoms(record.symptoms),
      record.prediction,
      record.score,
      record.timestamp,
    ]);

    const csv = [headers, ...rows]
      .map((row) => row.map(escapeCSV).join(","))
      .join("\r\n");

    const blob = new Blob(
      ["\uFEFF", csv],
      { type: "text/csv;charset=utf-8;" }
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = "prediction_history.csv";

    document.body.appendChild(link);
    link.click();
    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // Delete all prediction history
  async function deleteHistory() {
    setDeleting(true);
    setError("");
    setSuccess("");

    try {
      await api.delete("/api/history");

      setRecords([]);
      setShowConfirm(false);

      setSuccess(
        "Prediction history cleared successfully."
      );
    } catch {
      setError(
        "Unable to clear prediction history."
      );
      setShowConfirm(false);
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div className="history-page">

      {/* PAGE HEADING */}

      <div className="history-heading">
        <div>
          <span className="eyebrow">
            PREDICTION RECORDS
          </span>

          <h1>Prediction History</h1>

          <p>
            Explore and manage saved fictional
            demonstration records.
          </p>
        </div>

        <button
          className="history-secondary-button"
          onClick={fetchHistory}
          disabled={loading || deleting}
        >
          <RefreshCw
            size={17}
            className={loading ? "spinner" : ""}
          />
          Refresh
        </button>
      </div>

      {/* MESSAGES */}

      {error && (
        <div className="error-message" role="alert">
          {error}
        </div>
      )}

      {success && (
        <div className="history-success">
          {success}
        </div>
      )}

      {/* STATISTICS */}

      <div className="history-stats">

        <div className="stat-card">
          <div className="stat-icon">
            <Database size={24} />
          </div>

          <p>Total predictions</p>
          <h2>{records.length}</h2>
        </div>

        <div className="stat-card">
          <div className="stat-icon">
            <HeartPulse size={24} />
          </div>

          <p>Unique predicted classes</p>
          <h2>{uniqueDiseases}</h2>
        </div>

        <div className="stat-card">
          <div className="stat-icon">
            <BarChart3 size={24} />
          </div>

          <p>Average model score</p>
          <h2>{formatScore(averageScore)}</h2>
        </div>

      </div>

      {/* HISTORY TABLE */}

      <section className="panel">

        <div className="history-table-heading">
          <div>
            <h2>Prediction records</h2>

            <p className="muted">
              Saved Machine Learning demonstrations
            </p>
          </div>

          <div className="history-actions">

            <button
              className="history-export-button"
              onClick={downloadCSV}
              disabled={
                loading ||
                deleting ||
                filteredRecords.length === 0
              }
            >
              <Download size={17} />
              Export CSV
            </button>

            <button
              className="history-delete-button"
              onClick={() => setShowConfirm(true)}
              disabled={
                loading ||
                deleting ||
                records.length === 0
              }
            >
              <Trash2 size={17} />
              Clear history
            </button>

          </div>
        </div>

        {/* SEARCH BAR */}

        <div className="history-search">
          <Search size={20} />

          <input
            type="text"
            aria-label="Search prediction history"
            placeholder="Search by disease, symptoms or date..."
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

        {/* TABLE CONTENT */}

        {loading ? (
          <div className="history-empty">
            <LoaderCircle
              size={42}
              className="spinner"
            />

            <p>Loading prediction history...</p>
          </div>
        ) : filteredRecords.length === 0 ? (
          <div className="history-empty">

            <HistoryIcon size={48} />

            <h3>
              {search
                ? "No matching records"
                : "No prediction history"}
            </h3>

            <p>
              {search
                ? "Try searching with another keyword."
                : "Save a demonstration from the Prediction page."}
            </p>

          </div>
        ) : (
          <div className="history-table-wrapper">

            <table className="history-table">

              <thead>
                <tr>
                  <th>ID</th>
                  <th>Symptoms</th>
                  <th>Predicted class</th>
                  <th>Model score</th>
                  <th>Date and time</th>
                </tr>
              </thead>

              <tbody>
                {filteredRecords.map((record, index) => (
                  <tr key={record.id ?? index}>

                    <td>#{record.id}</td>

                    <td className="history-symptoms">
                      {formatSymptoms(record.symptoms)}
                    </td>

                    <td>
                      <span className="disease-tag">
                        {record.prediction ?? "—"}
                      </span>
                    </td>

                    <td>
                      <span className="history-score">
                        {formatScore(record.score)}
                      </span>
                    </td>

                    <td className="history-date">
                      {record.timestamp ?? "—"}
                    </td>

                  </tr>
                ))}
              </tbody>

            </table>

          </div>
        )}

        <div className="history-table-footer">
          Showing {filteredRecords.length} of{" "}
          {records.length} records
        </div>

      </section>

      {/* DISCLAIMER */}

      <div className="notice">
        Saved records contain experimental model outputs.
        Model scores are not clinical probabilities.
        Use fictional demonstration data only.
      </div>

      {/* DELETE CONFIRMATION */}

      {showConfirm && (
        <div className="history-modal-overlay">

          <div
            className="history-modal"
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="delete-title"
          >

            <div className="delete-modal-icon">
              <AlertTriangle size={30} />
            </div>

            <h2 id="delete-title">
              Clear prediction history?
            </h2>

            <p>
              This will permanently delete all saved
              prediction records from the database.
              This action cannot be undone.
            </p>

            <div className="history-modal-actions">

              <button
                className="history-secondary-button"
                onClick={() => setShowConfirm(false)}
                disabled={deleting}
                autoFocus
              >
                Cancel
              </button>

              <button
                className="history-delete-button"
                onClick={deleteHistory}
                disabled={deleting}
              >
                {deleting
                  ? "Deleting..."
                  : "Delete all records"}
              </button>

            </div>

          </div>

        </div>
      )}

    </div>
  );
}

export default History;
