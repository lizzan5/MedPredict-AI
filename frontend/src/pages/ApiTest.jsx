
import { useState } from "react";

import apiV2 from "../services/apiV2";

export default function ApiTest() {
  const [results, setResults] = useState([]);
  const [running, setRunning] = useState(false);

  async function runTests() {
    setRunning(true);
    setResults([]);

    const tests = [
      {
        name: "System health",
        execute: apiV2.getHealth,
        validate: (data) =>
          data.status === "ready" &&
          data.loaded_models === 5,
      },
      {
        name: "Evidence catalog",
        execute: apiV2.getEvidences,
        validate: (data) =>
          data.total === 223 &&
          data.evidences.length === 223,
      },
      {
        name: "Disease catalog",
        execute: apiV2.getDiseases,
        validate: (data) =>
          data.total === 49 &&
          data.diseases.length === 49,
      },
      {
        name: "Performance report",
        execute: apiV2.getPerformance,
        validate: (data) =>
          data.dataset.name === "DDXPlus" &&
          data.model_comparison.length === 10,
      },
      {
        name: "Uncertainty thresholds",
        execute: apiV2.getThresholds,
        validate: (data) =>
          data.validated === false &&
          data.minimum_active_evidence === 5,
      },
      {
        name: "Guarded prediction",
        execute: () =>
          apiV2.predictDisease({
            age: 25,
            sex: "M",
            evidences: {
              E_91: true,
              E_201: true,
              E_97: true,
              E_59: 4,
              E_55: ["V_89", "V_108"],
            },
            top_k: 5,
          }),
        validate: (data) =>
          data.status === "uncertain" &&
          data.display_predictions === false &&
          data.prediction === null &&
          data.top_predictions.length === 0,
      },
      {
        name: "Insufficient evidence",
        execute: () =>
          apiV2.predictDisease({
            age: 25,
            sex: "M",
            evidences: {},
            top_k: 5,
          }),
        validate: (data) =>
          data.status === "insufficient_evidence" &&
          data.inference_performed === false,
      },
    ];

    for (const test of tests) {
      const start = performance.now();

      try {
        const data = await test.execute();

        const passed = test.validate(data);

        setResults((previous) => [
          ...previous,
          {
            name: test.name,
            status: passed ? "PASSED" : "FAILED",
            time: performance.now() - start,
            error: passed
              ? null
              : "Unexpected response data.",
          },
        ]);
      } catch (error) {
        setResults((previous) => [
          ...previous,
          {
            name: test.name,
            status: "FAILED",
            time: performance.now() - start,
            error: apiV2.getApiError(error),
          },
        ]);
      }
    }

    setRunning(false);
  }

  const passed = results.filter(
    (result) => result.status === "PASSED"
  ).length;

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#080f1e",
        color: "#f8fafc",
        padding: "40px 20px",
        fontFamily: "Arial, sans-serif",
      }}
    >
      <div
        style={{
          maxWidth: "900px",
          margin: "0 auto",
        }}
      >
        <h1>MedPredict AI V2</h1>

        <p style={{ color: "#94a3b8" }}>
          Frontend API Integration Test
        </p>

        <button
          onClick={runTests}
          disabled={running}
          style={{
            padding: "12px 24px",
            background: "#0d9488",
            color: "white",
            border: "none",
            borderRadius: "8px",
            cursor: running ? "wait" : "pointer",
            margin: "20px 0",
          }}
        >
          {running ? "Running tests..." : "Run API Tests"}
        </button>

        {results.map((result) => (
          <div
            key={result.name}
            style={{
              background: "#111d30",
              padding: "18px",
              borderRadius: "10px",
              marginBottom: "12px",
              border: "1px solid #263449",
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                gap: "12px",
                flexWrap: "wrap",
              }}
            >
              <strong>{result.name}</strong>

              <strong
                style={{
                  color:
                    result.status === "PASSED"
                      ? "#22c55e"
                      : "#ef4444",
                }}
              >
                {result.status}
              </strong>
            </div>

            <p style={{ color: "#94a3b8" }}>
              Response time: {result.time.toFixed(2)} ms
            </p>

            {result.error && (
              <p style={{ color: "#ef4444" }}>
                {result.error}
              </p>
            )}
          </div>
        ))}

        {results.length > 0 && (
          <h2>
            Tests passed: {passed}/{results.length}
          </h2>
        )}

        {!running && results.length === 7 && (
          <p
            style={{
              color: passed === 7
                ? "#22c55e"
                : "#ef4444",
            }}
          >
            {passed === 7
              ? "All frontend API tests passed."
              : "Some frontend API tests failed."}
          </p>
        )}
      </div>
    </div>
  );
}
