
import { useEffect, useState } from "react";

import {
    Target,
    Crosshair,
    Activity,
    Scan,
    BrainCircuit,
    Trophy,
    LoaderCircle,
    ShieldAlert,
    ImageOff,
} from "lucide-react";

import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend,
    ResponsiveContainer,
} from "recharts";

import api, { BASE_URL } from "../api";
import "./Performance.css";

// Convert decimal metrics into percentages
function toPercentage(value) {
    if (
        value == null ||
        value === "" ||
        !Number.isFinite(Number(value))
    ) {
        return null;
    }

    return Number((Number(value) * 100).toFixed(2));
}

function formatPercentage(value) {
    return value == null
        ? "—"
        : `${value.toFixed(2)}%`;
}

// Support common CSV column names
function normalizeRecord(record) {
    const fields = Object.fromEntries(
        Object.entries(record).map(([key, value]) => [
            key.toLowerCase().replace(/[^a-z0-9]/g, ""),
            value,
        ])
    );

    return {
        name:
            fields.model ??
            fields.algorithm ??
            "Unknown model",

        Accuracy: toPercentage(fields.accuracy),

        Precision: toPercentage(
            fields.precision ?? fields.precisionmacro
        ),

        Recall: toPercentage(
            fields.recall ?? fields.recallmacro
        ),

        F1: toPercentage(
            fields.f1score ?? fields.f1 ?? fields.f1macro
        ),

        trainingTime:
            fields.trainingtime ??
            fields.trainingtimeseconds ??
            fields.trainingtimes ??
            null,
    };
}

const visualizations = [
    {
        title: "Confusion Matrix",
        file: "confusion_matrix.png",
        description:
            "Comparison of actual and predicted disease classes.",
    },
    {
        title: "Disease Distribution",
        file: "disease_distribution.png",
        description:
            "Distribution of disease classes in the dataset.",
    },
    {
        title: "Top Symptoms",
        file: "top_symptoms.png",
        description:
            "Most frequently occurring symptom features.",
    },
    {
        title: "Symptom Correlation",
        file: "correlation.png",
        description:
            "Relationships between symptom features.",
    },
    {
        title: "Symptom Count Distribution",
        file: "symptom_count.png",
        description:
            "Number of symptoms present in each record.",
    },
];

function MetricCard({ icon: Icon, label, value }) {
    return (
        <div className="stat-card">
            <div className="stat-icon">
                <Icon size={24} />
            </div>

            <p>{label}</p>

            <h2>{formatPercentage(value)}</h2>
        </div>
    );
}

function VisualizationCard({ item }) {
    const [failed, setFailed] = useState(false);

    return (
        <div className="visualization-card">
            <h3>{item.title}</h3>

            <p>{item.description}</p>

            {failed ? (
                <div className="image-placeholder">
                    <ImageOff size={35} />
                    <span>Visualization unavailable</span>
                    <small>{item.file}</small>
                </div>
            ) : (
                <a
                    href={`${BASE_URL}/visualizations/${item.file}`}
                    target="_blank"
                    rel="noopener noreferrer"
                >
                    <img
                        src={`${BASE_URL}/visualizations/${item.file}`}
                        alt={item.title}
                        loading="lazy"
                        onError={() => setFailed(true)}
                    />
                </a>
            )}
        </div>
    );
}

function Performance() {
    const [models, setModels] = useState([]);
    const [selectedModel, setSelectedModel] =
        useState("Logistic Regression");

    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");

    useEffect(() => {
        async function fetchPerformance() {
            try {
                const response = await api.get(
                    "/api/performance"
                );

                const data = Array.isArray(response.data)
                    ? response.data
                    : response.data.models ??
                    response.data.performance;

                if (!Array.isArray(data)) {
                    throw new Error(
                        "Invalid performance response"
                    );
                }

                setModels(data.map(normalizeRecord));
            } catch {
                setError(
                    "Unable to load model performance data."
                );
            } finally {
                setLoading(false);
            }
        }

        fetchPerformance();
    }, []);

    const activeModel = models.find(
        (model) => model.name === selectedModel
    );

    const rankedModels = [...models].sort(
        (a, b) =>
            (b.Accuracy ?? -1) - (a.Accuracy ?? -1)
    );

    const hasTrainingTime = models.some(
        (model) => model.trainingTime != null
    );

    const chartData = models.map((model) => ({
        ...model,

        shortName:
            model.name === "Logistic Regression"
                ? "LR"
                : model.name === "Random Forest"
                    ? "RF"
                    : model.name === "Naive Bayes"
                        ? "NB"
                        : model.name === "Decision Tree"
                            ? "DT"
                            : model.name,
    }));

    return (
        <div className="performance-page">

            {/* PAGE HEADING */}

            <div className="performance-heading">
                <span className="eyebrow">
                    MODEL EVALUATION
                </span>

                <h1>Model Performance</h1>

                <p>
                    Explore evaluation metrics, algorithm
                    comparisons and dataset visualizations.
                </p>
            </div>

            {/* LIMITATIONS */}

            <div className="performance-warning">
                <ShieldAlert size={23} />

                <p>
                    These results are based on a small
                    experimental dataset. High evaluation
                    scores do not establish clinical reliability.
                </p>
            </div>

            {error && (
                <div className="error-message">
                    {error}
                </div>
            )}

            {loading ? (
                <div className="panel performance-loading">
                    <LoaderCircle
                        size={45}
                        className="spinner"
                    />

                    <p>Loading evaluation metrics...</p>
                </div>
            ) : (
                <>

                    {/* MODEL SELECTION */}

                    <section className="panel model-selector">

                        <div className="model-selector-info">
                            <BrainCircuit size={32} />

                            <div>
                                <h2>Evaluation metrics</h2>

                                <p className="muted">
                                    Select an algorithm to explore
                                    its performance.
                                </p>
                            </div>
                        </div>

                        <select
                            aria-label="Select machine learning model"
                            value={selectedModel}
                            onChange={(event) =>
                                setSelectedModel(event.target.value)
                            }
                        >
                            {models.map((model) => (
                                <option
                                    key={model.name}
                                    value={model.name}
                                >
                                    {model.name}
                                </option>
                            ))}
                        </select>

                    </section>

                    {/* METRIC CARDS */}

                    <div className="performance-stats">

                        <MetricCard
                            icon={Target}
                            label="Accuracy"
                            value={activeModel?.Accuracy}
                        />

                        <MetricCard
                            icon={Crosshair}
                            label="Precision"
                            value={activeModel?.Precision}
                        />

                        <MetricCard
                            icon={Scan}
                            label="Recall"
                            value={activeModel?.Recall}
                        />

                        <MetricCard
                            icon={Activity}
                            label="F1 Score"
                            value={activeModel?.F1}
                        />

                    </div>

                    {/* COMPARISON CHART */}

                    <section className="panel">

                        <h2>Algorithm Comparison</h2>

                        <p className="muted">
                            Comparison of Machine Learning
                            evaluation metrics.
                        </p>

                        <div className="performance-chart">

                            <ResponsiveContainer
                                width="100%"
                                height={350}
                            >
                                <BarChart data={chartData}>

                                    <CartesianGrid
                                        stroke="#263449"
                                        strokeDasharray="3 3"
                                    />

                                    <XAxis
                                        dataKey="shortName"
                                        stroke="#94a3b8"
                                        fontSize={12}
                                    />

                                    <YAxis
                                        domain={[0, 100]}
                                        unit="%"
                                        stroke="#94a3b8"
                                    />

                                    <Tooltip
                                        cursor={{
                                            fill: "rgba(20, 184, 166, 0.08)",
                                        }}
                                        contentStyle={{
                                            background: "#0f192b",
                                            border: "1px solid #20545b",
                                            borderRadius: "12px",
                                            padding: "12px",
                                            boxShadow: "0 10px 30px #0005",
                                        }}
                                        labelStyle={{
                                            color: "#f1f5f9",
                                            fontWeight: 600,
                                        }}
                                        formatter={(value) => `${value}%`}
                                    />

                                    <Legend />

                                    <Bar
                                        dataKey="Accuracy"
                                        fill="#14b8a6"
                                        radius={[4, 4, 0, 0]}
                                    />

                                    <Bar
                                        dataKey="Precision"
                                        fill="#818cf8"
                                        radius={[4, 4, 0, 0]}
                                    />

                                    <Bar
                                        dataKey="Recall"
                                        fill="#38bdf8"
                                        radius={[4, 4, 0, 0]}
                                    />

                                    <Bar
                                        dataKey="F1"
                                        name="F1 Score"
                                        fill="#f59e0b"
                                        radius={[4, 4, 0, 0]}
                                    />

                                </BarChart>
                            </ResponsiveContainer>

                        </div>

                    </section>

                    {/* LEADERBOARD */}

                    <section className="panel">

                        <div className="leaderboard-heading">
                            <Trophy size={24} />

                            <h2>Algorithm Leaderboard</h2>
                        </div>

                        <p className="muted">
                            Algorithms sorted by evaluation accuracy.
                        </p>

                        <div className="performance-table-wrapper">

                            <table className="performance-table">

                                <thead>
                                    <tr>
                                        <th>Model</th>
                                        <th>Accuracy</th>
                                        <th>Precision</th>
                                        <th>Recall</th>
                                        <th>F1 Score</th>

                                        {hasTrainingTime && (
                                            <th>Training Time</th>
                                        )}
                                    </tr>
                                </thead>

                                <tbody>
                                    {rankedModels.map((model) => (
                                        <tr key={model.name}>

                                            <td>
                                                <div className="model-name">
                                                    {model.name}

                                                    {model.name ===
                                                        "Logistic Regression" && (
                                                            <span className="selected-model">
                                                                Deployed
                                                            </span>
                                                        )}
                                                </div>
                                            </td>

                                            <td>
                                                {formatPercentage(
                                                    model.Accuracy
                                                )}
                                            </td>

                                            <td>
                                                {formatPercentage(
                                                    model.Precision
                                                )}
                                            </td>

                                            <td>
                                                {formatPercentage(
                                                    model.Recall
                                                )}
                                            </td>

                                            <td>
                                                {formatPercentage(model.F1)}
                                            </td>

                                            {hasTrainingTime && (
                                                <td>
                                                    {model.trainingTime ?? "—"}
                                                </td>
                                            )}

                                        </tr>
                                    ))}
                                </tbody>

                            </table>

                        </div>

                    </section>

                </>
            )}

            {/* VISUALIZATIONS */}

            <section className="panel">

                <h2>Evaluation Visualizations</h2>

                <p className="muted">
                    Charts generated during data analysis
                    and model evaluation. Click an available
                    image to view it in full size.
                </p>

                <div className="visualization-grid">
                    {visualizations.map((item) => (
                        <VisualizationCard
                            key={item.file}
                            item={item}
                        />
                    ))}
                </div>

            </section>

            {/* METRIC EXPLANATIONS */}

            <section className="panel">

                <h2>Understanding Evaluation Metrics</h2>

                <div className="metric-explanations">

                    <div>
                        <h3>Accuracy</h3>
                        <p>
                            Proportion of all predictions that
                            are correct.
                        </p>
                    </div>

                    <div>
                        <h3>Precision</h3>
                        <p>
                            Proportion of predictions for a
                            class that are correct.
                        </p>
                    </div>

                    <div>
                        <h3>Recall</h3>
                        <p>
                            Proportion of actual class samples
                            correctly identified.
                        </p>
                    </div>

                    <div>
                        <h3>F1 Score</h3>
                        <p>
                            Harmonic mean of precision and recall.
                        </p>
                    </div>

                </div>

            </section>

        </div>
    );
}

export default Performance;
