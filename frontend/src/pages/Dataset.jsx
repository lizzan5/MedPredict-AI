
import { useState } from "react";

import {
  Database,
  Layers,
  Users,
  Activity,
  BrainCircuit,
  Search,
  ExternalLink,
  AlertTriangle,
  CheckCircle,
  FileJson,
  FileSpreadsheet,
  Filter,
} from "lucide-react";

import useApi from "../hooks/useApi";

import {
  getPerformance,
  getEvidences,
  getDiseases,
} from "../services/apiV2";

import LoadingState from "../components/v2/LoadingState";
import ErrorState from "../components/v2/ErrorState";

import "../styles/dataset.css";


const PREPROCESSING_STEPS = [
  {
    title: "Dataset inspection",
    description:
      "Examined patient records, evidence metadata and disease categories.",
  },
  {
    title: "Data cleaning",
    description:
      "Removed missing records and duplicate training samples.",
  },
  {
    title: "Evidence encoding",
    description:
      "Converted binary, categorical and multiple-choice evidence into numerical features.",
  },
  {
    title: "Feature vectorization",
    description:
      "Used DictVectorizer to generate sparse numerical feature matrices.",
  },
  {
    title: "Label encoding",
    description:
      "Converted disease categories into numerical target labels.",
  },
  {
    title: "Data leakage auditing",
    description:
      "Identified and excluded overlapping encoded records from clean evaluation datasets.",
  },
  {
    title: "Model evaluation",
    description:
      "Evaluated trained models using validation and held-out synthetic test records.",
  },
];


function DatasetMetric({
  icon: Icon,
  label,
  value,
}) {

  return (
    <article className="v2-dataset-metric">

      <Icon size={26} />

      <span>{label}</span>

      <strong>
        {value === null || value === undefined
          ? "N/A"
          : typeof value === "number"
            ? value.toLocaleString("en-US")
            : value}
      </strong>

    </article>
  );

}


export default function Dataset() {

  const [search, setSearch] = useState("");
  const [visibleDiseases, setVisibleDiseases] = useState(6);

  const [evidenceFilter, setEvidenceFilter] =
    useState("all");

  const [evidenceSearch, setEvidenceSearch] =
    useState("");

  const [visibleCount, setVisibleCount] =
    useState(5);


  const performance = useApi(getPerformance);

  const diseaseData = useApi(getDiseases);

  const evidenceData = useApi(getEvidences);


  if (
    performance.loading ||
    diseaseData.loading ||
    evidenceData.loading
  ) {

    return (
      <LoadingState message="Loading dataset information..." />
    );

  }


  if (
    performance.error ||
    diseaseData.error ||
    evidenceData.error
  ) {

    return (
      <ErrorState
        message={
          performance.error ||
          diseaseData.error ||
          evidenceData.error
        }
        onRetry={() => {
          performance.refetch();
          diseaseData.refetch();
          evidenceData.refetch();
        }}
      />
    );

  }


  const dataset =
    performance.data?.dataset || {};

  const diseases = Array.isArray(
    diseaseData.data?.diseases
  )
    ? diseaseData.data.diseases
    : [];

  const evidences = Array.isArray(
    evidenceData.data?.evidences
  )
    ? evidenceData.data.evidences
    : [];


  const filteredDiseases = diseases.filter(
    (disease) =>
      typeof disease === "string" &&
      disease.toLowerCase().includes(
        search.trim().toLowerCase()
      )
  );


  const binaryCount = evidences.filter(
    (item) => item.type === "B"
  ).length;

  const categoricalCount = evidences.filter(
    (item) => item.type === "C"
  ).length;

  const multipleCount = evidences.filter(
    (item) => item.type === "M"
  ).length;

  const symptomCount = evidences.filter(
    (item) => !item.is_antecedent
  ).length;

  const historyCount = evidences.filter(
    (item) => item.is_antecedent
  ).length;


  const filteredEvidences = evidences.filter(
    (item) => {

      const matchesType =
        evidenceFilter === "all" ||
        item.type === evidenceFilter;

      const query =
        evidenceSearch.trim().toLowerCase();

      const matchesSearch =
        String(item.question || "")
          .toLowerCase()
          .includes(query) ||
        String(item.id || "")
          .toLowerCase()
          .includes(query);

      return matchesType && matchesSearch;

    }
  );


  const evidenceTypes = {
    B: "Binary",
    C: "Categorical",
    M: "Multiple choice",
  };


  return (

    <div className="v2-dataset-page">

      {/* HERO */}

      <section className="v2-dataset-hero">

        <div>

          <span className="v2-dataset-label">
            <Database size={17} />
            DATASET & PREPROCESSING
          </span>

          <h1>Dataset Explorer</h1>

          <p>
            Explore the DDXPlus dataset,
            evidence categories, disease labels
            and preprocessing methodology used
            in MedPredict AI V2.
          </p>

          <a
            href="https://github.com/mila-iqia/ddxplus"
            target="_blank"
            rel="noopener noreferrer"
            className="v2-primary-button"
          >
            Original dataset repository
            <ExternalLink size={17} />
          </a>

        </div>

        <Database size={100} strokeWidth={1.2} />

      </section>


      {/* RESEARCH NOTICE */}

      <div className="v2-dataset-notice">

        <AlertTriangle size={25} />

        <div>

          <strong>Synthetic patient dataset</strong>

          <p>
            DDXPlus contains simulated patient
            records. Benchmark performance does
            not establish real-world clinical
            diagnostic accuracy.
          </p>

        </div>

      </div>


      {/* DATASET STATISTICS */}

      <section className="v2-panel">

        <h2>Dataset overview</h2>

        <p className="v2-dataset-description">
          Records and features used in our
          model development and evaluation.
        </p>

        <div className="v2-dataset-metrics-grid">

          <DatasetMetric
            icon={Users}
            label="Training records"
            value={dataset.training_records}
          />

          <DatasetMetric
            icon={CheckCircle}
            label="Clean validation records"
            value={dataset.clean_validation_records}
          />

          <DatasetMetric
            icon={Database}
            label="Official test records"
            value={dataset.official_test_records}
          />

          <DatasetMetric
            icon={Filter}
            label="Clean test records"
            value={dataset.clean_test_records}
          />

          <DatasetMetric
            icon={BrainCircuit}
            label="Disease categories"
            value={dataset.disease_categories}
          />

          <DatasetMetric
            icon={Activity}
            label="Evidence categories"
            value={dataset.evidence_categories}
          />

          <DatasetMetric
            icon={Layers}
            label="Encoded features"
            value={dataset.encoded_features}
          />

          <DatasetMetric
            icon={Users}
            label="Robustness test records"
            value={dataset.robustness_test_records}
          />

        </div>

      </section>


      {/* EVIDENCE DISTRIBUTION */}

      <section className="v2-panel">

        <h2>Evidence distribution</h2>

        <p className="v2-dataset-description">
          Evidence types and categories available
          in the dataset metadata.
        </p>

        <div className="v2-dataset-distribution">

          {[
            ["Binary evidence", binaryCount],
            ["Categorical evidence", categoricalCount],
            ["Multiple-choice evidence", multipleCount],
          ].map(([label, count]) => (

            <div
              key={label}
              className="v2-dataset-bar-group"
            >

              <div className="v2-dataset-bar-heading">

                <span>{label}</span>

                <strong>{count}</strong>

              </div>

              <div className="v2-dataset-bar-track">

                <div
                  className="v2-dataset-bar-fill"
                  style={{
                    width: `${
                      evidences.length
                        ? count / evidences.length * 100
                        : 0
                    }%`,
                  }}
                />

              </div>

            </div>

          ))}

        </div>

        <div className="v2-dataset-category-grid">

          <DatasetMetric
            icon={Activity}
            label="Symptoms"
            value={symptomCount}
          />

          <DatasetMetric
            icon={Users}
            label="Antecedents and history"
            value={historyCount}
          />

        </div>

      </section>


      
{/* DISEASE EXPLORER */}

<section className="v2-panel">

  <h2>Supported disease categories</h2>

  <p className="v2-dataset-description">
    Search the disease labels represented
    in the trained classification models.
  </p>

  <div className="v2-dataset-search">

    <Search size={20} />

    <input
      type="search"
      aria-label="Search disease categories"
      placeholder="Search diseases..."
      value={search}
      onChange={(event) => {
        setSearch(event.target.value);
        setVisibleDiseases(6);
      }}
    />

  </div>

  <p className="v2-dataset-count">
    Showing{" "}
    {Math.min(visibleDiseases, filteredDiseases.length)}
    {" "}of {filteredDiseases.length} disease categories
  </p>

  <div className="v2-dataset-disease-grid">

    {filteredDiseases
      .slice(0, visibleDiseases)
      .map((disease) => (

        <article
          key={disease}
          className="v2-dataset-disease"
        >

          <Activity size={17} />

          <span>{disease}</span>

        </article>

      ))}

  </div>

  {filteredDiseases.length === 0 && (
    <p>No matching disease categories.</p>
  )}

  <div className="v2-dataset-disease-actions">

    {visibleDiseases < filteredDiseases.length && (

      <button
        type="button"
        className="v2-secondary-button"
        onClick={() =>
          setVisibleDiseases((count) => count + 6)
        }
      >
        Load more diseases
      </button>

    )}

    {visibleDiseases > 6 && (
      <button
        type="button"
        className="v2-secondary-button"
        onClick={() => setVisibleDiseases(6)}
      >
        Show less
      </button>
    )}

  </div>

</section>



      {/* EVIDENCE EXPLORER */}

      <section className="v2-panel">

        <h2>Evidence explorer</h2>

        <p className="v2-dataset-description">
          Browse the evidence metadata used
          by the prediction interface.
        </p>

        <div className="v2-dataset-filters">

          <div className="v2-dataset-search">

            <Search size={20} />

            <input
              type="search"
              aria-label="Search evidence"
              placeholder="Search evidence..."
              value={evidenceSearch}
              onChange={(event) => {
                setEvidenceSearch(event.target.value);
                setVisibleCount(5);
              }}
            />

          </div>

          <select
            aria-label="Evidence type"
            value={evidenceFilter}
            onChange={(event) => {
              setEvidenceFilter(event.target.value);
              setVisibleCount(5);
            }}
          >

            <option value="all">All types</option>
            <option value="B">Binary</option>
            <option value="C">Categorical</option>
            <option value="M">Multiple choice</option>

          </select>

        </div>

        <p className="v2-dataset-count">
          Showing{" "}
          {Math.min(
            visibleCount,
            filteredEvidences.length
          )}{" "}
          of {filteredEvidences.length} matching
          evidence groups
        </p>

        <div className="v2-dataset-table-wrapper">

          <table className="v2-dataset-table">

            <thead>

              <tr>
                <th>ID</th>
                <th>Evidence question</th>
                <th>Type</th>
                <th>Category</th>
                <th>Model support</th>
              </tr>

            </thead>

            <tbody>

              {filteredEvidences
                .slice(0, visibleCount)
                .map((item) => (

                  <tr key={item.id}>

                    <td>{item.id}</td>

                    <td>{item.question}</td>

                    <td>
                      {evidenceTypes[item.type] ||
                        item.type}
                    </td>

                    <td>
                      {item.is_antecedent
                        ? "History"
                        : "Symptom"}
                    </td>

                    <td>
                      {item.supported === true
                        ? "Supported"
                        : item.supported === false
                          ? "Unavailable"
                          : "Unknown"}
                    </td>

                  </tr>

                ))}

            </tbody>

          </table>

        </div>

        {filteredEvidences.length === 0 && (
          <p>No matching evidence groups.</p>
        )}

        <div className="v2-dataset-disease-actions">
          {visibleCount < filteredEvidences.length && (
            <button
              type="button"
              className="v2-secondary-button"
              onClick={() => setVisibleCount((count) => count + 5)}
            >
              Load more evidence
            </button>
          )}

          {visibleCount > 5 && (
            <button
              type="button"
              className="v2-secondary-button"
              onClick={() => setVisibleCount(5)}
            >
              Show less
            </button>
          )}
        </div>

      </section>


      {/* DATASET FILES */}

      <section className="v2-panel">

        <h2>Original dataset files</h2>

        <div className="v2-dataset-files">

          {[
            ["release_train_patients.csv", "Training records"],
            ["release_validate_patients.csv", "Validation records"],
            ["release_test_patients.csv", "Test records"],
            ["release_evidences.json", "Evidence metadata"],
            ["release_conditions.json", "Disease metadata"],
          ].map(([name, description]) => {

            const Icon = name.endsWith(".json")
              ? FileJson
              : FileSpreadsheet;

            return (

              <article
                key={name}
                className="v2-dataset-file"
              >

                <Icon size={25} />

                <div>

                  <strong>{name}</strong>

                  <p>{description}</p>

                </div>

              </article>

            );

          })}

        </div>

      </section>


      {/* PREPROCESSING */}

      <section className="v2-panel">

        <h2>Data preprocessing methodology</h2>

        <p className="v2-dataset-description">
          The workflow used to prepare the
          dataset for machine learning.
        </p>

        <div className="v2-dataset-timeline">

          {PREPROCESSING_STEPS.map((item, index) => (

            <article
              key={item.title}
              className="v2-dataset-timeline-item"
            >

              <div className="v2-dataset-step-number">
                {index + 1}
              </div>

              <div>

                <h3>{item.title}</h3>

                <p>{item.description}</p>

              </div>

            </article>

          ))}

        </div>

      </section>


      {/* DATASET SOURCE */}

      <section className="v2-panel">

        <h2>Dataset source and research</h2>

        <p className="v2-dataset-description">
          DDXPlus: A New Dataset for Medical
          Automatic Diagnosis.
        </p>

        <div className="v2-dataset-source-links">

          <a
            href="https://github.com/mila-iqia/ddxplus"
            target="_blank"
            rel="noopener noreferrer"
            className="v2-secondary-button"
          >
            GitHub repository
            <ExternalLink size={17} />
          </a>

          <a
            href="https://arxiv.org/abs/2205.09148"
            target="_blank"
            rel="noopener noreferrer"
            className="v2-secondary-button"
          >
            Research paper
            <ExternalLink size={17} />
          </a>

        </div>

      </section>

    </div>

  );

}
