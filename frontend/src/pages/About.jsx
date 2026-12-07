
import { Link } from "react-router-dom";

import {
  Activity,
  BrainCircuit,
  Code2,
  Database,
  Server,
  Monitor,
  ShieldCheck,
  GitBranch as Github,
  ExternalLink,
  Layers,
  ArrowDown,
  ArrowRight,
  AlertTriangle,
  Target,
  CheckCircle,
  BarChart3,
} from "lucide-react";

import useApi from "../hooks/useApi";
import { getPerformance } from "../services/apiV2";

import "../styles/about.css";


const TECHNOLOGIES = [
  {
    icon: BrainCircuit,
    title: "Machine Learning",
    tools: [
      "Python",
      "Scikit-learn",
      "LightGBM",
      "XGBoost",
      "CatBoost",
      "NumPy",
      "Pandas",
      "SciPy",
    ],
  },
  {
    icon: Server,
    title: "Backend Development",
    tools: [
      "FastAPI",
      "Uvicorn",
      "Pydantic",
      "Joblib",
      "REST API",
    ],
  },
  {
    icon: Monitor,
    title: "Frontend Development",
    tools: [
      "React",
      "Vite",
      "JavaScript",
      "CSS",
      "Recharts",
      "Axios",
      "React Router",
      "Lucide React",
    ],
  },
  {
    icon: Database,
    title: "Data Engineering",
    tools: [
      "DDXPlus",
      "DictVectorizer",
      "LabelEncoder",
      "Sparse Matrices",
      "JSON",
      "CSV",
    ],
  },
];


const ARCHITECTURE = [
  {
    icon: Monitor,
    title: "React frontend",
    description:
      "Interactive dashboards and structured evidence collection.",
  },
  {
    icon: Server,
    title: "FastAPI backend",
    description:
      "REST endpoints, request validation and model orchestration.",
  },
  {
    icon: Database,
    title: "Evidence preprocessing",
    description:
      "Transforms structured evidence into numerical feature vectors.",
  },
  {
    icon: BrainCircuit,
    title: "Five-Model Ensemble",
    description:
      "Combines predictions from five trained machine learning models.",
  },
  {
    icon: ShieldCheck,
    title: "Uncertainty assessment",
    description:
      "Applies configured prediction withholding requirements.",
  },
  {
    icon: BarChart3,
    title: "Prediction response",
    description:
      "Returns permitted model rankings or a withheld-result response.",
  },
];


const FEATURES = [
  "Multi-model ensemble classification",
  "Structured evidence collection",
  "Dynamic disease ranking",
  "Model agreement assessment",
  "Prediction withholding mechanism",
  "Incomplete-evidence robustness testing",
  "Offline confidence calibration analysis",
  "Duplicate and data leakage auditing",
  "Interactive model performance dashboards",
  "Responsive React user interface",
  "REST API with request validation",
  "Transparent research limitations",
];


export default function About() {

  const { data: report } = useApi(getPerformance);

  const performance = report?.performance;
  const dataset = report?.dataset;

  const accuracy =
    typeof performance?.clean_test_accuracy === "number"
      ? `${(performance.clean_test_accuracy * 100).toFixed(2)}%`
      : "N/A";


  return (

    <div className="v2-about-page">

      {/* HERO */}

      <section className="v2-about-hero">

        <div>

          <span className="v2-about-label">
            <Activity size={18} />
            ARTIFICIAL INTELLIGENCE PROJECT
          </span>

          <h1>About MedPredict AI</h1>

          <p>
            An end-to-end machine learning research
            platform that explores disease classification
            using structured evidence, ensemble learning
            and uncertainty assessment.
          </p>

          <span className="v2-about-version">
            Version 2.0.0
          </span>

          <div className="v2-about-actions">

            <a
              href="https://github.com/lizzan5/MedPredict-AI"
              target="_blank"
              rel="noopener noreferrer"
              className="v2-primary-button"
            >
              <Github size={19} />
              GitHub repository
              <ExternalLink size={16} />
            </a>

            <Link
              to="/performance"
              className="v2-secondary-button"
            >
              View performance
              <ArrowRight size={17} />
            </Link>

          </div>

        </div>

        <BrainCircuit size={110} strokeWidth={1.2} />

      </section>


      {/* PROJECT STATISTICS */}

      <div className="v2-about-statistics">

        {[
          ["Synthetic benchmark accuracy", accuracy],
          ["Disease categories", dataset?.disease_categories ?? "N/A"],
          ["Encoded features", dataset?.encoded_features ?? "N/A"],
          ["Ensemble components", 5],
        ].map(([label, value]) => (

          <article
            key={label}
            className="v2-about-stat"
          >

            <span>{label}</span>
            <strong>{value}</strong>

          </article>

        ))}

      </div>


      {/* PROJECT OBJECTIVE */}

      <section className="v2-panel">

        <div className="v2-about-heading">

          <Target size={27} />

          <h2>Project objective</h2>

        </div>

        <p>
          MedPredict AI was developed to demonstrate
          the complete machine learning development
          lifecycle, including data preprocessing,
          feature engineering, model training,
          evaluation, backend development and
          frontend integration.
        </p>

        <p>
          The project explores how ensemble learning
          and uncertainty assessment can be combined
          to produce a transparent educational
          classification system.
        </p>

      </section>


      {/* SYSTEM ARCHITECTURE */}

      <section className="v2-panel">

        <div className="v2-about-heading">

          <Layers size={27} />

          <h2>System architecture</h2>

        </div>

        <p>
          End-to-end workflow from user input
          to the final prediction response.
        </p>

        <div className="v2-about-architecture">

          {ARCHITECTURE.map((item, index) => {

            const Icon = item.icon;

            return (

              <div
                key={item.title}
                className="v2-about-architecture-item"
              >

                <article className="v2-about-architecture-card">

                  <div className="v2-about-icon">
                    <Icon size={28} />
                  </div>

                  <div>

                    <h3>{item.title}</h3>

                    <p>{item.description}</p>

                  </div>

                </article>

                {index < ARCHITECTURE.length - 1 && (

                  <div className="v2-about-arrow">
                    <ArrowDown size={23} />
                  </div>

                )}

              </div>

            );

          })}

        </div>

      </section>


      {/* TECHNOLOGY STACK */}

      <section className="v2-panel">

        <div className="v2-about-heading">

          <Code2 size={27} />

          <h2>Technology stack</h2>

        </div>

        <div className="v2-about-tech-grid">

          {TECHNOLOGIES.map((item) => {

            const Icon = item.icon;

            return (

              <article
                key={item.title}
                className="v2-about-tech-card"
              >

                <div className="v2-about-icon">
                  <Icon size={27} />
                </div>

                <h3>{item.title}</h3>

                <div className="v2-about-tags">

                  {item.tools.map((tool) => (

                    <span key={tool}>{tool}</span>

                  ))}

                </div>

              </article>

            );

          })}

        </div>

      </section>


      {/* PROJECT FEATURES */}

      <section className="v2-panel">

        <div className="v2-about-heading">

          <CheckCircle size={27} />

          <h2>Key project features</h2>

        </div>

        <div className="v2-about-feature-grid">

          {FEATURES.map((feature) => (

            <article
              key={feature}
              className="v2-about-feature"
            >

              <CheckCircle size={20} />

              <span>{feature}</span>

            </article>

          ))}

        </div>

      </section>


      {/* PROJECT DEVELOPER */}

      <section className="v2-panel">

        <div className="v2-about-heading">

          <Code2 size={27} />

          <h2>Project developer</h2>

        </div>

        <div className="v2-about-developer">

          <div className="v2-about-avatar">
            LA
          </div>

          <div>

            <h2>Lizzan Anees</h2>

            <span className="v2-about-role">
              Artificial Intelligence & Machine Learning Graduate
            </span>

            <p>
              Interested in machine learning engineering,
              artificial intelligence, data science and
              developing end-to-end AI applications.
            </p>

            <a
              href="https://github.com/lizzan5"
              target="_blank"
              rel="noopener noreferrer"
              className="v2-secondary-button"
            >
              <Github size={18} />
              GitHub profile
            </a>

          </div>

        </div>

      </section>


      {/* RESEARCH DISCLAIMER */}

      <section className="v2-about-warning">

        <AlertTriangle size={30} />

        <div>

          <h3>Research and medical disclaimer</h3>

          <p>
            MedPredict AI is an educational machine
            learning portfolio project trained and
            evaluated using simulated patient data.
          </p>

          <p>
            It is not a clinically validated medical
            diagnostic system. Model outputs must not
            be used for diagnosis, treatment decisions
            or as a substitute for professional
            medical advice.
          </p>

          <Link
            to="/reliability"
            className="v2-secondary-button"
          >
            Explore research limitations
            <ArrowRight size={17} />
          </Link>

        </div>

      </section>


      <footer className="v2-about-footer">

        <Activity size={23} />

        <strong>MedPredict AI V2</strong>

        <p>
          Developed as an Artificial Intelligence
          and Machine Learning portfolio project.
        </p>

      </footer>

    </div>

  );

}
