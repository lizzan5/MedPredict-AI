
import {
  BrainCircuit,
  Activity,
  HeartPulse,
  Database,
  Code2,
  Server,
  Monitor,
  Layers,
  Table2,
  GitBranch,
  Target,
  ShieldAlert,
  ArrowLeftRight,
  ArrowDownUp,
  ExternalLink,
  CheckCircle2,
} from "lucide-react";

import "./About.css";

const technologies = [
  {
    name: "Python",
    category: "Programming language",
    icon: Code2,
  },
  {
    name: "React",
    category: "Frontend framework",
    icon: Monitor,
  },
  {
    name: "FastAPI",
    category: "Backend framework",
    icon: Server,
  },
  {
    name: "Scikit-learn",
    category: "Machine Learning",
    icon: BrainCircuit,
  },
  {
    name: "Pandas",
    category: "Data preprocessing",
    icon: Table2,
  },
  {
    name: "NumPy",
    category: "Numerical computing",
    icon: Layers,
  },
  {
    name: "SQLite",
    category: "Database",
    icon: Database,
  },
  {
    name: "Matplotlib",
    category: "Data visualization",
    icon: Activity,
  },
  {
    name: "Recharts",
    category: "Interactive charts",
    icon: Activity,
  },
  {
    name: "Axios",
    category: "API communication",
    icon: ArrowLeftRight,
  },
  {
    name: "Vite",
    category: "Development tooling",
    icon: Code2,
  },
  {
    name: "Git",
    category: "Version control",
    icon: GitBranch,
  },
];

const methodology = [
  {
    title: "Dataset Collection",
    description:
      "Collected a symptom-based disease classification dataset containing 132 symptom features and 41 disease classes.",
  },
  {
    title: "Data Preprocessing",
    description:
      "Removed unnecessary columns and duplicate records, checked missing values and validated binary symptom features.",
  },
  {
    title: "Exploratory Data Analysis",
    description:
      "Analyzed disease distribution, symptom frequency, feature correlation and dataset characteristics.",
  },
  {
    title: "Dataset Splitting",
    description:
      "Created stratified training and testing datasets with 243 training records and 61 testing records.",
  },
  {
    title: "Model Training",
    description:
      "Trained Logistic Regression, Random Forest, KNN, Naive Bayes and Decision Tree classifiers.",
  },
  {
    title: "Model Evaluation",
    description:
      "Compared models using four-fold stratified cross-validation, accuracy, precision, recall and F1 score.",
  },
  {
    title: "Model Selection",
    description:
      "Selected Logistic Regression for its simplicity, computational efficiency and strong experimental performance.",
  },
  {
    title: "Backend Development",
    description:
      "Developed REST API endpoints using FastAPI and integrated the trained model with SQLite.",
  },
  {
    title: "Frontend Development",
    description:
      "Built a responsive React dashboard with symptom selection, prediction results, history and evaluation charts.",
  },
];

function About() {
  return (
    <div className="about-page">

      {/* HERO SECTION */}

      <section className="about-hero">

        <div className="about-brand-icon">
          <BrainCircuit size={45} />
        </div>

        <span className="eyebrow">
          MACHINE LEARNING PORTFOLIO PROJECT
        </span>

        <h1>MedPredict AI</h1>

        <h2>
          AI-Powered Multiple Disease Prediction System
        </h2>

        <p>
          A full-stack Machine Learning application
          demonstrating symptom-based disease
          classification, model evaluation and
          interactive data visualization.
        </p>

        <div className="about-tags">
          <span>Machine Learning</span>
          <span>Full Stack</span>
          <span>Artificial Intelligence</span>
          <span>Data Science</span>
        </div>

      </section>

      {/* PROJECT STATISTICS */}

      <div className="about-stats">

        {[
          {
            value: 132,
            label: "Symptom features",
            icon: Activity,
          },
          {
            value: 41,
            label: "Disease classes",
            icon: HeartPulse,
          },
          {
            value: 304,
            label: "Unique records",
            icon: Database,
          },
          {
            value: 5,
            label: "ML algorithms",
            icon: BrainCircuit,
          },
        ].map(({ value, label, icon: Icon }) => (
          <div className="stat-card" key={label}>
            <div className="stat-icon">
              <Icon size={24} />
            </div>

            <p>{label}</p>
            <h2>{value}</h2>
          </div>
        ))}

      </div>

      {/* PROJECT OBJECTIVE */}

      <section className="panel">

        <div className="about-section-title">
          <Target size={25} />
          <h2>Project Objective</h2>
        </div>

        <p className="about-description">
          The objective of MedPredict AI is to
          demonstrate how Machine Learning algorithms
          can classify symptom patterns into predefined
          disease categories and how a trained model
          can be integrated into a modern full-stack
          web application.
        </p>

        <div className="objective-list">

          {[
            "Build a multiclass classification model.",
            "Compare multiple Machine Learning algorithms.",
            "Perform data cleaning and exploratory analysis.",
            "Develop REST APIs for model inference.",
            "Create an interactive React dashboard.",
            "Store optional demonstration history using SQLite.",
          ].map((objective) => (
            <div key={objective}>
              <CheckCircle2 size={18} />
              <span>{objective}</span>
            </div>
          ))}

        </div>

      </section>

      {/* TECHNOLOGY STACK */}

      <section className="panel">

        <div className="about-section-title">
          <Layers size={25} />
          <h2>Technology Stack</h2>
        </div>

        <p className="muted">
          Technologies and libraries used throughout
          the project.
        </p>

        <div className="technology-grid">

          {technologies.map(
            ({ name, category, icon: Icon }) => (
              <div className="technology-card" key={name}>

                <div className="technology-icon">
                  <Icon size={27} />
                </div>

                <h3>{name}</h3>
                <p>{category}</p>

              </div>
            )
          )}

        </div>

      </section>

      {/* SYSTEM ARCHITECTURE */}

      <section className="panel">

        <div className="about-section-title">
          <GitBranch size={25} />
          <h2>System Architecture</h2>
        </div>

        <p className="muted">
          Communication between the frontend,
          backend, trained model and database.
        </p>

        <div className="architecture">

          <div className="architecture-row">

            <div className="architecture-node">
              <Monitor size={35} />
              <h3>React</h3>
              <p>User Interface</p>
            </div>

            <ArrowLeftRight
              className="architecture-arrow"
              size={25}
            />

            <div className="architecture-node">
              <Server size={35} />
              <h3>FastAPI</h3>
              <p>REST API Backend</p>
            </div>

            <ArrowLeftRight
              className="architecture-arrow"
              size={25}
            />

            <div className="architecture-node">
              <BrainCircuit size={35} />
              <h3>ML Model</h3>
              <p>Logistic Regression</p>
            </div>

          </div>

          <ArrowDownUp
            className="architecture-arrow"
            size={28}
          />

          <div className="architecture-node database-node">
            <Database size={35} />
            <h3>SQLite</h3>
            <p>Prediction History</p>
          </div>

        </div>

      </section>

      {/* DATASET INFORMATION */}

      <section className="panel">

        <div className="about-section-title">
          <Database size={25} />
          <h2>Dataset Information</h2>
        </div>

        <p className="about-description">
          The project uses the Disease Prediction
          Using Machine Learning dataset available
          on Kaggle.
        </p>

        <div className="dataset-details">

          {[
            ["Original training records", "4,920"],
            ["Duplicate records removed", "4,616"],
            ["Unique records", "304"],
            ["Input features", "132"],
            ["Target classes", "41"],
            ["Training records", "243"],
            ["Testing records", "61"],
            ["Feature type", "Binary (0 or 1)"],
            ["Learning type", "Supervised Learning"],
            ["Problem type", "Multiclass Classification"],
          ].map(([label, value]) => (
            <div className="dataset-row" key={label}>
              <span>{label}</span>
              <strong>{value}</strong>
            </div>
          ))}

        </div>

        <a
          className="dataset-link"
          href="https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning"
          target="_blank"
          rel="noopener noreferrer"
        >
          View Kaggle Dataset
          <ExternalLink size={16} />
        </a>

      </section>

      {/* METHODOLOGY */}

      <section className="panel">

        <div className="about-section-title">
          <BrainCircuit size={25} />
          <h2>Project Methodology</h2>
        </div>

        <div className="methodology-timeline">

          {methodology.map((step, index) => (
            <div className="methodology-step" key={step.title}>

              <div className="step-number">
                {String(index + 1).padStart(2, "0")}
              </div>

              <div className="step-content">
                <h3>{step.title}</h3>
                <p>{step.description}</p>
              </div>

            </div>
          ))}

        </div>

      </section>

      {/* LIMITATIONS */}

      <section className="panel limitations-panel">

        <div className="about-section-title">
          <ShieldAlert size={25} />
          <h2>Project Limitations</h2>
        </div>

        <ul>
          <li>
            The dataset contains only 304 unique records.
          </li>

          <li>
            The original testing dataset had substantial
            overlap with the training dataset.
          </li>

          <li>
            The model has not been clinically validated.
          </li>

          <li>
            High experimental accuracy does not guarantee
            real-world medical accuracy.
          </li>

          <li>
            Model scores are not clinically validated
            disease probabilities.
          </li>

          <li>
            The system does not consider medical history,
            symptom severity or laboratory findings.
          </li>

          <li>
            The application is designed for educational
            demonstration, not medical diagnosis.
          </li>
        </ul>

      </section>

      {/* PROJECT FOOTER */}

      <div className="about-footer">

        <BrainCircuit size={35} />

        <h3>MedPredict AI</h3>

        <p>
          Artificial Intelligence & Machine Learning
          Portfolio Project
        </p>

        <span>Version 1.0.0</span>

      </div>

    </div>
  );
}

export default About;
