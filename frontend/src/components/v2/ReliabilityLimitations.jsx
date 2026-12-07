
import {
  AlertTriangle,
  Database,
  ShieldAlert,
  Activity,
  BrainCircuit,
  Layers,
  Gauge,
  Info,
  CheckCircle,
} from "lucide-react";


const LIMITATION_CATEGORIES = [
  {
    icon: Database,
    title: "Synthetic training data",
    description:
      "The DDXPlus dataset contains simulated patient records rather than real-world clinical patient records.",
  },
  {
    icon: Layers,
    title: "Incomplete evidence",
    description:
      "Model performance decreases significantly when fewer evidence groups are available.",
  },
  {
    icon: BrainCircuit,
    title: "Limited disease coverage",
    description:
      "The model can only classify disease categories represented in its training dataset.",
  },
  {
    icon: Gauge,
    title: "Uncalibrated model scores",
    description:
      "Offline calibration was evaluated, but temperature scaling remains disabled in the current prediction API.",
  },
  {
    icon: ShieldAlert,
    title: "Provisional uncertainty thresholds",
    description:
      "Prediction withholding requirements are research-based rules and have not been clinically validated.",
  },
  {
    icon: Activity,
    title: "Clinical generalization",
    description:
      "High synthetic benchmark accuracy does not establish equivalent performance on real patients.",
  },
];


const RESPONSIBLE_AI_FEATURES = [
  "Independent held-out benchmark evaluation",
  "Duplicate and overlap detection",
  "Multiple model comparison",
  "Incomplete-evidence robustness testing",
  "Offline probability calibration analysis",
  "Evidence and uncertainty assessment",
  "Backend-enforced prediction withholding",
  "Transparent reporting of model limitations",
];


export default function ReliabilityLimitations({
  report,
}) {

  const limitations = Array.isArray(report?.limitations)
    ? report.limitations.filter(
        (item) =>
          typeof item === "string" &&
          item.trim().length > 0
      )
    : [];

  const disclaimer =
    typeof report?.medical_disclaimer === "string"
      ? report.medical_disclaimer
      : "This application is an educational machine learning demonstration and is not intended for medical diagnosis or treatment.";


  return (

    <section className="v2-panel v2-reliability-limitations">

      {/* SECTION HEADER */}

      <div className="v2-reliability-section-header">

        <div className="v2-reliability-section-icon">

          <ShieldAlert size={25} />

        </div>

        <div>

          <h2>Reliability limitations</h2>

          <p>
            Understand the limitations, research
            assumptions and appropriate use of
            MedPredict AI.
          </p>

        </div>

      </div>


      {/* IMPORTANT NOTICE */}

      <div className="v2-limitations-warning">

        <AlertTriangle size={28} />

        <div>

          <h3>Educational research system</h3>

          <p>
            MedPredict AI is a machine learning
            portfolio project. It is not a
            clinically validated diagnostic system.
          </p>

          <p>
            Benchmark results must not be
            interpreted as real-world medical
            diagnostic accuracy.
          </p>

        </div>

      </div>


      {/* LIMITATION CARDS */}

      <div className="v2-limitations-grid">

        {LIMITATION_CATEGORIES.map((item) => {

          const Icon = item.icon;

          return (

            <article
              key={item.title}
              className="v2-limitation-card"
            >

              <div className="v2-limitation-icon">

                <Icon size={25} />

              </div>

              <h3>{item.title}</h3>

              <p>{item.description}</p>

            </article>

          );

        })}

      </div>


      {/* BACKEND RESEARCH LIMITATIONS */}

      <div className="v2-limitations-report">

        <h3>Documented research limitations</h3>

        <p>
          Limitations recorded in the final
          model evaluation report.
        </p>

        {limitations.length > 0 ? (

          <div className="v2-limitations-list">

            {limitations.map((limitation, index) => (

              <article
                key={index}
                className="v2-limitations-list-item"
              >

                <AlertTriangle size={19} />

                <p>{limitation}</p>

              </article>

            ))}

          </div>

        ) : (

          <p className="v2-limitations-unavailable">

            Additional report limitations
            are unavailable.

          </p>

        )}

      </div>


      {/* RESPONSIBLE AI PRACTICES */}

      <div className="v2-responsible-ai">

        <div className="v2-reliability-section-header">

          <div className="v2-reliability-section-icon">

            <CheckCircle size={25} />

          </div>

          <div>

            <h2>Responsible AI practices</h2>

            <p>
              Evaluation and transparency measures
              implemented during project development.
            </p>

          </div>

        </div>


        <div className="v2-responsible-ai-grid">

          {RESPONSIBLE_AI_FEATURES.map((feature) => (

            <article
              key={feature}
              className="v2-responsible-ai-item"
            >

              <CheckCircle size={21} />

              <span>{feature}</span>

            </article>

          ))}

        </div>

        <p>
          These practices improve research
          transparency but do not establish
          clinical safety or regulatory approval.
        </p>

      </div>


      {/* MEDICAL DISCLAIMER */}

      <div className="v2-reliability-information">

        <Info size={23} />

        <div>

          <strong>Medical disclaimer</strong>

          <p>{disclaimer}</p>

          <p>
            Do not use this application to make
            medical decisions, select treatments
            or delay professional medical care.
          </p>

        </div>

      </div>

    </section>

  );

}
