
import {
  Target,
  Activity,
  Crosshair,
  ClipboardCheck,
  Layers,
  Database,
  BrainCircuit,
  CheckCircle,
  XCircle,
  BarChart3,
  Info,
} from "lucide-react";

import {
  getPerformanceOverview,
  formatPercentage,
  formatNumber,
} from "../../utils/performanceUtils";


/* ========================================
   INDIVIDUAL PERFORMANCE METRIC
======================================== */

function PerformanceMetric({
  icon: Icon,
  label,
  value,
  description,
  tone = "default",
}) {

  return (

    <article
      className={`v2-performance-metric v2-performance-metric-${tone}`}
    >

      <div className="v2-performance-metric-header">

        <div className="v2-performance-metric-icon">

          <Icon size={23} />

        </div>

        <span className="v2-performance-metric-label">

          {label}

        </span>

      </div>

      <strong className="v2-performance-metric-value">

        {value}

      </strong>

      <p className="v2-performance-metric-description">

        {description}

      </p>

    </article>

  );
}


/* ========================================
   PERFORMANCE OVERVIEW
======================================== */

export default function PerformanceOverview({
  report,
}) {

  if (!report) {
    return null;
  }

  const overview = getPerformanceOverview(report);


  /* ========================================
     PERFORMANCE METRIC CONFIGURATION
  ======================================== */

  const metrics = [

    {
      icon: Target,
      label: "Test accuracy",
      value: formatPercentage(
        overview.accuracy, 4
      ),
      description:
        "Accuracy on the clean synthetic test dataset",
      tone: "primary",
    },

    {
      icon: Activity,
      label: "Macro F1-score",
      value: formatPercentage(
        overview.macroF1, 4
      ),
      description:
        "Class-averaged balance of precision and recall",
      tone: "primary",
    },

    {
      icon: Crosshair,
      label: "Macro precision",
      value: formatPercentage(
        overview.precision, 4
      ),
      description:
        "Average precision across disease categories",
      tone: "default",
    },

    {
      icon: ClipboardCheck,
      label: "Macro recall",
      value: formatPercentage(
        overview.recall, 4
      ),
      description:
        "Average recall across disease categories",
      tone: "default",
    },

    {
      icon: BarChart3,
      label: "Weighted F1-score",
      value: formatPercentage(
        overview.weightedF1, 4
      ),
      description:
        "F1-score weighted by class support",
      tone: "default",
    },

    {
      icon: Layers,
      label: "Top-3 accuracy",
      value: formatPercentage(
        overview.top3Accuracy, 4
      ),
      description:
        "Correct category within the top three rankings",
      tone: "default",
    },

    {
      icon: Layers,
      label: "Top-5 accuracy",
      value: formatPercentage(
        overview.top5Accuracy, 4
      ),
      description:
        "Correct category within the top five rankings",
      tone: "default",
    },

    {
      icon: Database,
      label: "Clean test records",
      value: formatNumber(
        overview.testRecords
      ),
      description:
        "Test records retained after overlap and duplicate checks",
      tone: "default",
    },

    {
      icon: BrainCircuit,
      label: "Models evaluated",
      value: formatNumber(
        overview.totalModels
      ),
      description:
        "Individual models and ensemble configurations",
      tone: "default",
    },

    {
      icon: CheckCircle,
      label: "Correct predictions",
      value: formatNumber(
        overview.correct
      ),
      description:
        "Correct top-ranked categories on the clean test set",
      tone: "success",
    },

    {
      icon: XCircle,
      label: "Incorrect predictions",
      value: formatNumber(
        overview.incorrect
      ),
      description:
        "Incorrect top-ranked categories on the clean test set",
      tone: "danger",
    },

    {
      icon: Target,
      label: "Disease categories",
      value: formatNumber(
        overview.diseaseCategories
      ),
      description:
        "Supported disease classification categories",
      tone: "default",
    },

  ];


  return (

    <section className="v2-performance-overview">

      {/* SECTION HEADER */}

      <div className="v2-performance-section-header">

        <div className="v2-performance-section-icon">

          <BarChart3 size={25} />

        </div>

        <div>

          <h2>Performance overview</h2>

          <p>
            Evaluation metrics for the selected
            primary model.
          </p>

        </div>

      </div>


      {/* PRIMARY MODEL INFORMATION */}

      <div className="v2-performance-primary-model">

        <div className="v2-performance-primary-icon">

          <BrainCircuit size={30} />

        </div>

        <div className="v2-performance-primary-details">

          <span>Selected primary model</span>

          <h3>{overview.primaryModel}</h3>

          <p>
            Selected using validation performance
            before final test evaluation.
          </p>

        </div>

        <div className="v2-performance-primary-accuracy">

          <span>Clean test accuracy</span>

          <strong>

            {formatPercentage(
              overview.accuracy, 4
            )}

          </strong>

        </div>

      </div>


      {/* PERFORMANCE METRIC GRID */}

      <div className="v2-performance-metrics-grid">

        {metrics.map((metric) => (

          <PerformanceMetric
            key={metric.label}
            {...metric}
          />

        ))}

      </div>


      {/* DATASET EVALUATION SUMMARY */}

      <div className="v2-panel v2-performance-splits">

        <div className="v2-performance-section-header">

          <div className="v2-performance-section-icon">

            <Database size={24} />

          </div>

          <div>

            <h2>Dataset evaluation summary</h2>

            <p>
              Training, validation and final
              test evaluation.
            </p>

          </div>

        </div>


        <div className="v2-performance-split-grid">

          <article className="v2-performance-split">

            <span>Training records</span>

            <strong>

              {formatNumber(
                overview.trainingRecords
              )}

            </strong>

            <p>
              Records used for model training.
            </p>

          </article>


          <article className="v2-performance-split">

            <span>Clean validation records</span>

            <strong>

              {formatNumber(
                overview.validationRecords
              )}

            </strong>

            <p>
              Used for model comparison
              and selection.
            </p>

          </article>


          <article className="v2-performance-split">

            <span>Clean test records</span>

            <strong>

              {formatNumber(
                overview.testRecords
              )}

            </strong>

            <p>
              Held-out final evaluation records.
            </p>

          </article>

        </div>


        {/* ACCURACY COMPARISON */}

        <div className="v2-performance-split-grid">

          <article className="v2-performance-split">

            <span>Validation accuracy</span>

            <strong>

              {formatPercentage(
                overview.validationAccuracy, 4
              )}

            </strong>

          </article>


          <article className="v2-performance-split">

            <span>Official test accuracy</span>

            <strong>

              {formatPercentage(
                overview.officialAccuracy, 4
              )}

            </strong>

          </article>


          <article className="v2-performance-split">

            <span>Clean test accuracy</span>

            <strong>

              {formatPercentage(
                overview.accuracy, 4
              )}

            </strong>

          </article>

        </div>

      </div>


      {/* RESEARCH LIMITATION */}

      <div className="v2-performance-information">

        <Info size={21} />

        <div>

          <strong>
            Understanding these performance metrics
          </strong>

          <p>
            These results were obtained using
            simulated DDXPlus patient records.
            High benchmark accuracy does not
            establish real-world clinical accuracy.
            Performance may decrease substantially
            when evidence is incomplete.
          </p>

          <p>
            Top-k accuracy measures whether the
            reference disease category appears
            within the highest-ranked categories.
            It does not represent diagnostic
            certainty or the accuracy of the
            guarded prediction interface.
          </p>

        </div>

      </div>

    </section>

  );
}
