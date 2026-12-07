
import {
  BrainCircuit,
  Target,
  Users,
  Activity,
  Timer,
  ShieldCheck,
  Info,
  BarChart3,
} from "lucide-react";

import {
  canDisplayPredictions,
  getPrimaryPrediction,
  getModelAgreement,
  getScoreMargin,
  getNormalizedEntropy,
  getAssessmentSummary,
  getScoreType,
  formatModelScore,
  formatScoreMargin,
  formatEntropy,
  formatInferenceTime,
  clampPercentage,
} from "../../utils/resultUtils";


/* ========================================
   SUMMARY METRIC COMPONENT
======================================== */

function SummaryMetric({
  icon: Icon,
  label,
  value,
  description,
}) {
  return (
    <article className="v2-result-metric">

      <div className="v2-result-metric-icon">
        <Icon size={21} />
      </div>

      <span className="v2-result-metric-label">
        {label}
      </span>

      <strong className="v2-result-metric-value">
        {value}
      </strong>

      {description && (
        <p className="v2-result-metric-description">
          {description}
        </p>
      )}

    </article>
  );
}


/* ========================================
   PREDICTION SUMMARY
======================================== */

export default function PredictionSummary({
  result,
}) {

  // Respect backend prediction visibility.

  if (!canDisplayPredictions(result)) {
    return null;
  }

  const primary = getPrimaryPrediction(result);

  if (!primary) {
    return null;
  }

  const agreement = getModelAgreement(result);

  const margin = getScoreMargin(result);

  const entropy = getNormalizedEntropy(result);

  const assessment = getAssessmentSummary(result);

  const scoreType = getScoreType(result);

  const score = primary.score;

  const inferenceTime = result.inference_time_ms;

  const agreementDescription =
    agreement?.agreeingModels != null &&
    agreement?.totalModels != null
      ? `${agreement.agreeingModels} of ${agreement.totalModels} models agree`
      : "Agreement among ensemble models";


  return (

    <section className="v2-prediction-summary">

      {/* MAIN PREDICTION CARD */}

      <article className="v2-panel v2-primary-result-card">

        <div className="v2-result-card-header">

          <div className="v2-result-heading">

            <div className="v2-result-heading-icon">
              <BrainCircuit size={28} />
            </div>

            <div>
              <h2>Ensemble analysis result</h2>

              <p>
                {result.model || "Five-Model Ensemble"}
              </p>
            </div>

          </div>

          <span className="v2-result-status-badge v2-result-status-success">
            <ShieldCheck size={15} />
            Thresholds met
          </span>

        </div>


        {/* PRIMARY DISEASE CATEGORY */}

        <div className="v2-primary-disease">

          <div className="v2-primary-disease-label">
            <Target size={17} />
            Highest-ranked disease category
          </div>

          <h1>{primary.disease}</h1>

          <p>
            Highest-ranked category returned by
            the machine learning ensemble.
          </p>

        </div>


        {/* MODEL SCORE */}

        <div className="v2-primary-score-section">

          <div className="v2-primary-score-header">

            <div>

              <span className="v2-primary-score-label">
                {scoreType}
              </span>

              <div className="v2-primary-score-value">
                {formatModelScore(score)}
              </div>

            </div>

            <div className="v2-primary-score-icon">
              <BarChart3 size={34} />
            </div>

          </div>


          {/* SCORE PROGRESS BAR */}

          <div
            className="v2-primary-score-track"
            role="progressbar"
            aria-label="Highest-ranked model score"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={clampPercentage(score)}
          >

            <div
              className="v2-primary-score-fill"
              style={{
                width: `${clampPercentage(score)}%`,
              }}
            />

          </div>

          <div className="v2-primary-score-scale">
            <span>0%</span>
            <span>25%</span>
            <span>50%</span>
            <span>75%</span>
            <span>100%</span>
          </div>

        </div>


        {/* SCORE INTERPRETATION */}

        <div className="v2-result-information">

          <Info size={19} />

          <p>
            This score represents the model's
            ranking of a predefined disease category.
            It is not a clinically validated
            disease probability or medical diagnosis.
          </p>

        </div>

      </article>


      {/* SUMMARY METRICS */}

      <div className="v2-result-metrics-grid">

        <SummaryMetric
          icon={Users}
          label="Model agreement"
          value={formatModelScore(
            agreement?.percentage
          )}
          description={agreementDescription}
        />

        <SummaryMetric
          icon={Target}
          label="Score margin"
          value={formatScoreMargin(margin)}
          description="Difference between the two highest scores"
        />

        <SummaryMetric
          icon={Activity}
          label="Normalized entropy"
          value={formatEntropy(entropy)}
          description="Uncertainty in the score distribution"
        />

        <SummaryMetric
          icon={ShieldCheck}
          label="Uncertainty checks"
          value={
            assessment.available
              ? `${assessment.passed} / ${assessment.total}`
              : "N/A"
          }
          description="Provisional requirements satisfied"
        />

        <SummaryMetric
          icon={Timer}
          label="Inference time"
          value={formatInferenceTime(
            inferenceTime
          )}
          description="Backend model inference duration"
        />

        <SummaryMetric
          icon={BrainCircuit}
          label="Model version"
          value={result.model_version || "N/A"}
          description="Prediction engine version"
        />

      </div>

    </section>
  );
}
