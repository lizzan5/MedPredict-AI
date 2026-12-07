
import {
  BarChart3,
  Trophy,
  Info,
  Layers,
} from "lucide-react";

import {
  canDisplayPredictions,
  getTopPredictions,
  formatModelScore,
  clampPercentage,
  getScoreType,
} from "../../utils/resultUtils";


/* ========================================
   RANKING ROW COMPONENT
======================================== */

function RankingRow({ prediction }) {

  const isPrimary = prediction.rank === 1;

  return (

    <article
      className={`v2-ranking-row ${
        isPrimary ? "v2-ranking-primary" : ""
      }`}
    >

      {/* RANKING HEADER */}

      <div className="v2-ranking-header">

        <div className="v2-ranking-disease">

          <div
            className={`v2-ranking-position ${
              isPrimary ? "v2-ranking-first" : ""
            }`}
          >

            {isPrimary ? (
              <Trophy size={17} />
            ) : (
              prediction.rank
            )}

          </div>

          <div className="v2-ranking-name">

            <h3>{prediction.disease}</h3>

            {isPrimary && (
              <span className="v2-ranking-label">
                Highest-ranked category
              </span>
            )}

          </div>

        </div>

        <strong className="v2-ranking-score">

          {formatModelScore(prediction.score)}

        </strong>

      </div>


      {/* HORIZONTAL SCORE BAR */}

      <div
        className="v2-ranking-track"
        role="progressbar"
        aria-label={`${prediction.disease} model score`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={clampPercentage(
          prediction.score
        )}
      >

        <div
          className={`v2-ranking-fill ${
            isPrimary
              ? "v2-ranking-fill-primary"
              : ""
          }`}
          style={{
            width: `${clampPercentage(
              prediction.score
            )}%`,
          }}
        />

      </div>

    </article>
  );
}


/* ========================================
   DISEASE RANKING COMPONENT
======================================== */

export default function DiseaseRanking({
  result,
}) {

  // Never display withheld predictions.

  if (!canDisplayPredictions(result)) {
    return null;
  }

  const predictions = getTopPredictions(
    result
  ).slice(0, 5);

  if (predictions.length === 0) {
    return null;
  }

  const scoreType = getScoreType(result);

  const combinedScore = predictions.reduce(
    (total, prediction) =>
      total + prediction.score,
    0
  );

  return (

    <section className="v2-panel v2-disease-ranking">

      {/* SECTION HEADER */}

      <div className="v2-result-card-header">

        <div className="v2-result-heading">

          <div className="v2-result-heading-icon">
            <BarChart3 size={26} />
          </div>

          <div>

            <h2>Top disease rankings</h2>

            <p>
              Highest-scoring disease categories
              returned by the ensemble.
            </p>

          </div>

        </div>

        <span className="v2-ranking-count">

          <Layers size={15} />

          Top {predictions.length}

        </span>

      </div>


      {/* SCORE TYPE */}

      <div className="v2-ranking-score-type">

        <span>{scoreType}</span>

        <span>0–100%</span>

      </div>


      {/* RANKING LIST */}

      <div className="v2-ranking-list">

        {predictions.map((prediction) => (

          <RankingRow
            key={`${prediction.rank}-${prediction.disease}`}
            prediction={prediction}
          />

        ))}

      </div>


      {/* CHART SCALE */}

      <div className="v2-ranking-scale">

        <span>0%</span>
        <span>25%</span>
        <span>50%</span>
        <span>75%</span>
        <span>100%</span>

      </div>


      {/* RANKING SUMMARY */}

      <div className="v2-ranking-summary">

        <div>

          <span>Displayed categories</span>

          <strong>{predictions.length}</strong>

        </div>

        <div>

          <span>Combined model score</span>

          <strong>
            {formatModelScore(combinedScore)}
          </strong>

        </div>

      </div>


      {/* INTERPRETATION NOTICE */}

      <div className="v2-result-information">

        <Info size={19} />

        <p>

          These rankings represent relative model
          scores across predefined disease categories.

          The displayed categories may not include
          every possible medical condition.

          Model scores are not clinically validated
          disease probabilities and must not be
          interpreted as medical diagnoses.

        </p>

      </div>

    </section>

  );
}
