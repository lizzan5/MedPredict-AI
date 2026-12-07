
import {
  Users,
  CheckCircle,
  Circle,
  Info,
  Layers,
} from "lucide-react";

import {
  canDisplayPredictions,
  getModelAgreement,
  formatModelScore,
  clampPercentage,
  isValidNumber,
} from "../../utils/resultUtils";


/* ========================================
   MODEL AGREEMENT COMPONENT
======================================== */

export default function ModelAgreement({
  result,
}) {

  // Respect backend visibility safeguards.

  if (!canDisplayPredictions(result)) {
    return null;
  }

  const agreement = getModelAgreement(result);

  if (
    !agreement ||
    !isValidNumber(agreement.percentage)
  ) {
    return null;
  }

  const percentage = clampPercentage(
    agreement.percentage
  );

  const agreeingModels = agreement.agreeingModels;

  const totalModels = agreement.totalModels;

  const hasModelCounts =
    Number.isInteger(agreeingModels) &&
    Number.isInteger(totalModels) &&
    totalModels > 0 &&
    agreeingModels >= 0 &&
    agreeingModels <= totalModels;

  const individualPredictions =
    agreement.individualPredictions;

  const modelEntries =
    individualPredictions &&
    typeof individualPredictions === "object" &&
    !Array.isArray(individualPredictions)

      ? Object.entries(individualPredictions)
          .filter(
            ([name, prediction]) =>
              typeof prediction === "string"
          )

      : [];

  const agreementThreshold =
    result?.uncertainty_assessment
      ?.checks?.model_agreement?.threshold;


  return (

    <section className="v2-panel v2-model-agreement">

      {/* SECTION HEADER */}

      <div className="v2-result-card-header">

        <div className="v2-result-heading">

          <div className="v2-result-heading-icon">
            <Users size={26} />
          </div>

          <div>

            <h2>Model agreement</h2>

            <p>
              Agreement among the machine
              learning ensemble models.
            </p>

          </div>

        </div>

      </div>


      {/* AGREEMENT OVERVIEW */}

      <div className="v2-agreement-overview">

        <div className="v2-agreement-circle">

          <svg
            viewBox="0 0 120 120"
            role="img"
            aria-label={`Model agreement ${percentage}%`}
          >

            <circle
              className="v2-agreement-circle-track"
              cx="60"
              cy="60"
              r="50"
              fill="none"
              strokeWidth="10"
            />

            <circle
              className="v2-agreement-circle-fill"
              cx="60"
              cy="60"
              r="50"
              fill="none"
              strokeWidth="10"
              strokeLinecap="round"
              pathLength="100"
              strokeDasharray={`${percentage} 100`}
              transform="rotate(-90 60 60)"
            />

          </svg>

          <div className="v2-agreement-circle-content">

            <strong>
              {formatModelScore(percentage, 0)}
            </strong>

            <span>Agreement</span>

          </div>

        </div>


        <div className="v2-agreement-details">

          <span className="v2-agreement-label">
            Ensemble agreement
          </span>

          <h3>
            {percentage === 100
              ? "Full model agreement"
              : "Partial model agreement"}
          </h3>

          <p>
            {hasModelCounts
              ? `${agreeingModels} of ${totalModels} models agree with the highest-ranked category.`
              : "Percentage of ensemble models agreeing with the highest-ranked category."}
          </p>

          {isValidNumber(agreementThreshold) && (

            <div className="v2-agreement-threshold">

              <CheckCircle size={16} />

              <span>
                Required agreement:{" "}
                {formatModelScore(
                  agreementThreshold,
                  0
                )}
              </span>

            </div>

          )}

        </div>

      </div>


      {/* MODEL COUNT VISUALIZATION */}

      {hasModelCounts && (

        <div className="v2-agreement-model-count">

          <div className="v2-agreement-count-header">

            <span>Model consensus</span>

            <strong>
              {agreeingModels} / {totalModels}
            </strong>

          </div>

          <div className="v2-agreement-indicators">

            {Array.from(
              { length: totalModels },
              (_, index) => (

                <div
                  key={index}
                  className={`v2-agreement-indicator ${
                    index < agreeingModels
                      ? "v2-agreement-indicator-active"
                      : ""
                  }`}
                  aria-label={
                    index < agreeingModels
                      ? "Agreeing model"
                      : "Non-agreeing model"
                  }
                >

                  {index < agreeingModels ? (
                    <CheckCircle size={23} />
                  ) : (
                    <Circle size={23} />
                  )}

                </div>

              )
            )}

          </div>

          <p className="v2-agreement-hint">
            Indicators represent aggregate model
            counts, not specific model identities.
          </p>

        </div>

      )}


      {/* INDIVIDUAL MODEL PREDICTIONS */}

      {modelEntries.length > 0 && (

        <div className="v2-individual-models">

          <div className="v2-individual-models-heading">

            <Layers size={19} />

            <h3>Individual model predictions</h3>

          </div>

          <div className="v2-individual-model-list">

            {modelEntries.map(
              ([modelName, prediction]) => {

                const agrees =
                  prediction === result.prediction;

                return (

                  <article
                    key={modelName}
                    className="v2-individual-model"
                  >

                    <div className="v2-individual-model-icon">

                      {agrees ? (

                        <CheckCircle
                          size={20}
                          className="v2-model-agrees"
                        />

                      ) : (

                        <Circle
                          size={20}
                          className="v2-model-disagrees"
                        />

                      )}

                    </div>

                    <div className="v2-individual-model-details">

                      <h4>{modelName}</h4>

                      <p>{prediction}</p>

                    </div>

                    <span
                      className={`v2-model-agreement-label ${
                        agrees
                          ? "v2-model-agreement-yes"
                          : "v2-model-agreement-no"
                      }`}
                    >

                      {agrees
                        ? "Agrees"
                        : "Different"}

                    </span>

                  </article>

                );

              }
            )}

          </div>

        </div>

      )}


      {/* MISSING INDIVIDUAL MODEL DETAILS */}

      {modelEntries.length === 0 && (

        <div className="v2-agreement-unavailable">

          <Info size={17} />

          <p>
            Individual model predictions are not
            available in this API response.
            Only the available aggregate agreement
            information is displayed.
          </p>

        </div>

      )}


      {/* INTERPRETATION NOTICE */}

      <div className="v2-result-information">

        <Info size={19} />

        <p>
          Model agreement measures consistency
          between ensemble models. Even complete
          agreement does not guarantee a correct
          prediction or establish clinical reliability.
        </p>

      </div>

    </section>

  );
}
