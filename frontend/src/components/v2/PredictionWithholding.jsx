
import { useState } from "react";

import {
  ShieldCheck,
  ShieldAlert,
  Layers,
  BrainCircuit,
  ClipboardCheck,
  CheckCircle,
  XCircle,
  ArrowDown,
  AlertTriangle,
  RotateCcw,
  Info,
  MinusCircle,
} from "lucide-react";

import {
  getThresholdData,
  formatThreshold,
  isValidNumber,
} from "../../utils/reliabilityUtils";


/* ========================================
   FLOWCHART COMPONENT
======================================== */

function FlowStep({
  icon: Icon,
  title,
  description,
  tone = "default",
}) {

  return (

    <article
      className={`v2-withholding-flow-step v2-withholding-flow-${tone}`}
    >

      <div className="v2-withholding-flow-icon">

        <Icon size={27} />

      </div>

      <h3>{title}</h3>

      <p>{description}</p>

    </article>

  );

}


/* ========================================
   SIMULATOR INPUT
======================================== */

function SimulatorInput({
  id,
  label,
  value,
  min,
  max,
  step = 1,
  unit = "",
  onChange,
}) {

  return (

    <div className="v2-guard-input">

      <div className="v2-guard-input-header">

        <label htmlFor={id}>

          {label}

        </label>

        <strong>

          {step < 1
            ? value.toFixed(2)
            : value}

          {unit}

        </strong>

      </div>

      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) =>
          onChange(Number(event.target.value))
        }
      />

      <div className="v2-guard-input-labels">

        <span>{min}{unit}</span>

        <span>{max}{unit}</span>

      </div>

    </div>

  );

}


/* ========================================
   MAIN COMPONENT
======================================== */

export default function PredictionWithholding({
  thresholds,
}) {

  const thresholdData =
    getThresholdData(thresholds);


  /* ========================================
     SIMULATOR STATE
  ======================================== */

  const [evidence, setEvidence] =
    useState(5);

  const [topScore, setTopScore] =
    useState(75);

  const [scoreMargin, setScoreMargin] =
    useState(40);

  const [agreeingModels, setAgreeingModels] =
    useState(4);

  const [entropy, setEntropy] =
    useState(0.35);


  // Our current primary ensemble has five models.

  const totalModels = 5;

  const agreement =
    (agreeingModels / totalModels) * 100;


  /* ========================================
     VALIDATE THRESHOLD CONFIGURATION
  ======================================== */

  const requiredIds = [

    "evidence_quantity",

    "top_model_score",

    "score_margin",

    "model_agreement",

    "normalized_entropy",

  ];


  const configurationAvailable =

    thresholdData.length === 5 &&

    requiredIds.every((id) =>

      thresholdData.some(

        (threshold) =>
          threshold.id === id &&
          isValidNumber(threshold.value)

      )

    );


  /* ========================================
     SIMULATED INPUT VALUES
  ======================================== */

  const simulatedValues = {

    evidence_quantity: evidence,

    top_model_score: topScore,

    score_margin: scoreMargin,

    model_agreement: agreement,

    normalized_entropy: entropy,

  };


  /* ========================================
     EVALUATE THRESHOLD CHECKS
  ======================================== */

  const checks = configurationAvailable

    ? thresholdData.map((threshold) => {

        const value =
          simulatedValues[threshold.id];

        const passed =

          threshold.operator === ">="

            ? value >= threshold.value

            : value <= threshold.value;

        return {

          ...threshold,

          simulatedValue: value,

          passed,

        };

      })

    : [];


  const evidenceCheck = checks.find(

    (check) =>
      check.id === "evidence_quantity"

  );


  const insufficientEvidence =

    configurationAvailable &&
    evidenceCheck?.passed === false;


  const evaluatedChecks =

    insufficientEvidence

      ? checks.filter(

          (check) =>
            check.id === "evidence_quantity"

        )

      : checks;


  const passedChecks =
    evaluatedChecks.filter(
      (check) => check.passed
    ).length;


  const allPassed =

    configurationAvailable &&
    !insufficientEvidence &&
    passedChecks === 5;


  /* ========================================
     DETERMINE SIMULATED STATUS
  ======================================== */

  const status =

    !configurationAvailable

      ? "unavailable"

      : insufficientEvidence

        ? "insufficient_evidence"

        : allPassed

          ? "thresholds_met"

          : "uncertain";


  const STATUS_CONFIG = {

    unavailable: {

      title: "Configuration unavailable",

      icon: Info,

      tone: "default",

      description:
        "The complete backend threshold configuration is required.",

    },

    insufficient_evidence: {

      title: "Insufficient evidence",

      icon: Layers,

      tone: "warning",

      description:
        "The minimum evidence requirement is not satisfied. Inference would not be performed.",

    },

    uncertain: {

      title: "Prediction withheld",

      icon: ShieldAlert,

      tone: "danger",

      description:
        "One or more uncertainty requirements are not satisfied. Disease rankings would remain hidden.",

    },

    thresholds_met: {

      title: "Thresholds met",

      icon: ShieldCheck,

      tone: "success",

      description:
        "All configured requirements are satisfied. Educational disease rankings may be displayed.",

    },

  };


  const result =
    STATUS_CONFIG[status];

  const ResultIcon =
    result.icon;


  /* ========================================
     RESET SIMULATOR
  ======================================== */

  function resetSimulator() {

    setEvidence(5);

    setTopScore(75);

    setScoreMargin(40);

    setAgreeingModels(4);

    setEntropy(0.35);

  }


  /* ========================================
     FORMAT SIMULATED VALUES
  ======================================== */

  function formatSimulatedValue(check) {

    const value =
      check.simulatedValue;

    if (check.unit === "decimal") {

      return value.toFixed(2);

    }

    if (check.unit === "%") {

      return `${value}%`;

    }

    return `${value} ${check.unit}`;

  }


  return (

    <section className="v2-panel v2-prediction-withholding">


      {/* SECTION HEADER */}

      <div className="v2-reliability-section-header">

        <div className="v2-reliability-section-icon">

          <ShieldAlert size={25} />

        </div>

        <div>

          <h2>Prediction withholding mechanism</h2>

          <p>
            Understand how evidence requirements
            and uncertainty controls determine
            prediction visibility.
          </p>

        </div>

      </div>


      {/* =====================================
          PREDICTION FLOWCHART
      ===================================== */}

      <div className="v2-withholding-flowchart">

        <FlowStep

          icon={Layers}

          title="Patient evidence"

          description="Receive and validate demographic information and selected evidence groups."

        />


        <div className="v2-withholding-flow-arrow">

          <ArrowDown size={25} />

        </div>


        <FlowStep

          icon={ClipboardCheck}

          title="Evidence quantity assessment"

          description="Check whether the minimum active evidence requirement is satisfied."

        />


        <div className="v2-withholding-branches">

          <div className="v2-withholding-branch">

            <span>Requirement failed</span>

            <ArrowDown size={23} />

            <FlowStep

              icon={XCircle}

              title="Insufficient evidence"

              description="Do not perform inference. Disease rankings remain hidden."

              tone="warning"

            />

          </div>


          <div className="v2-withholding-branch">

            <span>Requirement satisfied</span>

            <ArrowDown size={23} />

            <FlowStep

              icon={BrainCircuit}

              title="Ensemble inference"

              description="Generate model scores using the primary ensemble."

              tone="primary"

            />

            <ArrowDown size={23} />

            <FlowStep

              icon={ShieldCheck}

              title="Uncertainty assessment"

              description="Evaluate model score, score margin, model agreement and normalized entropy."

            />

          </div>

        </div>


        <div className="v2-withholding-final-branches">

          <div className="v2-withholding-branch">

            <span>Any requirement failed</span>

            <ArrowDown size={23} />

            <FlowStep

              icon={ShieldAlert}

              title="Prediction withheld"

              description="Return uncertainty information without displaying disease rankings."

              tone="danger"

            />

          </div>


          <div className="v2-withholding-branch">

            <span>All requirements satisfied</span>

            <ArrowDown size={23} />

            <FlowStep

              icon={CheckCircle}

              title="Thresholds met"

              description="Display educational model rankings with appropriate limitations."

              tone="success"

            />

          </div>

        </div>

      </div>


      {/* =====================================
          INTERACTIVE RULE SIMULATOR
      ===================================== */}

      <div className="v2-guard-simulator">

        <div className="v2-guard-simulator-header">

          <div>

            <h3>Interactive prediction guard simulator</h3>

            <p>
              Adjust illustrative inputs to explore
              the configured decision rules.
            </p>

          </div>

          <button
            type="button"
            className="v2-secondary-button"
            onClick={resetSimulator}
          >

            <RotateCcw size={17} />

            Reset

          </button>

        </div>


        {configurationAvailable ? (

          <>

            <div className="v2-guard-simulator-grid">


              {/* SIMULATOR INPUTS */}

              <div className="v2-guard-inputs">

                <SimulatorInput

                  id="guard-evidence"

                  label="Active evidence groups"

                  value={evidence}

                  min={0}

                  max={20}

                  onChange={setEvidence}

                />


                <SimulatorInput

                  id="guard-top-score"

                  label="Top model score"

                  value={topScore}

                  min={0}

                  max={100}

                  unit="%"

                  onChange={(value) => {

                    setTopScore(value);

                    setScoreMargin((previous) =>

                      Math.min(previous, value)

                    );

                  }}

                />


                <SimulatorInput

                  id="guard-score-margin"

                  label="Score margin"

                  value={scoreMargin}

                  min={0}

                  max={topScore}

                  unit=" pp"

                  onChange={setScoreMargin}

                />


                <SimulatorInput

                  id="guard-agreement"

                  label="Agreeing component models"

                  value={agreeingModels}

                  min={0}

                  max={totalModels}

                  onChange={setAgreeingModels}

                />


                <SimulatorInput

                  id="guard-entropy"

                  label="Normalized entropy"

                  value={entropy}

                  min={0}

                  max={1}

                  step={0.01}

                  onChange={setEntropy}

                />

              </div>


              {/* SIMULATOR ASSESSMENT */}

              <div className="v2-guard-assessment">

                <h3>Uncertainty assessment</h3>

                {checks.map((check) => {

                  const skipped =

                    insufficientEvidence &&

                    check.id !== "evidence_quantity";

                  const CheckIcon =

                    skipped

                      ? MinusCircle

                      : check.passed

                        ? CheckCircle

                        : XCircle;

                  const tone =

                    skipped

                      ? "skipped"

                      : check.passed

                        ? "passed"

                        : "failed";

                  return (

                    <article

                      key={check.id}

                      className={`v2-guard-check v2-guard-check-${tone}`}

                    >

                      <CheckIcon size={23} />

                      <div className="v2-guard-check-details">

                        <strong>{check.label}</strong>

                        <span>

                          Required: {formatThreshold(check)}

                        </span>

                      </div>

                      <div className="v2-guard-check-value">

                        <strong>

                          {skipped

                            ? "N/A"

                            : formatSimulatedValue(check)}

                        </strong>

                        <span>

                          {skipped

                            ? "Skipped"

                            : check.passed

                              ? "Passed"

                              : "Failed"}

                        </span>

                      </div>

                    </article>

                  );

                })}

              </div>

            </div>


            {/* SIMULATED RESULT */}

            <div

              className={`v2-guard-result v2-guard-result-${result.tone}`}

              aria-live="polite"

            >

              <ResultIcon size={34} />

              <div>

                <h3>{result.title}</h3>

                <p>{result.description}</p>

              </div>

              <div className="v2-guard-result-count">

                <strong>

                  {passedChecks}/{evaluatedChecks.length}

                </strong>

                <span>Checks passed</span>

              </div>

            </div>

          </>

        ) : (

          <div className="v2-reliability-empty">

            <AlertTriangle size={38} />

            <h3>Threshold configuration unavailable</h3>

            <p>
              The simulator requires all five
              configured backend thresholds.
            </p>

          </div>

        )}

      </div>


      {/* =====================================
          IMPORTANT LIMITATIONS
      ===================================== */}

      <div className="v2-reliability-information">

        <Info size={22} />

        <div>

          <strong>
            Understanding prediction withholding
          </strong>

          <p>
            This simulator demonstrates the current
            backend decision rules using illustrative
            inputs. It does not perform live inference
            or return disease predictions.
          </p>

          <p>
            Simulator inputs are independently
            adjustable and may not represent a
            mathematically realizable probability
            distribution.
          </p>

          <p>
            The actual prediction guard is enforced
            by the backend, not by this visualization.
          </p>

          <p>
            Withholding reduces the display of
            uncertain outputs under configured
            research rules but does not guarantee
            clinical safety or diagnostic correctness.
          </p>

        </div>

      </div>


    </section>

  );

}
