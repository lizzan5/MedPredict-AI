
/* ========================================
   EVIDENCE TYPE LABELS
======================================== */

export function getEvidenceTypeLabel(type) {
  const labels = {
    B: "Yes / No",
    C: "Single choice",
    M: "Multiple choice",
  };

  return labels[type] || "Unknown";
}

/* ========================================
   EVIDENCE CATEGORY
======================================== */

export function getEvidenceCategory(evidence) {
  return evidence.is_antecedent
    ? "Medical history"
    : "Symptoms";
}

/* ========================================
   CHECK WHETHER EVIDENCE IS ANSWERED
======================================== */

export function isEvidenceAnswered(value) {
  if (value === null || value === undefined) {
    return false;
  }

  if (Array.isArray(value)) {
    return value.length > 0;
  }

  if (typeof value === "string") {
    return value.trim().length > 0;
  }

  return true;
}

/* ========================================
   CHECK ACTIVE EVIDENCE
======================================== */

export function isActiveEvidence(value) {
  if (!isEvidenceAnswered(value)) {
    return false;
  }

  if (typeof value === "boolean") {
    return value === true;
  }

  return true;
}

/* ========================================
   COUNT EVIDENCE
======================================== */

export function getEvidenceCounts(evidences = {}) {
  const values = Object.values(evidences);

  const answered = values.filter(
    isEvidenceAnswered
  ).length;

  const active = values.filter(
    isActiveEvidence
  ).length;

  const negative = values.filter(
    (value) => value === false
  ).length;

  return {
    answered,
    active,
    negative,
  };
}

/* ========================================
   SEARCH AND FILTER EVIDENCE
======================================== */

export function filterEvidences(
  evidences = [],
  search = "",
  category = "all",
  selected = {}
) {
  const query = search.trim().toLowerCase();

  return evidences.filter((evidence) => {
    if (evidence.supported === false) {
      return false;
    }

    const searchableText = [
      evidence.id,
      evidence.question,
      evidence.code_question,
      ...(evidence.options || []).map(
        (option) => option.label
      ),
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();

    const matchesSearch =
      !query || searchableText.includes(query);

    let matchesCategory = true;

    if (category === "symptoms") {
      matchesCategory = !evidence.is_antecedent;
    }

    if (category === "history") {
      matchesCategory = evidence.is_antecedent;
    }

    if (category === "selected") {
      matchesCategory = isEvidenceAnswered(
        selected[evidence.id]
      );
    }

    return matchesSearch && matchesCategory;
  });
}

/* ========================================
   GET OPTION LABEL
======================================== */

export function getOptionLabel(evidence, value) {
  const option = (evidence.options || []).find(
    (item) => item.value === value
  );

  return option?.label || String(value);
}

/* ========================================
   FORMAT SELECTED ANSWERS
======================================== */

export function formatEvidenceValue(
  evidence,
  value
) {
  if (!isEvidenceAnswered(value)) {
    return "Not answered";
  }

  if (evidence.type === "B") {
    return value === true ? "Yes" : "No";
  }

  if (evidence.type === "C") {
    return getOptionLabel(evidence, value);
  }

  if (
    evidence.type === "M" &&
    Array.isArray(value)
  ) {
    return value
      .map((item) =>
        getOptionLabel(evidence, item)
      )
      .join(", ");
  }

  return String(value);
}

/* ========================================
   PREPARE SELECTED EVIDENCE LIST
======================================== */

export function getSelectedEvidenceList(
  catalog = [],
  selected = {}
) {
  return catalog
    .filter((evidence) =>
      isEvidenceAnswered(selected[evidence.id])
    )
    .map((evidence) => ({
      ...evidence,
      value: selected[evidence.id],
      displayValue: formatEvidenceValue(
        evidence,
        selected[evidence.id]
      ),
      active: isActiveEvidence(
        selected[evidence.id]
      ),
    }));
}

/* ========================================
   CLEAN EVIDENCE PAYLOAD
======================================== */

export function prepareEvidencePayload(
  selected = {}
) {
  const payload = {};

  for (const [id, value] of Object.entries(selected)) {
    if (!isEvidenceAnswered(value)) {
      continue;
    }

    if (Array.isArray(value)) {
      payload[id] = [...new Set(value)];
    } else {
      payload[id] = value;
    }
  }

  return payload;
}

/* ========================================
   VALIDATE PATIENT INFORMATION
======================================== */

export function validatePatientInformation(
  age,
  sex
) {
  const errors = {};

  const ageValue = Number(age);

  if (
    age === "" ||
    age === null ||
    age === undefined
  ) {
    errors.age = "Age is required.";
  } else if (
    !Number.isFinite(ageValue) ||
    ageValue < 0 ||
    ageValue > 120
  ) {
    errors.age = "Age must be between 0 and 120.";
  }

  if (!["M", "F"].includes(sex)) {
    errors.sex = "Please select a sex.";
  }

  return {
    valid: Object.keys(errors).length === 0,
    errors,
  };
}
