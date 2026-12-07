export default function MetricCard({
  icon: Icon,
  label,
  value,
  description,
}) {
  return (
    <article className="v2-metric-card">
      <div className="v2-metric-icon">
        <Icon size={23} />
      </div>

      <p className="v2-metric-label">
        {label}
      </p>

      <h2 className="v2-metric-value">
        {value}
      </h2>

      {description && (
        <p className="v2-metric-description">
          {description}
        </p>
      )}
    </article>
  );
}