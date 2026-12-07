import {
  AlertCircle,
  RefreshCw,
} from "lucide-react";

export default function ErrorState({
  message,
  onRetry,
}) {
  return (
    <div
      className="v2-panel v2-error-state"
      role="alert"
    >
      <AlertCircle size={38} />

      <h3>Unable to load data</h3>

      <p>{message}</p>

      {onRetry && (
        <button
          className="v2-primary-button"
          onClick={onRetry}
        >
          <RefreshCw size={17} />

          Try again
        </button>
      )}
    </div>
  );
}