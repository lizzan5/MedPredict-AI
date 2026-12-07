import { LoaderCircle } from "lucide-react";

export default function LoadingState({
  message = "Loading data...",
}) {
  return (
    <div
      className="v2-panel v2-loading-state"
      role="status"
    >
      <LoaderCircle
        size={38}
        className="v2-spin"
      />

      <h3>{message}</h3>

      <p>
        Please wait while we retrieve
        information from the backend.
      </p>
    </div>
  );
}