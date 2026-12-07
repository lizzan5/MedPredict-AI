
import { Menu, RefreshCw } from "lucide-react";

import { useLocation } from "react-router-dom";

const pageTitles = {
  "/": "Dashboard",
  "/prediction": "Disease Prediction",
  "/performance": "Model Performance",
  "/reliability": "Model Reliability",
  "/dataset": "Dataset Explorer",
  "/about": "About Project",
};

export default function Header({
  onMenuClick,
  health,
  loading,
  error,
  onRefresh,
}) {
  const location = useLocation();

  const title =
    pageTitles[location.pathname] ||
    "MedPredict AI";

  const online =
    !loading &&
    !error &&
    health?.status === "ready";

  const status = loading
    ? "Connecting..."
    : online
      ? "System online"
      : "API unavailable";

  return (
    <header className="v2-header">
      <div className="v2-header-left">
        <button
          className="v2-menu-button"
          onClick={onMenuClick}
          aria-label="Open navigation"
        >
          <Menu size={24} />
        </button>

        <div>
          <h2>{title}</h2>

          <p>
            AI-powered research platform
          </p>
        </div>
      </div>

      <div className="v2-header-right">
        <div
          role="status"
          className={`v2-system-status ${
            loading
              ? "connecting"
              : online
                ? "online"
                : "offline"
          }`}
        >
          <span className="v2-status-dot" />

          {status}
        </div>

        <button
          className="v2-icon-button"
          onClick={onRefresh}
          disabled={loading}
          aria-label="Refresh system status"
          title="Refresh system status"
        >
          <RefreshCw
            size={18}
            className={loading ? "v2-spin" : ""}
          />
        </button>
      </div>
    </header>
  );
}
