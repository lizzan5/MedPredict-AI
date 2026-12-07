
import { NavLink } from "react-router-dom";

import {
  Activity,
  LayoutDashboard,
  Stethoscope,
  BarChart3,
  ShieldCheck,
  Database,
  Info,
  X,
} from "lucide-react";

const navigation = [
  {
    name: "Dashboard",
    path: "/",
    icon: LayoutDashboard,
  },
  {
    name: "Prediction",
    path: "/prediction",
    icon: Stethoscope,
  },
  {
    name: "Performance",
    path: "/performance",
    icon: BarChart3,
  },
  {
    name: "Reliability",
    path: "/reliability",
    icon: ShieldCheck,
  },
  {
    name: "Dataset Explorer",
    path: "/dataset",
    icon: Database,
  },
  {
    name: "About",
    path: "/about",
    icon: Info,
  },
];

export default function Sidebar({
  isOpen,
  onClose,
}) {
  return (
    <>
      {isOpen && (
        <button
          className="v2-overlay"
          onClick={onClose}
          aria-label="Close navigation"
        />
      )}

      <aside
        className={`v2-sidebar ${
          isOpen ? "v2-sidebar-open" : ""
        }`}
      >
        <div className="v2-brand">
          <div className="v2-brand-icon">
            <Activity size={28} />
          </div>

          <div>
            <h2>
              MedPredict<span> AI</span>
            </h2>

            <p>Research Platform</p>
          </div>

          <button
            className="v2-close-sidebar"
            onClick={onClose}
            aria-label="Close sidebar"
          >
            <X size={20} />
          </button>
        </div>

        <div className="v2-version">
          VERSION 2.0
        </div>

        <p className="v2-nav-label">
          WORKSPACE
        </p>

        <nav className="v2-navigation">
          {navigation.map(
            ({ name, path, icon: Icon }) => (
              <NavLink
                key={path}
                to={path}
                end={path === "/"}
                onClick={onClose}
                className={({ isActive }) =>
                  `v2-nav-item ${
                    isActive ? "active" : ""
                  }`
                }
              >
                <Icon size={20} />

                <span>{name}</span>
              </NavLink>
            )
          )}
        </nav>

        <div className="v2-sidebar-bottom">
          <ShieldCheck size={26} />

          <h4>Educational prototype</h4>

          <p>
            Built for machine learning research,
            not medical diagnosis.
          </p>
        </div>

        <div className="v2-sidebar-footer">
          MedPredict AI · V2.0
        </div>
      </aside>
    </>
  );
}
