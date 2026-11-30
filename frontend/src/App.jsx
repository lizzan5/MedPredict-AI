
import { useEffect, useState } from "react";
import {
  Activity,
  LayoutDashboard,
  Stethoscope,
  History,
  BarChart3,
  Info,
  BrainCircuit,
  HeartPulse,
  Database,
  ShieldCheck,
  ArrowRight,
  Menu,
} from "lucide-react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ResponsiveContainer,
} from "recharts";

import api from "./api";
import "./App.css";
import Prediction from "./components/Prediction";
import HistoryPage from "./components/History";
import Performance from "./components/Performance";
import About from "./components/About";

const navigation = [
  { name: "Dashboard", icon: LayoutDashboard },
  { name: "Prediction", icon: Stethoscope },
  { name: "History", icon: History },
  { name: "Performance", icon: BarChart3 },
  { name: "About", icon: Info },
];

function StatCard({ icon: Icon, label, value }) {
  return (
    <div className="stat-card">
      <div className="stat-icon">
        <Icon size={24} />
      </div>

      <p>{label}</p>
      <h2>{value}</h2>
    </div>
  );
}

function App() {
  const [page, setPage] = useState("Dashboard");
  const [stats, setStats] = useState(null);
  const [performance, setPerformance] = useState([]);
  const [online, setOnline] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api.get("/api/stats")
      .then((response) => {
        setStats(response.data);
        setOnline(true);
      })
      .catch(() => {
        setOnline(false);
        setError("Unable to connect to FastAPI.");
      });

    api.get("/api/performance")
      .then((response) => {
        setPerformance(response.data);
      })
      .catch(() => {
        setError("Unable to load model performance.");
      });
  }, []);

  function navigate(name) {
    setPage(name);
    setSidebarOpen(false);
  }

  const chartData = performance.map((item) => ({
    name: item.Model,
    Accuracy: Number(
      (item.Accuracy * 100).toFixed(2)
    ),
  }));

  return (
    <div className="app-layout">
      {sidebarOpen && (
        <div
          className="mobile-overlay"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* SIDEBAR */}
      <aside
        className={`sidebar ${sidebarOpen ? "open" : ""}`}
      >
        <div className="brand">
          <div className="brand-icon">
            <img
              src="/logo.svg"
              alt="MedPredict AI logo"
              className="brand-logo"
            />
          </div>

          <div>
            <h2>MedPredict<span> AI</span></h2>
            <p>Intelligent classification</p>
          </div>
        </div>

        <p className="nav-label">WORKSPACE</p>

        <nav>
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-item ${page === name ? "active" : ""
                }`}
              onClick={() => navigate(name)}
            >
              <Icon size={20} />
              {name}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <ShieldCheck size={24} />

          <h4>Educational prototype</h4>

          <p>
            Not intended for medical diagnosis.
          </p>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        <header className="topbar">
          <div className="header-title">
            <button
              className="menu-button"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-label="Toggle navigation"
            >
              <Menu />
            </button>

            <div>
              <h3>{page}</h3>
              <p>AI Disease Prediction System</p>
            </div>
          </div>

          <div
            className={`status ${online ? "online" : "offline"
              }`}
          >
            <span className="status-dot" />

            {online
              ? "API connected"
              : "API unavailable"}
          </div>
        </header>

        <div className="page-content" key={page}>

          {error && (
            <div className="error-message">
              {error}
            </div>
          )}

          {page === "Dashboard" && (
            <>

              {/* HERO SECTION */}
              <section className="hero">
                <div>
                  <span className="eyebrow">
                    MACHINE LEARNING PLATFORM
                  </span>

                  <h1>
                    Intelligence meets
                    <br />
                    healthcare research.
                  </h1>

                  <p>
                    Explore symptom-based classification
                    using trained Machine Learning
                    algorithms.
                  </p>

                  <button
                    className="primary-button"
                    onClick={() => navigate("Prediction")}
                  >
                    Start analysis
                    <ArrowRight size={18} />
                  </button>
                </div>

                <BrainCircuit className="hero-icon" />
              </section>

              {/* STATISTICS CARDS */}
              <div className="stats-grid">
                <StatCard
                  icon={Activity}
                  label="Available symptoms"
                  value={stats?.symptoms ?? "—"}
                />

                <StatCard
                  icon={HeartPulse}
                  label="Disease classes"
                  value={stats?.diseases ?? "—"}
                />

                <StatCard
                  icon={BrainCircuit}
                  label="ML algorithms"
                  value={stats?.algorithms ?? "—"}
                />

                <StatCard
                  icon={Database}
                  label="Unique records"
                  value={stats?.records ?? "—"}
                />
              </div>

              {/* MODEL INFORMATION */}
              <section className="panel">
                <h2>Selected Machine Learning Model</h2>

                <div className="model-info">
                  <BrainCircuit size={32} />

                  <div>
                    <h3>
                      {stats?.model ?? "Loading..."}
                    </h3>

                    <p>
                      Multiclass symptom classification
                    </p>
                  </div>
                </div>
              </section>

              {/* PERFORMANCE CHART */}
              <section className="panel">
                <h2>Model performance</h2>

                <p className="muted">
                  Cross-validation accuracy on the
                  experimental dataset.
                </p>

                <div className="chart-container">
                  {chartData.length > 0 ? (
                    <ResponsiveContainer
                      width="100%"
                      height={320}
                    >
                      <BarChart data={chartData}>
                        <CartesianGrid
                          stroke="#263449"
                          strokeDasharray="3 3"
                        />

                        <XAxis
                          dataKey="name"
                          stroke="#94a3b8"
                          fontSize={11}
                        />

                        <YAxis
                          domain={[0, 100]}
                          stroke="#94a3b8"
                          unit="%"
                        />

                        <Tooltip
                          cursor={{
                            fill: "rgba(20, 184, 166, 0.08)",
                          }}
                          contentStyle={{
                            background: "#0f192b",
                            border: "1px solid #20545b",
                            borderRadius: "12px",
                            padding: "12px",
                            boxShadow: "0 10px 30px #0005",
                          }}
                          labelStyle={{
                            color: "#f1f5f9",
                            fontWeight: 600,
                          }}
                          formatter={(value) => `${value}%`}
                        />

                        <Bar
                          dataKey="Accuracy"
                          fill="#14b8a6"
                          radius={[6, 6, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : (
                    <p className="muted">
                      Performance data unavailable.
                    </p>
                  )}
                </div>

                <p className="notice">
                  Experimental accuracy does not establish
                  real-world medical reliability.
                </p>
              </section>
            </>
          )}
          {/* PREDICTION PAGE */}

          {page === "Prediction" && (
            <Prediction />
          )}

          {page === "History" && (
            <HistoryPage />
          )}

          {page === "Performance" && (
            <Performance />
          )}
          {page === "About" && (
            <About />
          )}

          <footer>
            MedPredict AI · Machine Learning Portfolio Project
          </footer>
        </div>
      </main>
    </div>
  );
}

export default App;
