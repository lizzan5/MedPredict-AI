
import { lazy, Suspense } from "react";

import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
} from "react-router-dom";

import DashboardLayout from "./layouts/DashboardLayout";
import LoadingState from "./components/v2/LoadingState";

const Dashboard = lazy(() => import("./pages/Dashboard"));

const PredictionV2 = lazy(() => import("./pages/PredictionV2"));

const Performance = lazy(() => import("./pages/Performance"));

const Reliability = lazy(() => import("./pages/Reliability"));

const Dataset = lazy(() => import("./pages/Dataset"));

const About = lazy(() => import("./pages/About"));

export default function App() {
  return (
    <BrowserRouter>
      <Suspense
        fallback={
          <LoadingState message="Loading page..." />
        }
      >
        <Routes>
          <Route element={<DashboardLayout />}>

            <Route index element={<Dashboard />} />

            <Route
              path="prediction"
              element={<PredictionV2 />}
            />

            <Route
              path="performance"
              element={<Performance />}
            />

            <Route
              path="reliability"
              element={<Reliability />}
            />

            <Route
              path="dataset"
              element={<Dataset />}
            />

            <Route
              path="about"
              element={<About />}
            />

            <Route
              path="*"
              element={<Navigate to="/" replace />}
            />

          </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}
