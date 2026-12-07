
import { useState } from "react";

import { Outlet } from "react-router-dom";

import Sidebar from "../components/v2/Sidebar";
import Header from "../components/v2/Header";

import MedicalDisclaimer from
  "../components/v2/MedicalDisclaimer";

import useApi from "../hooks/useApi";

import { getHealth } from "../services/apiV2";

export default function DashboardLayout() {
  const [sidebarOpen, setSidebarOpen] =
    useState(false);

  const {
    data: health,
    loading,
    error,
    refetch,
  } = useApi(getHealth);

  return (
    <div className="v2-app">
      <Sidebar
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="v2-main">
        <Header
          onMenuClick={() => setSidebarOpen(true)}
          health={health}
          loading={loading}
          error={error}
          onRefresh={refetch}
        />

        <div className="v2-page-content">
          <Outlet />

          <MedicalDisclaimer />

          <footer className="v2-footer">
            <span>
              MedPredict AI V2.0
            </span>

            <span>
              Machine Learning Research Project
            </span>
          </footer>
        </div>
      </main>
    </div>
  );
}
