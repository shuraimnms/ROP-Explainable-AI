import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Activity, BookOpen, Cpu, History, LayoutDashboard, Menu, ScanEye, X } from "lucide-react";
import { useBackend } from "../lib/useApi";
import StatusPill from "./StatusPill";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/analyze", label: "Analyze image", icon: ScanEye },
  { to: "/history", label: "History", icon: History },
  { to: "/model", label: "Model & pipeline", icon: Cpu },
  { to: "/about", label: "About & docs", icon: BookOpen },
];

export default function Layout() {
  const [open, setOpen] = useState(false);
  const { health, error } = useBackend();
  const { pathname } = useLocation();
  const title = NAV.find((n) => (n.end ? pathname === n.to : pathname.startsWith(n.to)))?.label ?? "Dashboard";

  return (
    <div className="shell">
      <aside className={`sidebar ${open ? "open" : ""}`} aria-label="Main navigation">
        <div className="brand">
          <img src="/logo.svg" alt="" width={36} height={36} />
          <div>
            <div className="brand-name">ROP Vision <span>AI</span></div>
            <div className="brand-sub">Explainable ROP screening</div>
          </div>
          <button className="icon-btn only-mobile" onClick={() => setOpen(false)} aria-label="Close menu"><X size={20} /></button>
        </div>
        <nav>
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} onClick={() => setOpen(false)} className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}>
              <Icon size={18} /> <span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="foot-row"><Activity size={14} /> API <StatusPill health={health} error={error} /></div>
          <p>Research prototype. Not a medical device.</p>
        </div>
      </aside>
      {open && <div className="scrim" onClick={() => setOpen(false)} />}
      <div className="main">
        <header className="topbar">
          <button className="icon-btn only-mobile" onClick={() => setOpen(true)} aria-label="Open menu"><Menu size={22} /></button>
          <h1>{title}</h1>
          <div className="topbar-right"><StatusPill health={health} error={error} /></div>
        </header>
        {health?.model_status === "untrained_demo" && (
          <div className="demo-banner" role="alert">
            <strong>Demo mode:</strong> no trained ROP checkpoint is loaded. The model runs real EfficientNet-B3 inference and
            Grad-CAM, but its classification head is untrained, so outputs are <u>meaningless</u>. See Model &amp; pipeline.
          </div>
        )}
        <main className="content"><Outlet /></main>
      </div>
    </div>
  );
}
