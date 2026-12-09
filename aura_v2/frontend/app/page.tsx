"use client";

import { useState } from "react";
import {
  BrainCircuit,
  Video,
  Search,
  Database,
  Globe,
  Layers3,
  ShieldCheck,
  Menu,
  X,
  Sparkles,
} from "lucide-react";

import SystemStatus from "../components/system-status";
import VideoUpload from "../components/video-upload";
import SearchPanel from "../components/search-panel";

const modules = [
  { name: "Visual Analysis", icon: Video },
  { name: "Semantic Retrieval", icon: Search },
  { name: "AI Intelligence", icon: BrainCircuit },
  { name: "Video Processing", icon: Layers3 },
  { name: "Knowledge Search", icon: Globe },
  { name: "Evidence Reports", icon: Database },
];

export default function Home() {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <div className="aura-shell">
      <aside
        className="aura-sidebar"
        style={{
          display: menuOpen ? "block" : undefined,
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between" }}>
          <div>
            <h2 style={{ fontSize: 25, letterSpacing: 2 }}>
              HK <span style={{ color: "#a995ff" }}>AURA</span>
            </h2>
            <p className="aura-muted" style={{ fontSize: 10 }}>
              ONE VISION. ONE INTELLIGENCE.
            </p>
          </div>

          <button
            onClick={() => setMenuOpen(false)}
            aria-label="Close menu"
            className="mobile-close"
            style={{
              background: "transparent",
              color: "white",
              border: 0,
            }}
          >
            <X />
          </button>
        </div>

        <p className="aura-muted" style={{ marginTop: 40, fontSize: 11 }}>
          INTELLIGENCE MODULES
        </p>

        {modules.map((item) => {
          const Icon = item.icon;

          return (
            <div
              key={item.name}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 12,
                padding: 13,
                marginTop: 7,
                background: "rgba(255,255,255,0.035)",
                borderRadius: 10,
                fontSize: 13,
              }}
            >
              <Icon size={18} color="#a995ff" />
              {item.name}
            </div>
          );
        })}

        <div style={{ marginTop: 35 }}>
          <ShieldCheck size={17} style={{ display: "inline" }} />
          <span style={{ fontSize: 12, marginLeft: 9 }}>
            Privacy & Security
          </span>
        </div>
      </aside>

      <main className="aura-main">
        <button
          onClick={() => setMenuOpen(!menuOpen)}
          aria-label="Toggle menu"
          className="mobile-menu"
          style={{
            background: "transparent",
            color: "white",
            border: 0,
            marginBottom: 20,
          }}
        >
          <Menu size={24} />
        </button>

        <header
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 15,
            marginBottom: 40,
          }}
        >
          <div>
            <p className="aura-muted" style={{ fontSize: 11 }}>
              HK HYPERTECH / VISUAL INTELLIGENCE
            </p>

            <h1 style={{ fontSize: 30, marginTop: 8 }}>
              AURA AI <span style={{ color: "#a995ff" }}>10.0</span>
            </h1>
          </div>

          <SystemStatus />
        </header>

        <section style={{ marginBottom: 30 }}>
          <Sparkles size={22} color="#a995ff" />

          <h2 style={{ fontSize: 34, marginTop: 14 }}>
            One Vision.
            <br />
            <span style={{ color: "#a995ff" }}>
              One Intelligence.
            </span>
          </h2>

          <p
            className="aura-muted"
            style={{
              marginTop: 14,
              maxWidth: 650,
              lineHeight: 1.8,
              fontSize: 13,
            }}
          >
            A multimodal visual intelligence platform designed
            to analyse authorized video footage, retrieve relevant
            visual evidence and answer natural-language queries.
          </p>
        </section>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit,minmax(280px,1fr))",
            gap: 20,
          }}
        >
          <VideoUpload />
          <SearchPanel />
        </div>

        <section style={{ marginTop: 35 }}>
          <h3 style={{ fontSize: 19, marginBottom: 18 }}>
            Platform Architecture
          </h3>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit,minmax(180px,1fr))",
              gap: 14,
            }}
          >
            {modules.map((item) => {
              const Icon = item.icon;

              return (
                <div className="aura-card" key={item.name}>
                  <Icon size={23} color="#a995ff" />
                  <h4 style={{ marginTop: 14, fontSize: 14 }}>
                    {item.name}
                  </h4>
                  <p
                    className="aura-muted"
                    style={{ marginTop: 8, fontSize: 11 }}
                  >
                    Integration in progress
                  </p>
                </div>
              );
            })}
          </div>
        </section>

        <footer
          className="aura-muted"
          style={{
            marginTop: 45,
            paddingTop: 20,
            borderTop: "1px solid var(--border)",
            fontSize: 11,
          }}
        >
          HK HYPERTECH © 2026 — AURA AI 10.0
          <br />
          Analyse only footage you are authorized to use.
        </footer>
      </main>

      <style jsx>{`
        .mobile-menu,
        .mobile-close {
          display: none;
        }

        @media (max-width: 760px) {
          .mobile-menu,
          .mobile-close {
            display: block;
          }

          .aura-sidebar {
            display: none;
          }
        }
      `}</style>
    </div>
  );
            }
