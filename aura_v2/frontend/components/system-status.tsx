"use client";

import { useEffect, useState } from "react";
import { getAuraSystemStatus } from "../lib/health";

export default function SystemStatus() {
  const [status, setStatus] = useState("Checking...");
  const [online, setOnline] = useState(false);

  useEffect(() => {
    let active = true;

    async function checkStatus() {
      const result = await getAuraSystemStatus();

      if (active) {
        setStatus(result.message);
        setOnline(result.online);
      }
    }

    checkStatus();

    const interval = setInterval(checkStatus, 15000);

    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  return (
    <div
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 9,
        padding: "9px 14px",
        border: "1px solid rgba(255,255,255,0.1)",
        borderRadius: 30,
        fontSize: 12,
      }}
    >
      <span
        style={{
          width: 8,
          height: 8,
          borderRadius: "50%",
          background: online ? "#65e6a3" : "#f0ad4e",
        }}
      />
      <span>
        Backend: {status}
      </span>
    </div>
  );
}
