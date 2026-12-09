import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "HK AURA AI",
  description:
    "One Vision. One Intelligence. A multimodal visual intelligence platform.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
