import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = { title: "InterviewAI — Practice with purpose", description: "AI-powered theory interview practice." };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="en"><body>{children}</body></html>; }
