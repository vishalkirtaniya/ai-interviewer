"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { BarChart3, BookOpen, LayoutDashboard, LogOut, Menu, X } from "lucide-react";
import { useState } from "react";
import { Brand } from "@/components/brand";
import { api } from "@/lib/api";

const links = [{ href: "/", label: "Interview", icon: LayoutDashboard }, { href: "/evals", label: "Evaluations", icon: BarChart3 }, { href: "/questions", label: "Question bank", icon: BookOpen, admin: true }];
export function Shell({ children, email, isAdmin }: { children: React.ReactNode; email: string; isAdmin: boolean }) {
  const path = usePathname(); const router = useRouter(); const [open, setOpen] = useState(false);
  async function signOut() { try { await api("/auth/signout", { method: "POST" }); } finally { localStorage.removeItem("ai-interviewer.active-round.v1"); router.replace("/login"); } }
  return <div className="app-shell">
    {open && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setOpen(false)} />}
    <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
      <div className="sidebar-top"><Brand /><button className="icon-button mobile-close" onClick={() => setOpen(false)} aria-label="Close menu"><X size={18}/></button></div>
      <div className="nav-caption">WORKSPACE</div>
      <nav className="nav-list">{links.filter(item => !item.admin || isAdmin).map(item => { const Icon = item.icon; const active = item.href === "/" ? path === "/" || path.startsWith("/interview") || path.startsWith("/results") : path.startsWith(item.href); return <Link key={item.href} href={item.href} className={`nav-link ${active ? "active" : ""}`} onClick={() => setOpen(false)}><Icon size={18}/><span>{item.label}</span>{item.admin && <span className="nav-tag">ADMIN</span>}</Link>; })}</nav>
      <div className="sidebar-bottom"><div className="profile-row"><div className="avatar">{email.slice(0,1).toUpperCase()}</div><div className="profile-copy"><strong>{email}</strong><span>{isAdmin ? "Admin account" : "Candidate account"}</span></div></div><button className="nav-link signout" onClick={signOut}><LogOut size={17}/><span>Sign out</span></button></div>
    </aside>
    <main className="main-area"><header className="mobile-header"><button className="icon-button" onClick={() => setOpen(true)} aria-label="Open navigation"><Menu size={20}/></button><Brand /></header>{children}</main>
  </div>;
}
