"use client";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { api, ApiRequestError } from "@/lib/api";
import { Shell } from "@/components/shell";
export type Me = { email: string; is_admin: boolean };
export function AuthGate({ children }: { children: (me: Me) => React.ReactNode }) {
  const [me, setMe] = useState<Me | null>(null); const [error, setError] = useState(""); const router = useRouter();
  useEffect(() => { api<Me>("/auth/me").then(setMe).catch(e => { if (e instanceof ApiRequestError && e.status === 401) router.replace("/login"); else setError("Could not connect to the interview service. Check that the backend is running."); }); }, [router]);
  if (!me) return <div className="center-state"><div className="loader"/><p>{error || "Checking your session…"}</p></div>;
  return <Shell email={me.email} isAdmin={me.is_admin}>{children(me)}</Shell>;
}
