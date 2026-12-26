import { BrainCircuit } from "lucide-react";
export function Brand({ compact = false }: { compact?: boolean }) { return <div className="brand"><span className="brand-mark"><BrainCircuit size={20} /></span>{!compact && <span>interview<span className="brand-ai">ai</span></span>}</div>; }
