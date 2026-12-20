import { Link } from "@tanstack/react-router";
import { Moon, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { dataSource, useConnectionError, useRuns } from "@/data";
import { cn } from "@/lib/utils";

export function AppHeader() {
  const [dark, setDark] = useState(() => localStorage.getItem("mc-theme") !== "light");
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("mc-theme", dark ? "dark" : "light");
  }, [dark]);
  const active = useRuns().some((r) => r.status === "RUNNING" || r.status === "MERGING");
  const offline = useConnectionError();
  // Where the data comes from, nothing more: no stored data says how many workers are up.
  const label = dataSource === "api" ? (import.meta.env.VITE_PIPELINE_LABEL ?? "local API") : "simulated";
  const nav = "rounded-sm px-2.5 py-1 text-[13px] text-muted-foreground transition-colors hover:text-foreground";
  return (
    <header className="sticky top-0 z-30 border-b border-border bg-background/85 backdrop-blur">
      <div className="mx-auto flex h-12 max-w-[1440px] items-center gap-6 px-6">
        <Link to="/" className="flex items-center gap-2 font-mono text-[13px] font-semibold tracking-tight">
          <span className="grid size-5 place-items-center rounded-sm bg-primary text-[10px] text-primary-foreground">mc</span>
          mc-risk pipeline
        </Link>
        <nav className="flex items-center gap-1">
          <Link to="/" className={nav} activeProps={{ className: "text-foreground bg-muted" }} activeOptions={{ exact: true, includeSearch: false }}>Runs</Link>
          <Link to="/backtest" className={nav} activeProps={{ className: "text-foreground bg-muted" }}>Backtest</Link>
        </nav>
        <div className="ml-auto flex items-center gap-3">
          <span
            title={offline ?? (dataSource === "api" ? "live from the pipeline's GraphQL API" : "a pipeline simulated in the browser")}
            className={cn("inline-flex items-center gap-2 rounded-full border border-border px-2.5 py-0.5 font-mono text-[11px] text-muted-foreground", offline && "border-state-dead/50 text-state-dead")}
          >
            <span className={cn("size-1.5 rounded-full bg-state-done", active && "bg-state-running animate-pulse", offline && "bg-state-dead")} />
            {offline ? "api offline" : label}
          </span>
          <button
            aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
            onClick={() => setDark((d) => !d)}
            className="grid size-7 place-items-center rounded-sm text-muted-foreground hover:bg-muted hover:text-foreground"
          >
            {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
          </button>
        </div>
      </div>
    </header>
  );
}
