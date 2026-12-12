import { Check, Copy, Plus, X, Zap } from "lucide-react";
import { useState } from "react";
import { submitCommand, submitRun, type ChaosMode, type JobName } from "@/data";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";

const MODES: { value: ChaosMode; label: string; hint: string }[] = [
  { value: "crash", label: "crash", hint: "worker dies; shard returns after the 10 s lease" },
  { value: "error", label: "error", hint: "fails once, retried at once" },
  { value: "always", label: "always", hint: "fails every time; shard goes dead, run fails" },
];

export function NewRunDialog() {
  const [open, setOpen] = useState(false);
  const [job, setJob] = useState<JobName>("ten-assets");
  const [shards, setShards] = useState(16);
  const [chaos, setChaos] = useState<{ shard: number; mode: ChaosMode }[]>([]);

  const used = new Set(chaos.map((c) => c.shard));
  const addRow = () => {
    for (let i = 0; i < shards; i++) if (!used.has(i)) return setChaos([...chaos, { shard: i, mode: "crash" }]);
  };
  const chaosMap: Record<string, ChaosMode> = {};
  for (const c of chaos) if (c.shard < shards) chaosMap[String(c.shard)] = c.mode;
  const input = { job, shards, chaos: chaosMap };
  const command = submitCommand(input);
  const [copied, setCopied] = useState(false);

  const submit = async () => {
    if (!submitRun) return;
    await submitRun(input);
    setOpen(false);
    setChaos([]);
  };
  const copy = () => {
    void navigator.clipboard?.writeText(command);
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  };

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="sm" className="h-8 gap-1.5"><Plus className="size-4" />New run</Button>
      </DialogTrigger>
      <DialogContent className="sm:max-w-[480px]">
        <DialogHeader>
          <DialogTitle className="font-mono text-base">New run</DialogTitle>
          <DialogDescription>
            {submitRun
              ? "Shards are queued and picked up by 4 simulated workers."
              : "Run this from pipeline/; the run appears here as soon as it is queued."}
          </DialogDescription>
        </DialogHeader>
        <div className="grid gap-5 py-1">
          <div className="grid gap-2">
            <Label htmlFor="job">Job</Label>
            <Select value={job} onValueChange={(v) => setJob(v as JobName)}>
              <SelectTrigger id="job" className="font-mono"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="ten-assets" className="font-mono">ten-assets · 20M paths</SelectItem>
                <SelectItem value="option-book" className="font-mono">option-book · 5M paths, importance sampled</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="grid gap-3">
            <div className="flex items-center justify-between">
              <Label>Shards</Label>
              <span className="font-mono text-sm">{shards}</span>
            </div>
            <Slider aria-label="Shard count" min={4} max={64} step={1} value={[shards]} onValueChange={(v) => setShards(v[0] ?? 4)} />
          </div>
          <div className="grid gap-2">
            <div className="flex items-center justify-between">
              <Label className="flex items-center gap-1.5"><Zap className="size-3.5 text-state-retried" />Chaos</Label>
              <Button type="button" variant="ghost" size="sm" className="h-7 text-xs" onClick={addRow} disabled={chaos.length >= shards}>
                <Plus className="size-3.5" />Add failure
              </Button>
            </div>
            {chaos.length === 0 && <p className="text-xs text-muted-foreground">No injected failures.</p>}
            {chaos.map((c, i) => (
              <div key={i} className="grid grid-cols-[96px_110px_minmax(0,1fr)_auto] items-center gap-2">
                <Select value={String(c.shard)} onValueChange={(v) => setChaos(chaos.map((x, j) => (j === i ? { ...x, shard: Number(v) } : x)))}>
                  <SelectTrigger aria-label="Shard" className="h-8 font-mono text-xs"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    {Array.from({ length: shards }, (_, s) => s).filter((s) => s === c.shard || !used.has(s)).map((s) => (
                      <SelectItem key={s} value={String(s)} className="font-mono text-xs">shard {s}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Select value={c.mode} onValueChange={(v) => setChaos(chaos.map((x, j) => (j === i ? { ...x, mode: v as ChaosMode } : x)))}>
                  <SelectTrigger aria-label="Failure mode" className="h-8 font-mono text-xs"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    {MODES.map((m) => <SelectItem key={m.value} value={m.value} className="font-mono text-xs">{m.label}</SelectItem>)}
                  </SelectContent>
                </Select>
                <span className="truncate text-[11px] text-muted-foreground">{MODES.find((m) => m.value === c.mode)?.hint}</span>
                <button aria-label="Remove failure" className="text-muted-foreground hover:text-foreground" onClick={() => setChaos(chaos.filter((_, j) => j !== i))}>
                  <X className="size-4" />
                </button>
              </div>
            ))}
          </div>
        </div>
        {!submitRun && (
          <pre data-testid="submit-command" className="overflow-x-auto whitespace-pre-wrap break-all rounded-sm border border-border bg-muted/40 p-3 font-mono text-[11.5px]">{command}</pre>
        )}
        <DialogFooter>
          <Button variant="ghost" onClick={() => setOpen(false)}>{submitRun ? "Cancel" : "Close"}</Button>
          {submitRun ? (
            <Button onClick={submit}>Submit run</Button>
          ) : (
            <Button onClick={copy} className="gap-1.5">
              {copied ? <Check className="size-4" /> : <Copy className="size-4" />}Copy command
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
