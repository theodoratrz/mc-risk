import { createRootRoute, HeadContent, Link, Outlet, type ErrorComponentProps } from "@tanstack/react-router";
import { AppHeader } from "@/components/mc/AppHeader";

export const Route = createRootRoute({
  head: () => ({ meta: [{ title: "mc-risk pipeline" }] }),
  component: Root,
  notFoundComponent: NotFound,
  errorComponent: Failure,
});

function Root() {
  return (
    <>
      <HeadContent />
      <AppHeader />
      <Outlet />
    </>
  );
}

function NotFound() {
  return (
    <main className="mx-auto max-w-[1440px] px-6 py-16 text-center">
      <p className="font-mono text-sm text-muted-foreground">404: no such page</p>
      <Link to="/" className="mt-3 inline-block text-sm text-primary">Back to runs</Link>
    </main>
  );
}

function Failure({ error, reset }: ErrorComponentProps) {
  return (
    <main className="mx-auto max-w-[1440px] px-6 py-16 text-center">
      <p className="text-sm font-semibold">This page failed to render.</p>
      <pre className="mx-auto mt-3 max-w-xl overflow-x-auto text-left font-mono text-xs text-state-dead">{error instanceof Error ? error.message : String(error)}</pre>
      <button onClick={reset} className="mt-4 text-sm text-primary">Try again</button>
    </main>
  );
}
