import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

/**
 * Catches render/lifecycle crashes (e.g. a failed GPU context or shader compile
 * escaping the engine's own fallback chain) so the whole bench doesn't go blank.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Spectral Bench crashed:', error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;

    return (
      <div className="flex h-screen w-screen items-center justify-center bg-[#07090d] p-6 text-[#e5e9f0]">
        <div className="w-full max-w-xl rounded-xl border border-[#232a36] bg-[#0d1117] p-6">
          <div className="mb-2 text-lg font-semibold">The bench hit a snag</div>
          <p className="mb-4 text-sm text-[#9aa5b5]">
            Something crashed while rendering. Your scene URL is preserved in the address bar, so nothing is lost.
          </p>
          <pre className="mb-5 max-h-40 overflow-auto rounded-lg bg-[#07090d] p-3 font-mono text-xs text-[#ff8a8a]">
            {this.state.error.message}
          </pre>
          <div className="flex gap-3">
            <button
              className="rounded-lg border border-[#232a36] px-4 py-2 text-sm hover:bg-[#161c26]"
              onClick={() => this.setState({ error: null })}
            >
              Try again
            </button>
            <button
              className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500"
              onClick={() => window.location.reload()}
            >
              Reload
            </button>
          </div>
        </div>
      </div>
    );
  }
}
