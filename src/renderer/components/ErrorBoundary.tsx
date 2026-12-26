import { Component, type ErrorInfo, type ReactNode } from 'react'

interface ErrorBoundaryProps {
  children: ReactNode
  /** Shown above the error details, e.g. the screen the crash happened on. */
  label?: string
}

interface ErrorBoundaryState {
  error: Error | null
}

/**
 * Last-resort crash guard. A renderer exception used to white-screen the whole
 * app — during a training run that meant losing the progress UI entirely.
 * This boundary keeps a window alive with a reload action instead.
 *
 * Deliberately dependency-free: an error boundary that imports application
 * code can be taken down by the same crash it guards against.
 */
export default class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    try {
      // The preload forwards window error events to the main-process log, so
      // the crash lands in the log file without new IPC surface here.
      window.dispatchEvent(new ErrorEvent('error', {
        message: `[React error boundary${this.props.label ? ` — ${this.props.label}` : ''}] ${error.message}`,
        error
      }))
      console.error(error, info.componentStack ?? '')
    } catch {
      // Reporting must never mask the error boundary itself.
    }
  }

  render(): ReactNode {
    const { error } = this.state
    if (error == null) {
      return this.props.children
    }

    return (
      <div role="alert" className="error-boundary">
        <h1 className="error-boundary-title">Something went wrong</h1>
        {this.props.label ? <p className="error-boundary-label">{this.props.label}</p> : null}
        <p className="error-boundary-message">
          {error.message || 'An unexpected error occurred.'}
        </p>
        <div className="error-boundary-actions">
          <button type="button" className="btn" onClick={() => window.location.reload()}>
            Reload NAM-BOT
          </button>
        </div>
        <p className="error-boundary-hint">
          Your queue, presets, and settings are saved. If training was running, the trainer
          keeps running; reload to reconnect to it.
        </p>
      </div>
    )
  }
}
