import React, { useEffect } from 'react';
import { useInspectorStore } from './store/useInspectorStore';
import { ErrorBoundary } from './components/common/ErrorBoundary';
import { GlobalPulseBar } from './components/layout/GlobalPulseBar';
import { LiveXRayView } from './components/live/LiveXRayView';
import { GraphStudioView } from './components/graph/GraphStudioView';
import { TelemetryLabView } from './components/telemetry/TelemetryLabView';
import { MemoryReplayView } from './components/memory/MemoryReplayView';

const VIEW_LABELS = {
  live: 'Live X-Ray',
  graph: 'Graph Studio',
  telemetry: 'STT & Telemetry Lab',
  memory: 'Memory & Replay',
} as const;

export const App: React.FC = () => {
  const activeView = useInspectorStore((s) => s.activeView);
  const connectLive = useInspectorStore((s) => s.connectLive);
  const disconnectLive = useInspectorStore((s) => s.disconnectLive);
  const fetchSessions = useInspectorStore((s) => s.fetchSessions);
  const loadDemoMode = useInspectorStore((s) => s.loadDemoMode);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get('demo') === '1') {
      loadDemoMode();
    } else {
      connectLive();
      fetchSessions();
    }
    return () => {
      disconnectLive();
    };
  }, [connectLive, disconnectLive, fetchSessions, loadDemoMode]);

  return (
    <div className="app-shell">
      <GlobalPulseBar />
      <main className="app-main">
        <ErrorBoundary resetKey={activeView} viewName={VIEW_LABELS[activeView]}>
          {activeView === 'live' && <LiveXRayView />}
          {activeView === 'graph' && <GraphStudioView />}
          {activeView === 'telemetry' && <TelemetryLabView />}
          {activeView === 'memory' && <MemoryReplayView />}
        </ErrorBoundary>
      </main>
    </div>
  );
};

export default App;
