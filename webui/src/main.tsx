import './polyfills';
import { createRoot } from 'react-dom/client';

import './index.css';
import { isDemoMode } from './utils/connectionConfig';
import { setupLogging } from './utils/logging';
import { isTauriEnvironment } from './utils/tauri';
import { initializeSameOriginServer } from './stores/servers';

// Initialize logging as early as possible
setupLogging()
  .then(() => {
    console.info('Logging setup complete');
  })
  .catch((err) => {
    console.error('Failed to setup logging:', err);
  });

// Decide the default before mounting clients or the setup wizard. In particular,
// do not briefly probe the viewer's loopback server when this page serves an API.
async function mountApp() {
  // A sign-in link pasted into a tab that is already open only changes the fragment,
  // and the browser doesn't load the page again for that. The token is read at startup.
  window.addEventListener('hashchange', () => {
    if (new URLSearchParams(window.location.hash.slice(1)).has('userToken')) {
      window.location.reload();
    }
  });

  if (!isTauriEnvironment() && !isDemoMode()) {
    await initializeSameOriginServer();
  }
  // ApiContext consumes #userToken at module initialization. Load it only
  // after discovery so the token applies to this origin, not the old preset.
  const { default: App } = await import('./App.tsx');
  createRoot(document.getElementById('root')!).render(<App />);
}

void mountApp();
