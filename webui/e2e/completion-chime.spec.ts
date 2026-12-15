import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { test, expect, type Page, type Request } from '@playwright/test';

// Completion chime under a real browser autoplay policy.
//
// The Web UI plays the canonical media/chime.wav (shared with the CLI and the
// voice cues rendered by scripts/generate_sounds.py) when a generation
// completes. Unit tests stub the audio module, so they cannot show that:
//   - the browser actually lets the chime start after a completed generation
//     (the AudioContext is created then, long after the user's gesture),
//   - the bytes it plays are the canonical file, not a stale copy,
//   - chimeEnabled=false keeps it silent (no fetch, no AudioContext at all).
//
// Headless Chromium does not enforce the Web Audio autoplay policy (a context
// created before any gesture reports "running", with or without
// --autoplay-policy flags), so this spec cannot show gesture gating. It checks
// that the chime is created, started and rendering after a completed turn.
//
// Server-backed: needs gptme-server with MODEL=mock/echo and auth disabled,
// as in the "dev" pass of webui.yml. Skips without one, like generation.spec.ts.

const CONNECT_TIMEOUT = 15_000;
const NAV_TIMEOUT = 15_000;
const GENERATION_TIMEOUT = 20_000;

const MEDIA_CHIME = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../../media/chime.wav'
);

type StartRecord = {
  state: string;
  duration: number;
  channels: number;
  peak: number;
};

type ChimeProbe = {
  contexts: number;
  starts: StartRecord[];
};

declare global {
  interface Window {
    __chimeProbe: ChimeProbe;
  }
}

// Wrap AudioContext and AudioBufferSourceNode.start before any app code runs,
// recording each context and each buffer that is actually started.
async function installAudioProbe(page: Page, settings: Record<string, unknown>) {
  await page.addInitScript((initialSettings) => {
    window.localStorage.setItem('gptme-settings', JSON.stringify(initialSettings));
    window.__chimeProbe = { contexts: 0, starts: [] };
    const Base = window.AudioContext;
    class ProbedAudioContext extends Base {
      constructor(options?: AudioContextOptions) {
        super(options);
        window.__chimeProbe.contexts += 1;
      }
    }
    window.AudioContext = ProbedAudioContext;
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args: [number?, number?, number?]) {
      const buffer = this.buffer;
      let peak = 0;
      if (buffer) {
        for (let c = 0; c < buffer.numberOfChannels; c++) {
          for (const sample of buffer.getChannelData(c)) peak = Math.max(peak, Math.abs(sample));
        }
      }
      window.__chimeProbe.starts.push({
        state: this.context.state,
        duration: buffer?.duration ?? 0,
        channels: buffer?.numberOfChannels ?? 0,
        peak,
      });
      return start.apply(this, args);
    };
  }, settings);
}

async function checkMockServer(page: Page): Promise<boolean> {
  await page.goto('/');
  const input = page.getByTestId('chat-input');
  await expect(input).toBeVisible({ timeout: 10_000 });
  const enabled = await expect(input)
    .toBeEnabled({ timeout: CONNECT_TIMEOUT })
    .then(() => true)
    .catch(() => false);
  if (!enabled) return false;
  const resp = await page.request.get('http://localhost:5700/api/v2/models').catch(() => null);
  if (!resp?.ok()) return false;
  const data = await resp.json().catch(() => null);
  return typeof data?.default === 'string' && data.default.includes('mock');
}

// Typing and pressing Enter is the user activation the chime later relies on.
async function sendAndWaitForCompletion(page: Page, message: string): Promise<void> {
  const input = page.getByTestId('chat-input');
  await input.fill(message);
  await input.press('Enter');
  await page.waitForURL(/\/chat\//, { timeout: NAV_TIMEOUT });
  await expect(page.getByTestId('message-scroll-viewport')).toBeVisible({ timeout: NAV_TIMEOUT });
  const spinner = page.locator('[data-conversation-pane] .animate-spin').first();
  await expect(spinner)
    .toBeVisible({ timeout: 5_000 })
    .catch(() => null);
  await expect(spinner).toBeHidden({ timeout: GENERATION_TIMEOUT });
}

// The audio fetch of the chime, not the module that exports its URL. Under the
// Vite dev server, `import chimeUrl from '.../chime.wav?url'` loads
// `/@fs/.../chime.wav?import&url` as a script on page load whatever the
// settings say; a production build inlines that URL and has no such request.
function isChimeAudioRequest(request: Request): boolean {
  return request.resourceType() !== 'script' && /chime[^/]*\.(wav|mp3)(\?|$)/.test(request.url());
}

function chimeRequests(page: Page): string[] {
  const urls: string[] = [];
  page.on('request', (request) => {
    if (isChimeAudioRequest(request)) urls.push(request.url());
  });
  return urls;
}

test.describe('Completion chime plays canonical media/chime.wav', () => {
  test('plays the canonical chime once after a completed generation', async ({ page }) => {
    await installAudioProbe(page, { hasCompletedSetup: true });
    const chimeBodies: Buffer[] = [];
    page.on('response', async (response) => {
      if (isChimeAudioRequest(response.request()) && response.ok()) {
        chimeBodies.push(await response.body());
      }
    });
    const connected = await checkMockServer(page);
    test.skip(!connected, 'no live gptme-server with mock/echo');

    await sendAndWaitForCompletion(page, 'chime-check');
    await expect
      .poll(() => page.evaluate(() => window.__chimeProbe.starts.length), { timeout: 5_000 })
      .toBe(1);
    const probe = await page.evaluate(() => window.__chimeProbe);
    const [played] = probe.starts;

    // The context was created after the response arrived and is running.
    expect(played.state).toBe('running');
    // The decoded buffer is the 0.65 s mono chime, unclipped. decodeAudioData
    // resamples to the context rate, so duration, not sample count, is compared.
    expect(played.duration).toBeCloseTo(0.65, 2);
    expect(played.channels).toBe(1);
    expect(played.peak).toBeGreaterThan(0.05);
    expect(played.peak).toBeLessThan(1);

    // The bytes served are the canonical media/chime.wav, not a stale copy.
    expect(chimeBodies.length).toBeGreaterThan(0);
    const sha = (data: Buffer) => createHash('sha256').update(data).digest('hex');
    expect(sha(chimeBodies[0])).toBe(sha(readFileSync(MEDIA_CHIME)));

    // Audio time advances, i.e. the context is rendering, not stalled.
    const advanced = await page.evaluate(async () => {
      const ctx = new AudioContext();
      const before = ctx.currentTime;
      await new Promise((resolve) => setTimeout(resolve, 300));
      const after = ctx.currentTime;
      await ctx.close();
      return after - before;
    });
    expect(advanced).toBeGreaterThan(0.1);
  });

  test('stays silent with chimeEnabled=false', async ({ page }) => {
    await installAudioProbe(page, { hasCompletedSetup: true, chimeEnabled: false });
    const requested = chimeRequests(page);
    const connected = await checkMockServer(page);
    test.skip(!connected, 'no live gptme-server with mock/echo');

    await sendAndWaitForCompletion(page, 'chime-disabled-check');
    // Give a late completion path (the 100 ms fallback timer) time to fire.
    await page.waitForTimeout(1_000);
    const probe = await page.evaluate(() => window.__chimeProbe);
    expect(probe.starts).toEqual([]);
    expect(probe.contexts).toBe(0);
    expect(requested).toEqual([]);
  });
});
