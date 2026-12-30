import { execFileSync } from 'child_process';

/**
 * Build the app into `dist` (absolute path) with `env` on top of the current
 * environment, and wait for it.
 *
 * Calls Vite's build() instead of `vite build`: from 8.4 the command refuses to
 * start while another build of the project runs. Tests build in parallel workers,
 * which is safe because each has its own `dist`.
 */
export function buildApp(webui: string, dist: string, env: NodeJS.ProcessEnv) {
  const build = { outDir: dist, emptyOutDir: true };
  const script = `import { build } from 'vite'; await build(${JSON.stringify({ build })});`;
  execFileSync('node', ['--input-type=module', '--eval', script], {
    cwd: webui,
    env: { ...process.env, ...env },
    stdio: ['ignore', 'ignore', 'inherit'],
  });
}
