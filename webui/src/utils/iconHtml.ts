import {
  Terminal,
  Code,
  FileText,
  FileCode,
  Globe,
  Eye,
  Flag,
  SquareTerminal,
  Brain,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';

/**
 * The icons that are needed as HTML text, while an answer streams in. Drawing
 * them with `react-dom/server` put a second React renderer (200 kB) into the
 * page. The test compares each with what lucide-react draws: after an update of
 * lucide-react that changes an icon, copy the new text from its failure.
 */
const ICONS: [LucideIcon, string, string][] = [
  [Terminal, 'lucide-terminal', '<path d="M12 19h8"></path><path d="m4 17 6-6-6-6"></path>'],
  [Code, 'lucide-code', '<path d="m16 18 6-6-6-6"></path><path d="m8 6-6 6 6 6"></path>'],
  [
    FileText,
    'lucide-file-text',
    '<path d="M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z"></path><path d="M14 2v5a1 1 0 0 0 1 1h5"></path><path d="M10 9H8"></path><path d="M16 13H8"></path><path d="M16 17H8"></path>',
  ],
  [
    FileCode,
    'lucide-file-code',
    '<path d="M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z"></path><path d="M14 2v5a1 1 0 0 0 1 1h5"></path><path d="M10 12.5 8 15l2 2.5"></path><path d="m14 12.5 2 2.5-2 2.5"></path>',
  ],
  [
    Globe,
    'lucide-globe',
    '<circle cx="12" cy="12" r="10"></circle><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"></path><path d="M2 12h20"></path>',
  ],
  [
    Eye,
    'lucide-eye',
    '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"></path><circle cx="12" cy="12" r="3"></circle>',
  ],
  [
    Flag,
    'lucide-flag',
    '<path d="M4 22V4a1 1 0 0 1 .4-.8A6 6 0 0 1 8 2c3 0 5 2 7.333 2q2 0 3.067-.8A1 1 0 0 1 20 4v10a1 1 0 0 1-.4.8A6 6 0 0 1 16 16c-3 0-5-2-8-2a6 6 0 0 0-4 1.528"></path>',
  ],
  [
    SquareTerminal,
    'lucide-square-terminal lucide-terminal-square',
    '<path d="m7 11 2-2-2-2"></path><path d="M11 13h4"></path><rect width="18" height="18" x="3" y="3" rx="2" ry="2"></rect>',
  ],
  [
    Brain,
    'lucide-brain',
    '<path d="M12 18V5"></path><path d="M15 13a4.17 4.17 0 0 1-3-4 4.17 4.17 0 0 1-3 4"></path><path d="M17.707 6.294A3 3 0 1 0 12 5a3 3 0 1 0-5.707 1.294"></path><path d="M17.996 5.125a4 4 0 0 1 2.526 5.77"></path><path d="M18 18a4 4 0 0 0 2-7.465"></path><path d="M19.967 17.482a4 4 0 1 1-7.967.517 4 4 0 1 1-7.967-.517"></path><path d="M6 18a4 4 0 0 1-2-7.465"></path><path d="M6.004 5.125a4 4 0 0 0-2.526 5.77"></path>',
  ],
];

const HTML = new Map(
  ICONS.map(([Icon, name, shape]) => [
    Icon,
    '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" ' +
      'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" ' +
      `class="lucide ${name}" aria-hidden="true">${shape}</svg>`,
  ])
);

/** The icon as HTML, 14 px, or nothing for an icon that is not in the table. */
export function iconHtml(Icon: LucideIcon): string {
  const html = HTML.get(Icon);
  if (!html) console.warn(`iconHtml has no entry for ${Icon.displayName}, so it is not drawn`);
  return html ?? '';
}
