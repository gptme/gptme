// Word lists mirror gptme/util/generate_name.py; tests/test_util_generate_name.py
// fails when they differ.
const ACTIONS =
  'running jumping walking skipping hopping flying swimming crawling sneaking sprinting climbing dancing singing laughing'.split(
    ' '
  );
const ADJECTIVES =
  'funny happy sad angry silly crazy sneaky sleepy hungry red blue green pink purple yellow orange'.split(
    ' '
  );
const NOUNS =
  'cat dog rat mouse fish elephant dinosaur bird pelican dragon unicorn mermaid monster alien robot whale shark walrus octopus squid jellyfish starfish penguin seal'.split(
    ' '
  );

/**
 * IDs the server has listed, plus those generated here. Reserve locally too,
 * while the UUID suffix makes independent clients' word choices safe to repeat.
 */
const seenIds = new Set<string>();

export function rememberConversationIds(ids: Iterable<string>): void {
  for (const id of ids) seenIds.add(id);
}

const pick = (words: string[]): string => words[Math.floor(Math.random() * words.length)];

/** CLI-style words and UTC date, with a UUID to avoid cross-client collisions. */
export function generateConversationId(): string {
  const date = new Date().toISOString().slice(0, 10);
  // A tab's listing cannot know about IDs just created by other clients. Keep
  // navigation immediate without depending on the small word namespace alone.
  const base = `${date}-${pick(ACTIONS)}-${pick(ADJECTIVES)}-${pick(NOUNS)}-${crypto.randomUUID().replace(/-/g, '')}`;
  let id = base;
  for (let n = 2; seenIds.has(id); n++) id = `${base}-${n}`;
  seenIds.add(id);
  return id;
}

/**
 * Name to show for a conversation that has none:
 * `2026-12-19-dancing-blue-walrus` becomes `Dancing Blue Walrus`.
 * Other IDs are unchanged. Same rule as `display_name_from_id` on the server.
 */
export function displayNameFromId(id: string): string {
  const match = id.match(
    /^\d{4}-\d{2}-\d{2}-([a-z]+)-([a-z]+)-([a-z]+)(?:-[a-f0-9]{32})?(?:-(\d+))?$/
  );
  if (!match) return id;
  const [, action, adjective, noun, suffix] = match;
  if (!ACTIONS.includes(action) || !ADJECTIVES.includes(adjective) || !NOUNS.includes(noun)) {
    return id;
  }
  return [action, adjective, noun]
    .map((word) => word[0].toUpperCase() + word.slice(1))
    .concat(suffix ?? [])
    .join(' ');
}
