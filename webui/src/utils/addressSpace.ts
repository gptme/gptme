// Helpers for scoping browser fetch behavior to local-network servers.
//
// Kept dependency-free (no `import.meta`, no stores) so it can be unit-tested
// in isolation — unlike connectionConfig.ts, which jest cannot import.

// Matches loopback and RFC1918 private (local-network) hostnames.
// `*.localhost` is loopback by definition (RFC 6761). It matters because the
// Windows desktop app serves the UI from http://tauri.localhost: treating that
// origin as public made a not-yet-started local server look like a Private
// Network Access block, which stops auto-connect on the first probe.
const LOOPBACK_ADDRESS_PATTERN = /^((?:[^.]+\.)*localhost|127\..*|(?:\[)?::1(?:\])?)$/i;
const PRIVATE_ADDRESS_PATTERN = /^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)/i;

export function getTargetAddressSpace(url: string): 'loopback' | 'local' | null {
  try {
    const hostname = new URL(url).hostname;
    if (LOOPBACK_ADDRESS_PATTERN.test(hostname)) return 'loopback';
    if (PRIVATE_ADDRESS_PATTERN.test(hostname)) return 'local';
    return null;
  } catch {
    return null;
  }
}

/**
 * True when the URL targets a loopback/private (local-network) address.
 * Used to scope browser behaviors (e.g. Chrome LNA opt-in) to local servers
 * only, so connections to remote/cloud servers (gptme.ai) are unaffected.
 */
export function isLocalUrl(url: string): boolean {
  return getTargetAddressSpace(url) !== null;
}

const acceptedAddressSpaces = new Map<string, boolean>();

// Browsers ignore RequestInit fields they don't know, but throw on enum values
// they don't know. Safari 26.2 has the field without 'loopback', so tagging a
// request there fails it before it is sent (https://webkit.org/b/304164).
function acceptsAddressSpace(targetAddressSpace: string): boolean {
  if (typeof Request === 'undefined') return true;
  let accepted = acceptedAddressSpaces.get(targetAddressSpace);
  if (accepted === undefined) {
    try {
      new Request('http://localhost/', { targetAddressSpace } as RequestInit);
      accepted = true;
    } catch {
      accepted = false;
    }
    acceptedAddressSpaces.set(targetAddressSpace, accepted);
  }
  return accepted;
}

/**
 * Chrome 142+ Local Network Access (LNA) blocks requests from a public origin
 * (e.g. https://chat.gptme.org) to a loopback/local address *before* CORS is
 * evaluated, unless the request opts in with the matching address space.
 *
 * This RequestInit field is not yet in the TS DOM lib types, so it is attached
 * via a cast. It is applied only when the target URL is local, so requests to
 * remote/cloud servers keep the default address-space behavior.
 *
 * See https://developer.chrome.com/blog/local-network-access
 */
export function withLocalAddressSpace(url: string, init: RequestInit = {}): RequestInit {
  const targetAddressSpace = getTargetAddressSpace(url);
  if (!targetAddressSpace || !acceptsAddressSpace(targetAddressSpace)) return init;
  return { ...init, targetAddressSpace } as RequestInit;
}
