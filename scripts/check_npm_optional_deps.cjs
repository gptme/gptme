#!/usr/bin/env node
// Exit 1 if `npm ci` left out a platform package the lockfile says this machine needs.
//
// npm treats a failed download of an optional dependency as a warning and still
// exits 0. Native binaries (lightningcss, rolldown, swc, oxc ...) ship as optional
// per-platform packages, so a registry blip during `npm ci` leaves a node_modules
// that only fails later, at `npm run build`: "Cannot find module
// '../lightningcss.linux-x64-gnu.node'". In a Docker build the incomplete
// `npm ci` layer is then cached, so rebuilding fails the same way.
//
// Usage: node check_npm_optional_deps.cjs [DIR]   (DIR holds package-lock.json)

const fs = require("fs");
const path = require("path");

const dir = path.resolve(process.argv[2] || ".");
const lock = JSON.parse(fs.readFileSync(path.join(dir, "package-lock.json"), "utf8"));
const libc =
  process.platform === "linux"
    ? process.report.getReport().header.glibcVersionRuntime
      ? "glibc"
      : "musl"
    : null;

// npm's os/cpu/libc rule (npm-install-checks): reject any "!value" entry equal to
// ours; otherwise accept if a plain entry equals ours, or if every entry is negated.
function listAllows(value, list) {
  if (typeof list === "string") list = [list];
  if (list.length === 1 && list[0] === "any") return true;
  let negated = 0;
  let match = false;
  for (const entry of list) {
    if (entry.startsWith("!")) {
      negated++;
      if (entry.slice(1) === value) return false;
    } else {
      match = match || entry === value;
    }
  }
  return match || negated === list.length;
}

// Only packages npm would install here: platform-specific (os or cpu set),
// matching this os/cpu and, when known, this libc. Lockfiles often omit `libc`;
// then fall back to the package name so a -musl build is not expected on glibc.
function wanted(name, meta) {
  // npm writes devOptional when a package is both optional and in the dev tree.
  const optional = meta.optional || meta.devOptional;
  if (!optional || (!meta.os && !meta.cpu)) return false;
  if (meta.os && !listAllows(process.platform, meta.os)) return false;
  if (meta.cpu && !listAllows(process.arch, meta.cpu)) return false;
  // npm refuses any libc entry outside linux, also a negated one.
  if (meta.libc) return libc !== null && listAllows(libc, meta.libc);
  if (libc === "glibc" && /musl/.test(name)) return false;
  if (libc === "musl" && /gnu|glibc/.test(name)) return false;
  return true;
}

const missing = Object.entries(lock.packages || {})
  .filter(([key, meta]) => key.startsWith("node_modules/") && wanted(key, meta))
  .filter(([key]) => !fs.existsSync(path.join(dir, key, "package.json")))
  .map(([key]) => key);

if (missing.length) {
  console.error(`npm ci left out ${missing.length} platform package(s):`);
  for (const key of missing) console.error(`  ${key}`);
  process.exit(1);
}
