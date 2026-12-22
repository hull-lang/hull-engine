#!/usr/bin/env node
// Single-source-of-truth version checker & bumper for @hull-lang/engine.
// Usage:
//   node scripts/release-version.mjs --check <X.Y.Z>
//   node scripts/release-version.mjs --bump <X.Y.Z>

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SEMVER_RE = /^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$/;
const PKG_PATH = path.join(ROOT, "package.json");

function readPkg() {
  return JSON.parse(fs.readFileSync(PKG_PATH, "utf8"));
}

function checkVersion(expected) {
  const pkg = readPkg();
  const errors = [];
  if (pkg.version !== expected) {
    errors.push(`package.json: version=${pkg.version} !== ${expected}`);
  }
  if (pkg.private === true) {
    errors.push("package.json: private must not be true for publishable package");
  }
  for (const section of ["dependencies", "devDependencies", "peerDependencies"]) {
    const deps = pkg[section];
    if (!deps || typeof deps !== "object") continue;
    for (const [name, spec] of Object.entries(deps)) {
      if (typeof spec === "string" && (spec.startsWith("file:") || spec.startsWith("workspace:"))) {
        errors.push(`package.json: ${section}["${name}"]="${spec}" is not publishable`);
      }
    }
  }
  if (errors.length > 0) {
    console.error(`Version check failed for ${expected}:`);
    for (const err of errors) console.error(`  - ${err}`);
    process.exit(1);
  }
  console.log(`Verified @hull-lang/engine version ${expected} and publishable dependency specs.`);
}

function bumpVersion(next) {
  const pkg = readPkg();
  pkg.version = next;
  fs.writeFileSync(PKG_PATH, `${JSON.stringify(pkg, null, 2)}\n`, "utf8");
  checkVersion(next);
}

const [mode, rawVersion] = process.argv.slice(2);
if ((mode !== "--check" && mode !== "--bump") || !rawVersion) {
  console.error("Usage: node scripts/release-version.mjs <--check|--bump> <X.Y.Z>");
  process.exit(2);
}

const version = rawVersion.startsWith("v") ? rawVersion.slice(1) : rawVersion;
if (!SEMVER_RE.test(version)) {
  console.error(`Invalid semver version: "${rawVersion}" (expected X.Y.Z or X.Y.Z-pre.N)`);
  process.exit(2);
}

if (mode === "--check") checkVersion(version);
else bumpVersion(version);
