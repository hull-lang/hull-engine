# Releasing `@hull-lang/engine`

All changes land on `main` through **Pull Requests with squash merges** after `Build & Test (ubuntu-latest)` CI passes. Direct pushes to `main`, external PRs, and modifications to published `v*` tags are blocked by repository settings and rulesets.

## Versioning Policy

`@hull-lang/engine` is pre-1.0 (`0.x.y`):
- **Minor (`0.X.0`):** new engine subsystems, presets, or intentional pre-1.0 slab/API changes.
- **Patch (`0.X.Y`):** bug fixes, shader/physics fixes, packaging fixes, or doc updates.
- **Prerelease (`0.X.Y-rc.1`):** publishes as a GitHub prerelease and npm `@next` dist-tag (never overwrites `@latest`).

## PR & Commit Conventions (Automatic Release Notes)

GitHub Release notes are generated from merged PRs via [.github/release.yml](../.github/release.yml) and [scripts/build-release-notes.mjs](../scripts/build-release-notes.mjs):

1. Use Conventional Commit prefixes on PR titles (`feat`, `fix`, `perf`, `security`, `docs`, `chore`).
2. Apply one category label before merging (`enhancement`, `performance`, `bug`, `security`, `documentation`, `breaking`, or `release`/`ignore-for-release`).
3. Optional milestone highlights can be added at `docs/releases/vX.Y.Z.md` inside the release PR.

## Deterministic Release Procedure

1. Ensure all feature/fix PRs are merged into `main` and green on CI.
2. Cut a release branch from `origin/main`:
   ```sh
   git fetch origin main
   git checkout -b release/vX.Y.Z origin/main
   ```
3. Bump and verify the version (including local Dawn/Metal WebGPU parity since Ubuntu CI runs without Dawn):
   ```sh
   bun run release:bump X.Y.Z
   bun run release:check X.Y.Z
   HULL_REQUIRE_DAWN=1 bun run test:all
   ```
4. Open a PR titled `chore(release): vX.Y.Z` with label `release`, wait for `Build & Test (ubuntu-latest)` + `CodeQL`, and squash-merge.
5. Tag the merged `main` commit and push the tag:
   ```sh
   git fetch origin main
   git checkout main && git pull --ff-only origin main
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```
6. Watch the release workflow and verify outputs:
   ```sh
   gh run watch --repo hull-lang/hull-engine --exit-status
   gh release view vX.Y.Z --repo hull-lang/hull-engine
   npm view @hull-lang/engine@X.Y.Z version
   ```

## Security & Supply-Chain Invariants

- **Never publish from a developer laptop.** Releases and npm publishes run exclusively in `.github/workflows/release.yml` with Sigstore `--provenance` inside the tag-scoped `npm` environment (`v*` only).
- **Main-only tagging.** `release.yml` fails closed if the tagged commit is not an ancestor of `origin/main`.
- **Tarball hygiene.** CI and `release.yml` reject `file:`/`workspace:` deps, secret/env files, missing `.hull` sources, or missing `dist/types/` declarations.
- **Immutable tags.** Never delete or force-move a published `v*` tag; fix forward with a patch release.
