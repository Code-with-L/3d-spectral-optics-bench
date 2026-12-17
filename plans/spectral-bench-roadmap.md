# Blueprint: Spectral Bench Roadmap

**Objective:** Close the remaining engineering gaps in Spectral Bench (test depth, product features, developer experience, accessibility) and set the project's near-term direction.

**Repo:** `Code-with-L/3d-spectral-optics-bench` · **Default branch:** `main` · **Mode:** branch/PR/CI (git + `gh` authenticated) · **Live:** https://code-with-l.github.io/3d-spectral-optics-bench/

**Revision:** v2 — after adversarial review (findings M1–M12, m13–m19 addressed).

---

## Current State

Shipped: WebGPU / WebGL2 / CPU engines with automatic fallback (`src/gpu/createEngine.ts`), spectral photon transport with validated physics (`src/physics/validation.test.ts`, 10 suites), UI (TopBar, Viewport, ScenePanel, PartInspector, ScreenInspector, ValidationPanel, MethodModal), URL-hash scene sharing (`src/physics/serialize.ts` → `encodeSceneToHash` / `decodeSceneFromHash`), PNG/CSV detector export (`ScreenInspector.tsx`), MIT license, CI (`npx tsc --noEmit` → `npx vitest run` → `npm run build`), GitHub Pages deploy.

Gaps: one test file only; no scene JSON file import/export; no viewport screenshot; no lint/format config; no coverage gate; no e2e/parity/a11y automation; thin contributor docs.

## Invariants (verified after EVERY step)

```bash
npm run typecheck   # tsc --noEmit, strict
npm test            # vitest run
npm run build       # production build
```

Plus each step's own verification. A step is done only when all pass and its PR's CI is green.

## Execution Rules

- **Dependency wave rule:** steps that edit `package.json` / `package-lock.json` are never run in parallel with each other (they each own a wave).
- **Step 1 lands first, alone.** It reformats the whole repo (`prettier --write`), so any src-touching step must be branched after it.
- One step = one PR = one concern. Squash merge. Branch name `step-N-slug`.
- Executors read the **Mutations** log at the bottom before starting.

## Dependency Graph

```
Step 1 (tooling baseline)
   └──► Step 2 (serialization contract)  ──► Step 3 (scene JSON)
   └──► Step 4 (e2e smoke)
          ├──► Step 5 (parity e2e)
          ├──► Step 6 (screenshot: CPU+WebGL2)
          │      └──► Step 7 (screenshot: WebGPU)
          └──► Step 8 (a11y tooling + modal semantics)
                 ├──► Step 9 (contrast remediation)
                 └──► Step 10 (contributor docs)
```

## Step Index

| # | PR | Tier | Depends on | Parallel with |
|---|----|------|-----------|----------------|
| 1 | Tooling baseline (lint, format, coverage) | default | — | none (lands first) |
| 2 | Serialization contract hardening + tests | default | 1 | 4 |
| 3 | Scene JSON import/export | strongest | 2 | 5, 6, 8 |
| 4 | Playwright e2e smoke suite | strong | 1 | 2 |
| 5 | GPU-vs-CPU parity e2e | strong | 4 | 3, 6, 8 |
| 6 | Screenshot capture (CPU + WebGL2 + UI) | strongest | 4 | 3, 5, 8 |
| 7 | Screenshot capture (WebGPU readback) | strongest | 6 | 9, 10 |
| 8 | A11y tooling + MethodModal dialog semantics | strong | 4 | 3, 5, 6 |
| 9 | Contrast remediation guided by axe | default | 8 | 7, 10 |
| 10 | Contributor docs & architecture map | default | 6, 7, 8 | 9 |

---

## Step 1: Tooling baseline (lint, format, coverage)

**Branch:** `step-1-tooling` · **Tier:** default · **Depends on:** none

**Context brief:** The repo has strict TypeScript but no linter, formatter, or coverage provider. `src/` is ~9.4k lines of ts/tsx/css across `src/physics`, `src/gpu`, `src/components`. CI (`.github/workflows/ci.yml`) runs `npm ci` → `npx tsc --noEmit` → `npx vitest run` → `npm run build`. `package.json` scripts: `dev`, `build`, `preview`, `test`, `typecheck`.

**Tasks:**
1. ESLint 9 flat config (`eslint.config.js`): `typescript-eslint`, `eslint-plugin-react-hooks`, `react-refresh`; ignore `dist/`, `node_modules/`, `plans/`, `coverage/`.
2. Prettier (`.prettierrc`, `.prettierignore`): single quotes, semicolons, 120 print width; ignore `plans/`, `dist/`, `coverage/`, `package-lock.json`. Format the whole repo in one dedicated commit ("style: prettier baseline") separate from the config commit.
3. `@vitest/coverage-v8` + `vitest.config.ts` with `test.exclude: ['e2e/**', 'node_modules/**']` (future-proofs Step 4) and coverage scoped to `src/physics/**` only. Measure first (`npx vitest run --coverage`), then set thresholds to `floor(measured) − 2` per metric so the gate is green on arrival but catches regressions.
4. Scripts: `lint`, `format`, `format:check`, `test:coverage`. Add `coverage/` and `test-results/` to `.gitignore`.
5. CI: after typecheck add `npm run lint`, `npm run format:check`, and replace `npx vitest run` with `npm run test:coverage`; upload `coverage/` as artifact.

**Verification:** `npm run lint` clean · `npm run format:check` clean · `npm run test:coverage` passes · invariants pass · CI green on PR.

**Exit criteria:** no file-level `eslint-disable`; thresholds recorded in the PR description with the measured baseline; CI enforces lint + format + coverage.

**Rollback:** revert PR. The format commit is isolated from the config commit for easy partial revert.

---

## Step 2: Serialization contract hardening + edge-case tests

**Branch:** `step-2-serialization` · **Tier:** default · **Depends on:** 1 · **Parallel with:** 4

**Context brief:** `src/physics/serialize.ts` exposes `encodeSceneToHash(scene)` and `decodeSceneFromHash(hash)`. Current behavior is inconsistent: unparseable payloads return `null`, but a parseable envelope with an unknown part kind or empty parts falls back to a preset scene (serialize.ts:73–95). `src/physics/presets.ts` exports `PRESETS`, `loadPresetState`, `createPart`, `clonePart`, `cloneCamera`, `nextPartId`, `createDefaultSettings`, `PART_CATEGORIES`, `partDefaultName`. `nextPartId` uses a module-global counter starting at 100 (presets.ts:10–14), which can collide with ids decoded from another session (e.g. `p-2t`). One round-trip test exists in `validation.test.ts`.

**Tasks:**
1. Define ONE contract in a doc comment and enforce it: `decodeSceneFromHash` returns `null` for any invalid payload (bad base64/JSON, wrong version, unknown part kind, non-finite numbers); a payload that is structurally valid but has dropped parts returns the scene if ≥1 part survived, else `null`. Remove the silent preset fallback (the caller `loadInitialScene` in App.tsx already falls back to the default preset on `null`).
2. Make id generation collision-proof: `nextPartId` must skip ids already present in the target scene (pass existing ids or scan), with a test reproducing the `p-2t` collision.
3. New `src/physics/serialize.test.ts`: every preset round-trips (compare modulo regenerated ids); malformed inputs (`#garbage`, truncated base64/JSON, wrong version, unknown kind, NaN/Infinity fields, out-of-range values) return `null` and never throw; URL-unsafe characters survive; maximal-part scene round-trips.
4. Deterministic fuzz using the repo's `PcgRng` (seeded, e.g. 200 random strings): assert only "does not throw and returns `null` or a structurally valid SceneState".
5. Preset integrity test: every preset has a source, ≥1 receiver, unique part ids.

**Verification:** `npm run test:coverage` passes · invariants pass · the fuzz test is seeded (no `Math.random`).

**Exit criteria:** contract documented and enforced; collision test red before the fix, green after; decode never throws on fuzzed strings.

**Rollback:** revert PR. Note: this step intentionally changes decode semantics; the exit criterion above is the reason.

---

## Step 3: Scene JSON import/export

**Branch:** `step-3-scene-json` · **Tier:** strongest · **Depends on:** 2 · **Parallel with:** 5, 6, 8

**Context brief:** Scenes are shared only via URL hash. `ScreenInspector.tsx` establishes the file-download pattern (`a.href = cvs.toDataURL(...)`, `a.download`, CSV variant ~line 195). `App.tsx` owns `scene` state and an undo stack of `OpticalPart[][]` snapshots (`pushUndo`, App.tsx:61–74) — it does NOT snapshot camera/settings/presetId. `TopBar.tsx` has a Share button (`onShare` copies the URL; its label is `hidden xl:inline`) and no overflow menu. `ScenePanel.tsx` already owns settings.

**Tasks:**
1. `serialize.ts`: `encodeSceneToJson(scene): string` and `decodeSceneFromJson(text): SceneState | null`, sharing the same validator as the hash decoder (refactor to one function; no duplication). Envelope `{ version: 1, scene }` for future migrations.
2. Extend the undo stack to hold full `SceneState` snapshots (not just parts) so import is fully undoable; existing part-level pushes wrap into the same shape. Update existing undo/redo call sites and keep behavior identical for part edits (all existing tests stay green).
3. UI in `ScenePanel` (not TopBar): "Export scene" / "Import scene" with the existing button styles; file input for import; invalid file → non-blocking inline error, current scene untouched; valid file → replaces scene and is undoable with Ctrl+Z.
4. Tests in a new `src/physics/serializeJson.test.ts` (do not edit Step 2's file): JSON round-trip; malformed documents (bad JSON, wrong version, unknown kind, missing fields); cross-preset import reproduces the scene.

**Verification:** unit tests pass · manual browser round-trip (export → edit → import → state restored → Ctrl+Z restores previous) · invariants pass.

**Exit criteria:** importing a file exported from a different preset reproduces it exactly; Ctrl+Z after import restores parts AND camera AND settings; invalid JSON leaves state untouched.

**Rollback:** revert PR; hash sharing unaffected.

---

## Step 4: Playwright e2e smoke suite

**Branch:** `step-4-e2e` · **Tier:** strong · **Depends on:** 1 · **Parallel with:** 2

**Context brief:** No browser automation exists. `npm run dev` serves on http://localhost:5173. Headless Chromium supports WebGL2 via SwiftShader; WebGPU is unreliable in CI, which is acceptable because `createEngine.ts` falls back. The URL hash carries full scene state, so tests can deep-link exact states. Vitest already excludes `e2e/**` (Step 1). `tsconfig.json` includes only `["src", "vite.config.ts"]`. `Viewport.tsx` catches engine-init failures into an overlay ("Renderer Initialization Failed") without logging a console error (Viewport.tsx:103–107). Share button: `handleShare` swallows clipboard failures (App.tsx:215–222), label hidden below xl. Screen Inspector CSV export no-ops until `readScreenData` resolves (550 ms refresh).

**Tasks:**
1. `npm i -D @playwright/test`; `playwright.config.ts` with `webServer: { command: 'npm run dev', url: 'http://localhost:5173' }`, `baseURL`, explicit `viewport: { width: 1600, height: 900 }` (so the xl Share label exists), `use: { trace: 'on-first-retry' }`.
2. `tsconfig.e2e.json` (or extend the root include) so `playwright.config.ts` and `e2e/*.ts` are typechecked; wire it into `npm run typecheck` (`tsc --noEmit -p tsconfig.e2e.json`).
3. `e2e/smoke.e2e.ts` (Playwright files use the `*.e2e.ts` suffix):
   - boot: title renders, backend badge visible, NO "Renderer Initialization Failed" overlay (guards the vacuous-pass risk), no console errors.
   - each preset selectable via the preset dropdown (loop over `PRESETS` ids imported from source).
   - split-view toggle, pause/resume.
   - undo/redo after editing a numeric field in PartInspector or a RailBar slider (NOT 3D pixel-picking).
   - share: click Share, read `page.url()` hash (do not depend on clipboard), reload that URL, assert the same preset is restored.
   - Screen Inspector: wait for the numeric readout/value to appear, then click PNG and CSV export and assert download events.
4. Script `"e2e": "playwright test"`; separate CI job `e2e` on ubuntu-latest: `npm ci` → `npx playwright install --with-deps chromium` → `npm run e2e`; upload traces/screenshots on failure.
5. Do NOT define a `chromium-webgpu` project here; WebGPU stays a manual check documented in the README (see Step 5).

**Verification:** `npm run e2e` green locally, twice in a row (flakiness check) · CI e2e job green · deleting a selector makes the suite fail (sanity check, not committed).

**Exit criteria:** suite < ~3 min; would catch a boot regression (proven by the overlay assertion plus the sanity check).

**Rollback:** revert PR; `verify` job unaffected.

---

## Step 5: GPU-vs-CPU parity e2e

**Branch:** `step-5-parity` · **Tier:** strong · **Depends on:** 4 · **Parallel with:** 3, 6, 8

**Context brief:** README lists GPU-vs-CPU parity as untested. The Verify tab (`ValidationPanel.tsx`) exposes "Run GPU Check", backed by `runParityCheck` on each engine: it compares prism centroid against the CPU reference and reports a `tested` flag. `CpuEngine.runParityCheck` returns `tested: false` (cpuEngine.ts:403–423) so a CPU fallback shows UNTESTED, not a pass. `WebGl2Engine.create` throws unless `EXT_color_buffer_float` or `EXT_color_buffer_half_float` exists (webgl2Engine.ts:158–161). The backend badge text for the fallback is "WebGL2 Fallback". There is no URL way to force a backend; the preference lives in the Scene tab select (`ScenePanel.tsx:244–253`) and is not serialized. Throughput (`M ev/s`) is separate TopBar telemetry, not part of `runParityCheck`.

**Tasks:**
1. `e2e/parity.e2e.ts`: beforeAll preflight `page.evaluate` for WebGL2 + float color-buffer extension; if missing, `test.skip()` with an annotation (the `tested` flag already prevents vacuous passes).
2. Force the backend through the Scene tab select (choose WebGL2), assert the backend badge reads "WebGL2 Fallback" (guards against silently testing CPU).
3. Open Verify, click "Run GPU Check", wait for the row to leave UNTESTED, assert pass and that the reported centroid deviation is within the app's own tolerance; attach the raw numbers as an annotation on failure.
4. Assert `tested === true` explicitly, so the test fails loudly if the backend quietly fell back to CPU.

**Verification:** parity e2e green in CI · annotate the numbers in output · a temporary local shader perturbation makes it fail with useful numbers (record the evidence in the PR description; not an exit criterion).

**Exit criteria:** a real GPU-path regression would be caught; the test can never pass on the CPU backend.

**Rollback:** revert PR; smoke suite unaffected.

---

## Step 6: Screenshot capture (CPU + WebGL2 + UI)

**Branch:** `step-6-screenshot` · **Tier:** strongest · **Depends on:** 4 · **Parallel with:** 3, 5, 8

**Context brief:** `ScreenInspector` exports detector data but the 3D view cannot be captured. The canvas lives in `Viewport.tsx` (which holds `engineRef`); ray overlay, split labels, gizmo, and readouts are SVG/DOM siblings of the canvas (Viewport.tsx:481–575), so a canvas capture will NOT include them. `RenderEngine` is defined in `src/gpu/engineInterface.ts`. CPU engine draws on a 2D canvas (trivial `toBlob`); WebGL2 needs `canvas.toDataURL()` synchronously after a render in the same task (no `preserveDrawingBuffer`); WebGPU canvas content is not readable after present (handled in Step 7).

**Tasks:**
1. Extend `RenderEngine` with `captureFrame(): Promise<Blob | null>`; CPU → `canvas.toBlob`; WebGL2 → render one frame then `toDataURL()` synchronously; WebGPU → return a "not supported yet" reason (implemented in Step 7).
2. UI: camera icon button as a Viewport overlay (engine lives there; TopBar has no engine prop), following the `ScreenInspector` download pattern. Filename `spectral-bench-<presetId or 'custom'>-<timestamp>.png`. Button disabled while capture is in flight; inline error on failure.
3. `e2e/screenshot.e2e.ts`: click capture, assert the download event, assert the PNG is non-trivial (size > 10 kB) and decodes (check the magic bytes / open via `page.evaluate(createImageBitmap)`).
4. Document explicitly (button tooltip + README) that the capture includes the rendered canvas only, not the SVG overlays.

**Verification:** e2e green on the CPU/WebGL2 backends available in CI · manual check in the browser: PNG opens and matches the viewport's rendered image.

**Exit criteria:** no backend that claims support returns a blank/black image (the e2e PNG check catches this); failure paths graceful.

**Rollback:** revert PR; feature additive.

---

## Step 7: Screenshot capture (WebGPU readback)

**Branch:** `step-7-screenshot-webgpu` · **Tier:** strongest · **Depends on:** 6 · **Parallel with:** 9, 10

**Context brief:** The WebGPU canvas context is configured without `COPY_SRC` usage (webgpuEngine.ts:270–276), so `copyTextureToBuffer` from the canvas texture is impossible. The display pass must render into an offscreen texture with `COPY_SRC`, then `copyTextureToBuffer` (256-byte `bytesPerRow` alignment), `mapAsync` readback, paint into a 2D canvas, `toBlob`. CI has no WebGPU adapter, so verification is manual by necessity.

**Tasks:**
1. Refactor the display pass to accept a target texture (canvas or offscreen); keep the on-screen path byte-identical in behavior.
2. Implement `captureFrame()` for `WebGpuEngine` using the offscreen readback path; handle `bytesPerRow` padding and `bgra8unorm` channel order.
3. Manual verification protocol in the PR description: screenshots from Chrome on a WebGPU-capable machine, compared side-by-side with the viewport.
4. Keep the CPU/WebGL2 e2e from Step 6 untouched (it must stay green).

**Verification:** manual protocol executed and evidenced in the PR · invariants pass · Step 6 e2e still green.

**Exit criteria:** WebGPU capture returns a correct PNG (not black, not channel-swapped) on a real adapter; failure returns `null` + reason gracefully.

**Rollback:** revert PR; Step 6 behavior remains.

---

## Step 8: A11y tooling + MethodModal dialog semantics

**Branch:** `step-8-a11y` · **Tier:** strong · **Depends on:** 4 · **Parallel with:** 3, 5, 6

**Context brief:** `MethodModal.tsx` has no `role="dialog"`, no `aria-modal`, no Escape handler, no focus trap, and its close button is icon-only without `aria-label` (MethodModal.tsx:13–34). `TopBar.tsx` has icon-only buttons, some already labeled. No a11y tooling exists. Note: axe contrast checks against the current dark palette will likely produce serious violations across the UI — those are tracked in Step 9, not here.

**Tasks (implementation, not just verification):**
1. `npm i -D @axe-core/playwright`; `e2e/a11y.e2e.ts` scanning: main view, each dock tab, and the Method modal open.
2. Implement in `MethodModal`: `role="dialog"`, `aria-modal="true"`, `aria-labelledby`, Escape to close, focus trap (Tab cycles inside), focus moves into the dialog on open and returns to the trigger on close.
3. Add missing `aria-label`s to icon-only buttons across the UI.
4. Keyboard test in the same spec: reach the modal by keyboard, close with Escape, focus returns to the trigger; dock tabs reachable and activatable by keyboard.
5. Allowlist policy: axe rule `color-contrast` is temporarily disabled in this spec with an explicit TODO pointing at Step 9.

**Verification:** a11y e2e green · manual keyboard-only walkthrough (open modal, close via Escape, switch tabs) · invariants pass.

**Exit criteria:** zero axe critical/serious violations excluding the documented contrast allowlist; every interactive control reachable by keyboard.

**Rollback:** revert PR.

---

## Step 9: Contrast remediation guided by axe

**Branch:** `step-9-contrast` · **Tier:** default · **Depends on:** 8 · **Parallel with:** 7, 10

**Context brief:** Step 8 left `color-contrast` disabled with a TODO. The palette is dark (`#07090d` background, `text-slate-500`-style muted text) and Tailwind-based (`src/index.css`).

**Tasks:**
1. Re-enable `color-contrast` in `e2e/a11y.e2e.ts`; run it and collect every violation as a worklist in the PR description.
2. Fix the palette: raise muted text lightness and/or backgrounds to meet WCAG 2.2 AA (4.5:1 body, 3:1 large text / UI components), keeping the design language intact (adjust tokens in `src/index.css` rather than one-off classes where possible).
3. Re-run axe until zero contrast violations; if any remain, each one needs a documented exception with justification in the spec.

**Verification:** a11y e2e green with contrast enabled · visual spot-check that the UI still looks intentional (screenshots in the PR) · invariants pass.

**Exit criteria:** zero undocumented contrast violations.

**Rollback:** revert PR; Step 8 state restored.

---

## Step 10: Contributor docs & architecture map

**Branch:** `step-10-docs` · **Tier:** default · **Depends on:** 6, 7, 8 · **Parallel with:** 9

**Context brief:** README carries an excellent design note but there is no CONTRIBUTING, no architecture map, no issue templates. By this point all scripts exist (`lint`, `format:check`, `test:coverage`, `e2e`), so the docs can be accurate.

**Tasks:**
1. `CONTRIBUTING.md`: setup, scripts table (all real scripts), PR expectations (CI green, one concern per PR), how to add a preset / glass / part kind (file checklist derived from the actual code).
2. `docs/ARCHITECTURE.md`: module map (`physics/` pure CPU reference, `gpu/` engines + shaders, `components/` UI), data flow (App state → engines → stats → panels), the single-file build.
3. `.github/ISSUE_TEMPLATE/bug.yml` + `feature.yml`; PR template with a verification checklist.
4. Link both docs from README.

**Verification:** markdown renders on GitHub, links resolve · `npm run format:check` passes on the new files · invariants pass.

**Exit criteria:** a new contributor can go from clone to a merged PR using CONTRIBUTING alone.

**Rollback:** revert PR.

---

## Backlog Beyond the Gaps (not scheduled)

Diffraction effects (Airy patterns at slits), polarization state, cemented doublet interfaces, worker-thread CPU tracing, mobile/responsive layout, PWA/offline, saved-scene library in localStorage, `prefers-reduced-motion` handling for non-essential overlay effects (the rAF loop is the render loop, not a decorative animation), benchmark page comparing photon throughput across devices.

## Mutations

- 2026-12-17: v2 created from adversarial review of v1 (merged Steps 1+2 into the tooling baseline; reordered e2e before parity/screenshot; split screenshot into CPU/WebGL2 and WebGPU; split a11y tooling from contrast remediation; corrected grounding facts; changed Scene JSON UI to ScenePanel; extended undo history to full SceneState).
