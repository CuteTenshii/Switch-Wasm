# Switch WASM

Switch WASM is a Nintendo Switch emulator for browsers. The shipped product is
the TypeScript frontend plus the Rust core compiled to `wasm32-unknown-unknown`.

## Target

- Browser WebAssembly is the only product target. Do not turn this into a native
  emulator, desktop application, or native-first library.
- Web APIs are part of the architecture: WebGPU, Web Workers, IndexedDB,
  `SharedArrayBuffer`, browser input, and browser audio. The constraints they
  bring are under [Browser invariants](#browser-invariants).
- Native Rust examples and tests are diagnostic harnesses. They provide
  reference output, traces and work counts, but native behavior alone does not
  prove that a change works in the product. Browser-facing changes need a
  WebAssembly build or an actual browser run, not just host tests.

## Repository map

- `crates/core`: the emulator: CPU interpreter, JIT runtime, kernel, services,
  GPU engines and the software renderer.
- `crates/arm`: ARM encoding helpers and disassemblers, no emulator state.
- `crates/jit`: A64 and A32 block translation and the wasm emitter.
- `crates/formats`: NSP, XCI, NCA, RomFS, tickets and keys.
- `crates/shader`: Maxwell shader decoding, interpreter and WGSL translation.
- `crates/gpu`: the `wgpu` renderer; the software renderer is its reference.
- `crates/h264`, `crates/vp9`, `crates/opus`: video and audio decoding.
- `crates/wasm`: browser bindings.
- `crates/relay`, `crates/relay-proto`: native network relay and its frames.
- `web/main`, `web/worker`, `web/shared`: page, worker, and code both use.
- `tools`: browser harnesses, trace summaries and reference generators.
- `docs`: subsystem notes; read the relevant one before changing a subsystem.
- `docs/progress.md`: history and lessons; `TODO.md`: planned work.

`web` is source and `dist` is generated. Files in `web/public` are copied as-is;
other assets must be imported so Vite can hash and rewrite their URLs.

## Commands

```sh
bun install            # frontend dependencies and the lefthook git hooks
make debug             # the core in cargo's dev profile, for `bun run dev`
make release           # the core in cargo's release profile, with fat LTO
make assets            # the release core, then the Vite site in dist
bun run dev            # serve the source on port 8000, after `make debug`
bun run preview        # serve dist
```

Use the narrowest relevant check while iterating, then run checks proportional
to the changed surface.

### Builds

- `make debug` and `make release` build `switch-wasm` with its WebGPU backend
  and run `wasm-bindgen`, whose installed CLI version must match `Cargo.lock`.
- There are two cargo profiles, `dev` and `release`. Host examples that run a
  title use `--release`.
- Both wasm builds use the nightly the `Makefile` names (`NIGHTLY`), with
  `rust-src`; see `docs/tooling.md`. Host builds, tests and clippy stay on
  stable. The `Makefile` prints the `rustup` command when that nightly is
  missing.
- `ring`, under `rustls`, compiles C for wasm32, so the build needs a `clang`
  that targets it. Linux needs nothing more; macOS needs Homebrew LLVM, set up
  as `docs/tooling.md` describes.

### Checks

- The hooks in `lefthook.yml` run the checks, each only when files it covers
  changed. Before a commit: CI's rustfmt and clippy checks, the TypeScript
  typecheck, Oxlint and Stylelint. Before a push: the host tests, the unit
  tests and the page tests. A failing lint prints the command that fixes it.
- The unit tests in `tests/unit` cover the `web` modules that need no page.
- The page tests in `tests/e2e` run against the dev server, so they need
  `make debug` first, and `bunx playwright install chromium` once per machine.
  CI runs them against `dist`.
- `node tools/jit_wasm_check.mjs`, after `make debug`, checks that the browser
  build runs the blocks it emits, against the interpreter. Host tests cannot:
  emitted code uses wasm32 offsets, and only a browser compiles it.

## Running titles

- `node tools/browser_boot.mjs <container>` boots a container in the built site
  in Playwright's browser (`bunx playwright install chromium`, once per
  machine) and saves what the page and its worker said. It serves `dist`, so
  run `make assets` first. Flags are in `docs/tooling.md`.
- Reproduce with the browser tools before the native ones:
  `tools/browser_boot.mjs` runs the JIT, and `--script` (`press`, `pressuntil`,
  `shot`) gets through menus and prompts. Native examples have no JIT host and
  interpret every instruction, so they take seconds a frame and hours to reach
  a scene past a title's menus. Use them only for what the browser run cannot
  answer, such as `--only`, a `--software` comparison or a trace.
- Fix the GPU fallbacks a browser run reports: the Rendering section
  `browser_boot.mjs` saves lists each reason with its count, so get that list
  first. Native `screenshot` runs use native wgpu, not WebGPU: use them to
  narrow down a reported fallback, not to find which ones exist.
- Before reproducing a fault or fallback, find out how the title gets there: a
  menu, prompt or scene may wait for input (`--press`, `--draw-from-frame`).
  Check the screenshots as the run goes; a blind run to a large frame count
  waits for input that never comes.

## Browser invariants

- Keep `base: './'` in `vite.config.ts`; deployment lives below a host path.
- Keep the worker a module on both sides: the `Worker` constructor and Vite's
  worker output must agree.
- Keep cross-origin isolation headers in development, preview, and deployment.
  `SharedArrayBuffer` depends on them.
- Host file reads are synchronous because guest execution requests ranges from
  inside a run slice. They belong in the worker through `FileReaderSync`.
- Workers cannot block on browser promises, so browser GPU work must not
  synchronously wait for them. Unsupported GPU behavior falls back to the
  software renderer.
- Stop must invalidate the main-thread session before the worker frees the
  handle, and an aborted run slice must not call into a freed session.
- Container offsets remain `u64` end to end. `usize` is 32 bits on wasm32, so a
  cast to it truncates them.
- Never load an entire NSP, XCI, NCA, or RomFS into WebAssembly memory, which
  has a 4 GiB address space on wasm32. Preserve the `ByteSource` range-reading
  stack and the shared chunk cache.
- Do not retain typed-array views across operations that can grow WebAssembly
  memory: growth detaches them. Free staging buffers after use.
- Anything users need to see must use the emulator diagnostic channel. Native
  stderr is unavailable on `wasm32-unknown-unknown`.
- Crate code never reads environment variables, tests included: it runs on
  `wasm32-unknown-unknown`, which has none. The exceptions run natively:
  `examples/`, which pass the value in as an argument, and `crates/relay`, a
  native console app.

## Change discipline

- Preserve the zero-dependency policy of `switch-core` unless the user
  explicitly approves a change to it. JSON for the page is written with
  `switch_core::json`; do not add serde for the bindings.
- Keep service implementations in their existing domain modules and update
  `docs/services.md` when service coverage changes.
- For AArch64 work, verify encodings against the existing differential tools or
  an assembler rather than hand-deriving expected values. The interpreter is
  the JIT correctness reference.
- Check renderer changes against byte-identical reference output where the
  harness supports it.
- Do not optimize from host timing alone. Browser performance claims require
  the `make release` WebAssembly artifact running in a headed browser
  (`tools/browser_boot.mjs`, `tools/profile_ingame.mjs`); native examples are
  for diagnosis and work counts.
- Keep generated output, game images, keys, firmware, and other copyrighted or
  secret material out of the repository.
- Do not edit unrelated user changes. `dist` and Cargo target output are build
  products, not source patches.
