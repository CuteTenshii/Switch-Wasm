# Switch WASM

Switch WASM is a Nintendo Switch emulator for browsers. The shipped product is
the TypeScript frontend plus the Rust core compiled to `wasm32-unknown-unknown`.

## Target

- Browser WebAssembly is the only product target. Do not turn this into a native
  emulator, desktop application, or native-first library.
- Web APIs are part of the architecture: WebGPU, Web Workers, IndexedDB,
  `SharedArrayBuffer`, browser input, and browser audio.
- Native Rust examples and tests are diagnostic harnesses. They may exercise the
  core faster or provide reference output, but native behavior alone does not
  prove that a change works in the product.
- Keep browser constraints in view: wasm32 has a 4 GiB address space, workers
  cannot block on browser promises, WebAssembly memory growth detaches cached
  views, and large game containers must be read by range instead of staged in
  memory.

## Repository map

- `crates/core`: emulator core, including the AArch64 interpreter, the JIT's
  block caches and the code that runs blocks, loaders, services, memory, audio,
  and software GPU.
- `crates/arm`: ARM encoding helpers the interpreter and the JIT share: bit
  manipulation, the load/store and system-op classes, register slots and the
  A32 immediates, plus the A64 and A32 disassemblers. No emulator state.
- `crates/jit`: A64 and A32 block translation and the wasm emitter. It reaches
  a `Cpu` only through the `Layout` the core builds (`Cpu::LAYOUT`) and reads
  code through `CodeSource`.
- `crates/formats`: container formats (PFS0/NSP, XCI, NCA, RomFS, tickets,
  keys) read through `ByteSource`; failures are `Err(String)`.
- `crates/shader`: Maxwell shader decoding, the scalar interpreter the software
  renderer runs, and WGSL translation. It reaches guest memory only through
  sources the core passes in.
- `crates/h264`: nvdec H.264 picture setups written back out as the SPS and
  PPS the browser's decoder needs, and the slices of an access unit.
- `crates/gpu`: optional `wgpu` renderer behind the core renderer
  interface. The software renderer is its correctness reference.
- `crates/wasm`: browser bindings over the one global session. Buffers cross the
  boundary through WebAssembly linear memory. JSON for the page is written
  with `switch_core::json`; do not add serde merely for bindings.
- `web/main`: DOM, persistence, controls, display, audio, and worker RPC.
- `web/worker`: module worker, WebAssembly loading, host file ranges, commands,
  and the run loop.
- `web/shared/protocol.ts`: command contract checked by both worker and main
  TypeScript builds.
- `docs`: subsystem details and reproduction notes. Read the relevant document
  before changing GPU, audio, services, decoding, or debugging workflows.
- `docs/progress.md`: implementation history, failures, and lessons that should
  not be rediscovered.
- `TODO.md`: planned work and known gaps.

`web` is source and `dist` is generated. Files in `web/public` are copied as-is;
other assets must be imported so Vite can hash and rewrite their URLs.

## Commands

```sh
bun install                # frontend dependencies and the lefthook pre-commit hook
make debug                 # the core in cargo's dev profile, for `bun run dev`
make release               # the core in cargo's release profile, with fat LTO
make assets                # the release core, then the Vite site in dist
cargo test --workspace     # host tests for every crate
cargo fmt --all            # rewrite Rust files with rustfmt
cargo clippy --workspace --all-targets -- -D warnings  # Rust lints, warnings fail
bun run typecheck          # tsc on the web, worker and test projects
bun run lint               # Oxlint, type-aware, on TypeScript and tools
bun run stylelint          # Stylelint on web/**/*.css
bun run test:unit          # bun test on tests/unit, no wasm build needed
bun run test:e2e           # Playwright page tests against the dev server
```

Use the narrowest relevant check while iterating, then run checks proportional
to the changed surface. Browser-facing changes need a WebAssembly build or an
actual browser run, not just host tests.

### Checks

- `bun install` also installs the pre-commit hook in `lefthook.yml`: CI's
  rustfmt and clippy checks when Rust changed, the TypeScript typecheck and
  Oxlint when TypeScript did, and Stylelint when CSS did.
- Vite does not type-check. Run `bun run typecheck` explicitly.
- `bun run lint` lints the TypeScript and tools with Oxlint, type-aware; `bun run stylelint` lints the CSS.
- `bun run test:unit` runs the `bun test` unit tests in `tests/unit` for the
  `web` modules that need no page: zip, file detection, formatting and display
  metrics, and CRC-32. They need no wasm build.
- `bun run test:e2e` runs the Playwright page tests in `tests/e2e` against
  the dev server, so `make debug` first (and `bunx playwright install
  chromium` once per machine). CI runs them against `dist`.
- `node tools/jit_wasm_check.mjs` checks that the browser build runs the blocks
  it emits, against the interpreter, after `make debug`. Host tests cannot: the
  offsets emitted code uses are wasm32's, and only the browser build has
  anything that can compile a module.

### Builds

- `make` with no target prints the targets.
- `make debug` builds `switch-wasm`, with its WebGPU backend, in cargo's dev
  profile and runs `wasm-bindgen`. The installed CLI version must match
  `Cargo.lock`. `make release` is the same in cargo's release profile, the
  only build performance results are quoted from.
- `make assets` builds the release WebAssembly and then the Vite site in
  `dist`.
- There are two cargo profiles, `dev` and `release`. Host examples that run a
  title use `--release`.
- Both wasm builds use the nightly the `Makefile` names (`NIGHTLY`), with
  `rust-src`; see `docs/tooling.md`. Host builds, tests and clippy stay on
  stable. The `Makefile` prints the `rustup` command when that nightly is missing.
- `ring`, under `rustls`, compiles C for wasm32, so the build needs a `clang`
  that targets it. On macOS, Apple's `ar` writes an empty archive for wasm
  objects and the wasm link fails on `ring_core_*` symbols. Put Homebrew LLVM's
  tools in your user-level `~/.cargo/config.toml`: `[env]` with
  `CC_wasm32_unknown_unknown = "/opt/homebrew/opt/llvm/bin/clang"` and
  `AR_wasm32_unknown_unknown = "/opt/homebrew/opt/llvm/bin/llvm-ar"`. The repo
  does not set them, and Linux needs nothing.

### Running

- `bun run dev` serves the source on port 8000 after `make debug`.
- `bun run preview` serves `dist`.
- `node tools/browser_boot.mjs <container> [--keys=…] [--title-keys=…]
  [--seconds=N] [--out=log.txt]` boots a container in the built site in a real
  browser and saves what the page and its worker said. It serves `dist` itself,
  so run `make assets` first. The browser is Playwright's
  (`bunx playwright install chromium`, once per machine). Flags are in
  `docs/tooling.md`.
- The GPU fallbacks to fix in a title are the ones a browser run reports: the
  Rendering section that `tools/browser_boot.mjs` saves lists every fallback
  reason with its count. Get that list before changing anything. Native
  `screenshot` runs are native wgpu, not the browser's WebGPU; use them to
  narrow down a fallback the browser reported, not to find which ones exist.
- Before reproducing a fault or fallback in a title, find out how the title
  gets there: a menu, a prompt or a scene that waits for input may have to be
  passed (`--press`, `--draw-from-frame`, shots to look at the screen) before
  the fault can occur. Check the screenshots as the run goes; running to a
  large frame count blind only waits for something that input never triggers.

## Browser invariants

- Keep `base: './'` in `vite.config.ts`; deployment lives below a host path.
- Keep the worker a module on both sides: the `Worker` constructor and Vite's
  worker output must agree.
- Keep cross-origin isolation headers in development, preview, and deployment.
  `SharedArrayBuffer` depends on them.
- Host file reads are synchronous because guest execution requests ranges from
  inside a run slice. They belong in the worker through `FileReaderSync`.
- Container offsets remain `u64` end to end. A cast to `usize` can truncate
  offsets above 4 GiB on wasm32.
- Never load an entire NSP, XCI, NCA, or RomFS into WebAssembly memory. Preserve
  the `ByteSource` range-reading stack and the shared chunk cache.
- Do not retain typed-array views across operations that can grow WebAssembly
  memory. Free staging buffers after use.
- Stop must invalidate the main-thread session before the worker frees the
  handle, and an aborted run slice must not call into a freed session.
- Browser GPU work must not synchronously wait for promises. Unsupported GPU
  behavior falls back to the software renderer, and renderer changes must be
  checked against byte-identical reference output where the harness supports it.
- Anything users need to see must use the emulator diagnostic channel. Native
  stderr and environment variables are unavailable on
  `wasm32-unknown-unknown`.
- Crates compiled to wasm (`switch-core`, `switch-gpu`, `switch-wasm`) never read
  environment variables, tests included. Only `examples/` and host tools may,
  and they pass the value in as an argument.

## Change discipline

- Preserve the zero-dependency policy of `switch-core` unless the user
  explicitly approves a change to it.
- Keep service implementations in their existing domain modules and update
  `docs/services.md` when service coverage changes.
- For AArch64 work, verify encodings against the existing differential tools or
  an assembler rather than hand-deriving expected values. The interpreter is
  the JIT correctness reference.
- Do not optimize from host timing alone. Browser performance claims require the
  produced WebAssembly artifact running in a headed browser
  (`tools/browser_boot.mjs`, `tools/profile_ingame.mjs`); native examples are for
  diagnosis and work counts.
- Keep generated output, game images, keys, firmware, and other copyrighted or
  secret material out of the repository.
- Do not edit unrelated user changes. `dist` and Cargo target output are build
  products, not source patches.
