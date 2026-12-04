.PHONY: help debug release assets clean

TARGET := wasm32-unknown-unknown
DIST   := dist

# The browser build shares one memory between workers, which needs std rebuilt
# with atomics, and only nightly can. Host builds and tests stay on stable.
# Both binaries by path: a stable toolchain on PATH would otherwise supply rustc.
NIGHTLY       ?= nightly
NIGHTLY_CARGO := $(shell rustup which --toolchain $(NIGHTLY) cargo 2>/dev/null)
NIGHTLY_RUSTC := $(shell rustup which --toolchain $(NIGHTLY) rustc 2>/dev/null)
NIGHTLY_HINT  := rustup toolchain install $(NIGHTLY) --profile minimal --component rust-src --target $(TARGET)

.DEFAULT_GOAL := help

help:
	@echo 'Targets:'
	@echo '  debug    build the core in the dev profile, for `bun run dev`'
	@echo '  release  build the core in the release profile, with fat LTO'
	@echo '  assets   build the release core, then the site into $(DIST)/'
	@echo '  clean    remove cargo output and $(DIST)/'

# The bindings crate with the WebGPU backend: `debug` is the dev build `bun run dev`
# serves, `release` the shipped fat-LTO one. `wasm-bindgen` must match Cargo.lock.
debug: PROFILE := debug
release: PROFILE := release
release: RELEASE_FLAG := --release
release: WASM_BINDGEN_FLAGS := --remove-name-section
debug release:
	$(if $(NIGHTLY_CARGO),,$(error $(NIGHTLY) is not installed; run: $(NIGHTLY_HINT)))
	RUSTC=$(NIGHTLY_RUSTC) $(NIGHTLY_CARGO) build --target $(TARGET) $(RELEASE_FLAG) -p switch-wasm
	wasm-bindgen --target web $(WASM_BINDGEN_FLAGS) --out-dir target/$(TARGET)/$(PROFILE) target/$(TARGET)/$(PROFILE)/switch_wasm.wasm

# The Vite site in dist, which takes the release core as an input.
assets: release
	bun run build

clean:
	cargo clean
	rm -rf $(DIST)
