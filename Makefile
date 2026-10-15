# qwasar -- Qwen3.8 inference on macOS Metal.
#
# One `make`.  No Python, no Metal toolchain, no codegen the user has to know
# about.  Metal kernels under metal/ are turned into an embedded C string by
# tools/bin2c and compiled at runtime; see the comment at the top of
# qwasar_metal.m for why that is the right trade here.

UNAME_S := $(shell uname -s)
ifneq ($(UNAME_S),Darwin)
$(error qwasar targets macOS with Metal)
endif

CC       ?= cc
DEBUG    ?= -g
CFLAGS   ?= -O3 -ffast-math $(DEBUG) -mcpu=native -Wall -Wextra -std=c99
OBJCFLAGS ?= -O3 -ffast-math $(DEBUG) -mcpu=native -Wall -Wextra -fobjc-arc
LDLIBS   ?= -lm -pthread -framework Foundation -framework Metal \
            -framework AVFoundation -framework CoreMedia -framework CoreGraphics

# common.metal defines the shared helpers every other kernel file uses, and the
# files are concatenated into a single translation unit, so it must come first.
METAL_SRCS := metal/common.metal \
              $(filter-out metal/common.metal,$(sort $(wildcard metal/*.metal)))
# metal4/ is a second library, compiled at Metal 4 on first use: kernels that
# need tensor ops, kept apart so a system without them loses only those.
METAL4_SRCS := metal4/common.metal \
               $(filter-out metal4/common.metal,$(sort $(wildcard metal4/*.metal)))
CORE_OBJS  := qwasar.o qwasar_graph.o qwasar_kvstore.o qwasar_tokenizer.o qwasar_flash_cpu.o qwasar_flash_graph.o \
              qwasar_toolcall.o qwasar_sample.o qwasar_json.o qwasar_cpu.o \
              qwasar_image.o qwasar_video.o qwasar_vision.o qwasar_metal.o

.PHONY: all clean test test-api help check-metal bench

all: qwasar qwasar-agent qwasar-server

help:
	@echo "qwasar build targets:"
	@echo "  make          build ./qwasar, ./qwasar-agent and ./qwasar-server"
	@echo "  make libqwasar.a  static library for embedders"
	@echo "  make test     build and run tests"
	@echo "  make test-api  start ./qwasar-server and check its APIs: the Session API (API.md), OpenAI, Anthropic"
	@echo "  make test-api-toy  the Session API suite on the toy fixture (seconds, no real model)"
	@echo "  make clean    remove build outputs"
	@echo "  make check-metal  offline kernel syntax check (needs the Metal Toolchain)"
	@echo "  make bench    benchmark tools in tools/bench (qwbench, tempmon, attnbench, fabench; sweep.py drives them)"

qwasar: qwasar_cli.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

# The agent is a client of the server (API.md) and links no engine: the
# tool-call parser and editor, JSON, the HTTP core, the TUI.
qwasar-agent: qwasar_agent.o qwasar_toolcall.o qwasar_json.o qwasar_http.o qwasar_tui.o linenoise.o
	$(CC) $(CFLAGS) -o $@ $^ -lm -pthread

qwasar-server: qwasar_server.o qwasar_api.o qwasar_sessions.o qwasar_profile.o qwasar_http.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

# The engine as a static library, for embedders that are not one of the three
# front ends -- currently the Qwasar app under app/ used to link it; it now talks to the server
# into an .app and calls qwasar.h from Swift.  Deliberately CORE_OBJS only: the
# CLI, agent, server, TUI and linenoise objects are front ends, and an embedder
# pulling one in has made a mistake rather than found a dependency.
libqwasar.a: $(CORE_OBJS)
	$(AR) rcs $@ $^

qwasar_server.o: qwasar_server.c qwasar.h qwasar_api.h qwasar_sessions.h qwasar_http.h qwasar_json.h qwasar_toolcall.h

qwasar_http.o: qwasar_http.c qwasar_http.h qwasar_json.h

qwasar_sessions.o: qwasar_sessions.c qwasar_sessions.h qwasar.h qwasar_http.h qwasar_json.h qwasar_toolcall.h

qwasar_profile.o: qwasar_profile.c qwasar_sessions.h qwasar_gpu.h qwasar_json.h

qwasar_api.o: qwasar_api.c qwasar_api.h qwasar_sessions.h qwasar_http.h

qwasar_agent.o: qwasar_agent.c qwasar_http.h qwasar_json.h qwasar_toolcall.h qwasar_tui.h
qwasar_tui.o:   qwasar_tui.c qwasar_tui.h linenoise.h
linenoise.o:    linenoise.c linenoise.h

# Kernel sources are embedded rather than read from disk at runtime, so the
# binary stays relocatable and cannot silently pick up a stale metal/ tree.
tools/bin2c: tools/bin2c.c
	$(CC) -O2 -std=c99 -o $@ $<

qwasar_metal_src.inc: tools/bin2c $(METAL_SRCS) Makefile
	./tools/bin2c qwasar_metal_source $(METAL_SRCS) > $@

qwasar_metal4_src.inc: tools/bin2c $(METAL4_SRCS) Makefile
	./tools/bin2c qwasar_metal4_source $(METAL4_SRCS) > $@

qwasar_metal.o: qwasar_metal.m qwasar_gpu.h qwasar_metal_src.inc qwasar_metal4_src.inc
	$(CC) $(OBJCFLAGS) -c -o $@ $<

qwasar.o:      qwasar.c qwasar.h qwasar_gpu.h qwasar_json.h qwasar_model.h
qwasar_graph.o: qwasar_graph.c qwasar.h qwasar_gpu.h qwasar_model.h qwasar_session.h
qwasar_image.o: qwasar_image.c qwasar_model.h qwasar.h vendor/stb_image.h
qwasar_video.o: qwasar_video.m qwasar_model.h
	$(CC) $(OBJCFLAGS) -c -o $@ $<
qwasar_vision.o: qwasar_vision.c qwasar.h qwasar_gpu.h qwasar_model.h
qwasar_kvstore.o: qwasar_kvstore.c qwasar.h qwasar_model.h
qwasar_sample.o: qwasar_sample.c qwasar.h
qwasar_tokenizer.o: qwasar_tokenizer.c qwasar.h qwasar_json.h qwasar_unicode.inc
qwasar_toolcall.o: qwasar_toolcall.c qwasar_toolcall.h
qwasar_cpu.o:  qwasar_cpu.c qwasar_model.h
qwasar_flash_cpu.o: qwasar_flash_cpu.c qwasar_model.h qwasar_gpu.h
qwasar_flash_graph.o: qwasar_flash_graph.c qwasar_session.h qwasar_model.h qwasar_gpu.h
qwasar_json.o: qwasar_json.c qwasar_json.h
qwasar_cli.o:  qwasar_cli.c qwasar.h qwasar_gpu.h

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

QWASAR_TEST_MODEL ?= $(HOME)/.lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-4bit
# The MTP draft head is a separate download; tests/test_mtp skips without it.
# See PLAN.md section 5, milestone 3 for where it comes from.
QWASAR_TEST_MTP ?= $(HOME)/.cache/qwasar/mtp/Qwen3.8-27B-MTP-bf16

TESTS := tests/test_json tests/test_toolcall tests/test_sample tests/test_tokenizer tests/test_qmv tests/test_tmm tests/test_ops \
         tests/test_gdn tests/test_attn tests/test_kvstore tests/test_mtp tests/test_verify tests/test_vision tests/test_forward \
         tests/test_select tests/test_tui tests/test_flashnext tests/test_sparse tests/test_tokenizer_marks \
         tests/test_flashnext_real tests/test_chat_qwen4 tests/test_profile

tests/test_flashnext: tests/test_flashnext.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_flashnext.c $(CORE_OBJS) $(LDLIBS)

tests/test_tokenizer_marks: tests/test_tokenizer_marks.c qwasar_tokenizer.o qwasar_json.o qwasar.h qwasar_json.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_tokenizer_marks.c qwasar_tokenizer.o qwasar_json.o $(LDLIBS)

tests/test_sparse: tests/test_sparse.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_sparse.c $(CORE_OBJS) $(LDLIBS)

# Flash-Next on its real weights against mlx-vlm on the same weights.  Skips
# unless QWASAR_TEST_FLASHNEXT names mlx-community's build: it loads ~75 GB.
QWASAR_TEST_FLASHNEXT ?=
tests/test_flashnext_real: tests/test_flashnext_real.c $(CORE_OBJS) qwasar.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_flashnext_real.c $(CORE_OBJS) $(LDLIBS)

# Needs Qwen4 35B-A3B's config.json and tokenizer.json: set QWASAR_TEST_QWEN4
# to the model directory.  Skips without.
tests/test_chat_qwen4: tests/test_chat_qwen4.c qwasar_tokenizer.o qwasar_json.o qwasar.h qwasar_json.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_chat_qwen4.c qwasar_tokenizer.o qwasar_json.o

tests/test_tui: tests/test_tui.c qwasar_tui.o linenoise.o qwasar_tui.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_tui.c qwasar_tui.o linenoise.o $(LDLIBS)

tests/test_profile: tests/test_profile.c qwasar_profile.o $(CORE_OBJS) qwasar_sessions.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_profile.c qwasar_profile.o $(CORE_OBJS) $(LDLIBS)

tests/test_json: tests/test_json.c qwasar_json.o qwasar_json.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_json.c qwasar_json.o $(LDLIBS)

tests/test_qmv: tests/test_qmv.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qmv.c $(CORE_OBJS) $(LDLIBS)

tests/test_verify: tests/test_verify.c $(CORE_OBJS) qwasar.h qwasar_gpu.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_verify.c $(CORE_OBJS) $(LDLIBS)

tests/test_select: tests/test_select.c $(CORE_OBJS) qwasar.h qwasar_gpu.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_select.c $(CORE_OBJS) $(LDLIBS)

tests/test_vision: tests/test_vision.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_vision.c $(CORE_OBJS) $(LDLIBS)

tests/test_mtp: tests/test_mtp.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_mtp.c $(CORE_OBJS) $(LDLIBS)

tests/test_tmm: tests/test_tmm.c $(CORE_OBJS) qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_tmm.c $(CORE_OBJS) $(LDLIBS)

tests/test_ops: tests/test_ops.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_ops.c $(CORE_OBJS) $(LDLIBS)

tests/test_gdn: tests/test_gdn.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_gdn.c $(CORE_OBJS) $(LDLIBS)

tests/test_attn: tests/test_attn.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_attn.c $(CORE_OBJS) $(LDLIBS)

tests/test_forward: tests/test_forward.c $(CORE_OBJS) qwasar.h qwasar_gpu.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_forward.c $(CORE_OBJS) $(LDLIBS)

tests/test_tokenizer: tests/test_tokenizer.c $(CORE_OBJS) qwasar.h qwasar_json.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_tokenizer.c $(CORE_OBJS) $(LDLIBS)

tests/test_toolcall: tests/test_toolcall.c qwasar_toolcall.o qwasar_toolcall.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_toolcall.c qwasar_toolcall.o

tests/test_kvstore: tests/test_kvstore.c $(CORE_OBJS) qwasar.h qwasar_model.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_kvstore.c $(CORE_OBJS) $(LDLIBS)

tests/test_sample: tests/test_sample.c qwasar_sample.o qwasar.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_sample.c qwasar_sample.o -lm

# QWASAR_TEST_MTP names the multi-token-prediction head directory, which is a
# separate download; tests/test_mtp skips without it rather than failing.
test: $(TESTS)
	@for t in $(TESTS); do echo "== $$t"; \
		QWASAR_TEST_MODEL="$(QWASAR_TEST_MODEL)" \
		QWASAR_TEST_MTP="$(QWASAR_TEST_MTP)" \
		QWASAR_TEST_FLASHNEXT="$(QWASAR_TEST_FLASHNEXT)" \
		QWASAR_TEST_QWEN4="$(QWASAR_TEST_QWEN4)" ./$$t || exit 1; done

# Integration tests for the HTTP API: starts ./qwasar-server on a free port
# and checks it against the OpenAI and Anthropic specs, one server for both.
# Python standard library only.  Set QWASAR_SERVER_URL to test a server that
# is already running instead.
test-api: qwasar-server
	QWASAR_TEST_MODEL="$(if $(wildcard $(QWASAR_TEST_MODEL)),$(QWASAR_TEST_MODEL))" \
		PYTHONPATH=tests python3 -m unittest -v test_openai_api test_anthropic_api test_session_api

# The Session API alone, on the toy fixture: seconds, no real model.  Runs
# servers of its own on a temp state directory and a temp HOME, so nothing
# it writes reaches ~/.cache/qwasar/kv.
test-api-toy: qwasar-server
	QWASAR_TEST_MODEL=tests/fixtures/flashnext-tiny-q4 PYTHONPATH=tests \
		python3 -m unittest -v test_session_api
	QWASAR_TEST_MODEL=tests/fixtures/flashnext-tiny-q4 PYTHONPATH=tests \
		QWASAR_TEST_SERVER_ARGS="--host-cache --host-cache-tokens 16" \
		python3 -m unittest test_session_api

# Benchmarks, kept out of `all`: tools/bench/sweep.py drives qwbench and
# tempmon through a long unattended sweep; attnbench and fabench time the
# attention kernels alone.
BENCH_BINS := tools/bench/qwbench tools/bench/attnbench tools/bench/fabench tools/bench/ceilbench tools/bench/gmmbench tools/bench/qsabench tools/bench/ttftbench tools/bench/tempmon

bench: $(BENCH_BINS)

tools/bench/qwbench tools/bench/attnbench tools/bench/fabench tools/bench/ceilbench tools/bench/gmmbench tools/bench/qsabench tools/bench/ttftbench: tools/bench/%: tools/bench/%.c $(CORE_OBJS) qwasar.h qwasar_gpu.h
	$(CC) $(CFLAGS) -I. -o $@ $< $(CORE_OBJS) $(LDLIBS)

# Reads SoC temperatures through IOKit's HID event system, without root.
tools/bench/tempmon: tools/bench/tempmon.m
	$(CC) -O2 -fobjc-arc -o $@ $< -framework Foundation -framework IOKit

# Optional offline syntax check for the kernels.
#
# The shipping build never needs the Metal Toolchain -- kernels are compiled at
# runtime -- but when the component is installed this catches a bad kernel in a
# second instead of at model-load time, several gigabytes into a test run.
#
# The tiling constants the kernels expect are injected by the runtime compile
# from qwasar_gpu.h (see the preprocessorMacros in qwasar_metal.m), so this has
# to inject them too.  Read back out of that same header rather than restated,
# or the check drifts from what actually gets compiled -- without them it could
# not parse qmv.metal at all, and silently reported the rest as fine.
#
# Matched by field rather than against a '#define' literal: an unescaped hash
# starts a Makefile comment and swallows the rest of the call.  The numeric
# guard drops QW_QMM_THREADS, whose value is an expression the runtime does not
# inject either.
METAL_DEFS := $(shell awk '$$1 ~ /define$$/ && $$2 ~ /^QW_QM/ && $$3 ~ /^[0-9]+$$/ \
                           { print "-D" $$2 "=" $$3 }' qwasar_gpu.h)

check-metal:
	@if xcrun -sdk macosx metal --version >/dev/null 2>&1; then \
		cat $(METAL_SRCS) > .metal_check.metal; \
		xcrun -sdk macosx metal -Wall -Wextra -ffast-math $(METAL_DEFS) \
			-c .metal_check.metal -o /dev/null && echo "metal: kernels ok"; \
		rm -f .metal_check.metal; \
	else \
		echo "metal: toolchain not installed; skipping (runtime compile still validates)"; \
	fi

clean:
	rm -f qwasar qwasar-agent qwasar-server libqwasar.a *.o tools/bin2c qwasar_metal_src.inc qwasar_metal4_src.inc .metal_check.metal $(TESTS) tests/*.o $(BENCH_BINS)
