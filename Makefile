# Default to clang++ unless CXX was overridden via environment or command line
ifeq ($(origin CXX),default)
CXX := clang++
endif
CXX ?= clang++

# Shared optimisation flags across all four targets for fair comparisons
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
PYTHON ?= python3
BUILD_DIR := build

UNAME_M := $(shell uname -m)
IS_ARM64 := $(filter arm64 aarch64,$(UNAME_M))

TARGETS := $(BUILD_DIR)/pricer $(BUILD_DIR)/pricer_threaded

ifneq ($(IS_ARM64),)
ifndef SLEEF_PREFIX
SLEEF_PREFIX := $(shell brew --prefix sleef 2>/dev/null || echo /opt/homebrew/opt/sleef)
endif
TARGETS += $(BUILD_DIR)/pricer_neon $(BUILD_DIR)/pricer_neon_fully_vectorized
endif

all: $(TARGETS)
ifeq ($(IS_ARM64),)
	@echo "Skipping ARM NEON SIMD targets on non-ARM architecture ($(UNAME_M))."
endif

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/pricer: base/pricer.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

$(BUILD_DIR)/pricer_threaded: threaded/pricer_threaded.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

ifneq ($(IS_ARM64),)
$(BUILD_DIR)/pricer_neon: SIMD/pricer_neon.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

$(BUILD_DIR)/pricer_neon_fully_vectorized: SIMD/pricer_neon_fully_vectorized.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -pthread -I$(SLEEF_PREFIX)/include $< -L$(SLEEF_PREFIX)/lib -Wl,-rpath,$(SLEEF_PREFIX)/lib -lsleef -lm -o $@
endif

test: all
	$(PYTHON) tests/test_prices.py

bench: all
	CXX="$(CXX)" $(PYTHON) scripts/bench.py

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all test bench clean
