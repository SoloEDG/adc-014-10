CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror
SOURCES = src/workload.cpp src/vector.cpp src/tails.cpp src/parallel.cpp src/window.cpp src/batch.cpp
SOFTMAX_SOURCES = src/softmax.cpp
PYTHON ?= python3

build:
	mkdir -p build

build/test: $(SOURCES) src/guard.cpp tests/test.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/guard.cpp tests/test.cpp -o $@

build/softmax_test: $(SOFTMAX_SOURCES) tests/softmax_test.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOFTMAX_SOURCES) tests/softmax_test.cpp -o $@

build/softmax_driver: $(SOFTMAX_SOURCES) src/softmax_driver.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOFTMAX_SOURCES) src/softmax_driver.cpp -o $@

build/softmax_bench: $(SOFTMAX_SOURCES) src/softmax_bench.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOFTMAX_SOURCES) src/softmax_bench.cpp -o $@

build/bench: $(SOURCES) src/bench.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench.cpp -o $@

build/bench_parallel: $(SOURCES) src/bench_parallel.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_parallel.cpp -o $@

build/bench_batch: $(SOURCES) src/bench_batch.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_batch.cpp -o $@

check: build/test build/softmax_test build/softmax_driver
	./build/test
	./build/softmax_test
	$(PYTHON) -I tools/softmax_hp_check.py build/softmax_driver

softmax-bench: build/softmax_bench
	./build/softmax_bench

bench: build/bench
	./build/bench

parallel-bench: build/bench_parallel
	./build/bench_parallel

batch-bench: build/bench_batch
	./build/bench_batch

.PHONY: build check bench parallel-bench batch-bench softmax-bench
