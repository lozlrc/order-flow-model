CXX      ?= clang++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -DNDEBUG
INC       = -Iengine/src -Isrc
HDRS      = $(wildcard src/*.hpp) $(wildcard engine/src/*.hpp)
SAN       = -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all

all: build/extract build/bench build/bench_trees build/trade

build/test_%: tests/test_%.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(SAN) $(INC) -o $@ $<

build/%: src/%.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $<

test: build/test_features build/test_model
	./build/test_features
	./build/test_model

.PHONY: all test
