CXX = g++
ARCH ?= -march=native  # for other computers: make ARCH=-march=x86-64-v3
CXXFLAGS = -std=c++20 -O3 $(ARCH) -ffast-math -fopenmp -Wall -Wextra -MMD -MP
CORE = build/paint.o build/image.o build/canvas.o build/tools.o build/mixing.o build/palette.o build/judge.o build/scales.o build/painter.o build/render.o build/png_files.o build/saving.o
EMCC ?= $(HOME)/emsdk/upstream/emscripten/em++

build/oilpaint: $(CORE) build/main.o
	$(CXX) $(CXXFLAGS) $^ -lpng -o $@
build/%.o: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/test: $(CORE) tests/test.cpp
	$(CXX) $(CXXFLAGS) -Isrc $^ -lpng -o $@
# The same, with the engine of the viewer's timeline beside the painter.
build/test_painting: $(CORE) tests/test_painting.cpp src/replay.cpp
	$(CXX) $(CXXFLAGS) -Isrc $^ -lpng -o $@
build/replay_test: tests/replay_test.cpp src/replay.cpp build/canvas.o build/tools.o build/image.o
	$(CXX) $(CXXFLAGS) -Isrc $(filter-out %.h,$^) -o $@
# A sheet with the same strokes by each brush: build/swatches data/pigments.csv sheet.png
build/swatches: tools/swatches.cpp $(CORE)
	$(CXX) $(CXXFLAGS) -Isrc $^ -lpng -o $@
# The engine for the viewer's timeline. The compiled file is kept in tools/, so that Emscripten is needed only to change it.
replay: tools/replay.wasm
ENGINE = $(addprefix src/,replay.cpp canvas.cpp tools.cpp image.cpp canvas.h tools.h image.h paint.h spectrum.h rng.h recording.h)
tools/replay.wasm: $(ENGINE)
	$(EMCC) -std=c++20 -O3 -msimd128 -ffast-math -Wall -Wextra -Wno-unknown-pragmas -Wno-pass-failed $(filter %.cpp,$^) \
	  -sSTACK_SIZE=1MB -sSTANDALONE_WASM --no-entry -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sEXPORTED_FUNCTIONS=_malloc,_free -o $@
	sha256sum $(ENGINE) > tools/replay.sources
build:
	mkdir -p build
test: test-engine test-painting test-outline test-photo test-driver test-styles test-wasm  # make -j test runs them side by side
test-engine: build/test
	build/test data/pigments.csv
test-painting: build/test_painting
	build/test_painting data/pigments.csv
test-outline:
	python3 tests/test_outline.py
test-photo:
	python3 tests/test_photo.py
test-driver:
	python3 tests/test_driver.py
test-styles: build/oilpaint
	python3 tests/test_styles.py
# The compiled engine in tools/ must come from the sources that are here, or the timeline paints with old physics.
test-wasm:
	@sha256sum -c --quiet tools/replay.sources && echo "ok    tools/replay.wasm was made from these sources" || { echo "FAIL  tools/replay.wasm is out of date: make replay"; exit 1; }
models: models/face_detection_yunet_2023mar.onnx models/depth_anything_v2_small.onnx
# Pinned revisions, checked; a broken download never gets its final name.
YUNET = https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
DEPTH = https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx
fetch = mkdir -p models && curl -fsSL -o $@.part $(1) && echo "$(2)  $@.part" | sha256sum -c --quiet && mv $@.part $@
models/face_detection_yunet_2023mar.onnx:
	$(call fetch,$(YUNET),8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4)
models/depth_anything_v2_small.onnx:
	$(call fetch,$(DEPTH),afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c)
clean:
	rm -rf build
.PHONY: test test-styles test-engine test-painting test-outline test-photo test-driver test-wasm clean models replay
-include $(wildcard build/*.d)
