CXX = g++
CXXFLAGS = -std=c++20 -O3 -march=native -ffast-math -fopenmp -Wall -Wextra
CORE = build/paint.o build/image.o build/canvas.o build/tools.o build/mixing.o build/judge.o build/painter.o build/render.o build/png_files.o
EMCC ?= $(HOME)/emsdk/upstream/emscripten/em++

build/oilpaint: $(CORE) build/main.o
	$(CXX) $(CXXFLAGS) $^ -lpng -o $@
build/%.o: src/%.cpp $(wildcard src/*.h) | build
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/test: $(CORE) tests/test.cpp
	$(CXX) $(CXXFLAGS) -Isrc $^ -lpng -o $@
build/replay_test: tests/replay_test.cpp src/replay.cpp build/canvas.o build/tools.o build/image.o $(wildcard src/*.h)
	$(CXX) $(CXXFLAGS) -Isrc $(filter-out %.h,$^) -o $@
# The engine for the viewer's timeline. The compiled file is kept in tools/, so that Emscripten is needed only to change it.
replay: tools/replay.wasm
tools/replay.wasm: src/replay.cpp src/canvas.cpp src/tools.cpp src/image.cpp $(wildcard src/*.h)
	$(EMCC) -std=c++20 -O3 -msimd128 -ffast-math -Wall -Wextra -Wno-unknown-pragmas -Wno-pass-failed $(filter %.cpp,$^) \
	  -sSTACK_SIZE=1MB -sSTANDALONE_WASM --no-entry -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sEXPORTED_FUNCTIONS=_malloc,_free -o $@
build:
	mkdir -p build
test: build/test
	build/test data/pigments.csv
models: models/face_detection_yunet_2023mar.onnx models/depth_anything_v2_small.onnx
models/face_detection_yunet_2023mar.onnx:
	mkdir -p models && curl -fsSL -o $@ https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
models/depth_anything_v2_small.onnx:
	mkdir -p models && curl -fsSL -o $@ https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
clean:
	rm -rf build
.PHONY: test clean models replay
