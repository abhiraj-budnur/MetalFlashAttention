MetalFlashAttention

Native FlashAttention research implementation for Apple Silicon.

Requirements
macOS with Metal support
Apple Silicon Mac
Xcode and Command Line Tools
CMake 3.24+
C++20 compiler
Architecture
C++20 host implementation
Objective-C++ Metal runtime
Metal Shading Language compute kernels
FP32 and FP16 input support
FP32 accumulation
Causal and non-causal attention
Online softmax
CPU reference implementation
Build
bash
xcode-select --install

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64

cmake --build build -j$(sysctl -n hw.logicalcpu)

Run
bash
./build/flash_attention_demo

Tests
bash
cd build
ctest --output-on-failure

Benchmarks
bash
./build/flash_attention_bench

Xcode

Generate an Xcode project:

bash
cmake -S . -B xcode-build \
  -G Xcode \
  -DCMAKE_OSX_ARCHITECTURES=arm64

open xcode-build/MetalFlashAttention.xcodeproj


Select the desired executable scheme and use Release configuration for performance measurements.

Numerical considerations

FP16 execution quantizes the input tensors to IEEE FP16 before uploading them to the GPU. Intermediate dot products, online softmax calculations and output accumulation use FP32.

The CPU reference implementation uses FP32 and serves as the numerical comparison baseline.

Current implementation status

The initial kernel is a correctness-oriented online-softmax implementation. It avoids constructing the full attention matrix, but its serial key traversal is not a fully optimized tiled FlashAttention kernel.

Future optimization targets include:

SIMD-group cooperative matrix multiplication
Threadgroup memory tiling
Parallel reduction
Reusable GPU buffers
GPU-only timestamp measurements
Optimized causal masking
Metal Performance Shaders comparison

Performance results should be interpreted as baseline measurements, not peak hardware performance.