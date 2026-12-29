// Windows has no std::aligned_alloc; its aligned memory must go back through _aligned_free.
// Only for fxtranslate's gemmology_shim.cpp (which is built with FXT_GEMM_AVX2 defined and
// frees nothing but its own aligned blocks). Other C++ files are not touched.
#ifdef FXT_GEMM_AVX2
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <malloc.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <xsimd/xsimd.hpp>
#include <gemmology.h>
namespace std {
inline void *aligned_alloc(size_t align, size_t bytes) { return ::_aligned_malloc(bytes, align); }
using ::_aligned_free;
}
#define free _aligned_free
#endif
