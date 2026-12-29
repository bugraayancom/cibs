/* oneDNN (Xbyak) reads PROCESSOR_RELATIONSHIP.EfficiencyClass. mingw-w64 11 still calls that byte Reserved[0]
   (same offset). windows.h first, so that its own EfficiencyClass (another struct) keeps its name. */
#ifdef DNNL_X64
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define EfficiencyClass Reserved[0]
#endif
