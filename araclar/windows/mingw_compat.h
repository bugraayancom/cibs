/* Missing from Ubuntu's mingw-w64 11 headers; layout and values from the Windows SDK (processthreadsapi.h). */
#ifndef __ASSEMBLER__
#ifndef THREAD_POWER_THROTTLING_CURRENT_VERSION
#define THREAD_POWER_THROTTLING_CURRENT_VERSION 1
#define THREAD_POWER_THROTTLING_EXECUTION_SPEED 0x1
typedef struct _THREAD_POWER_THROTTLING_STATE { unsigned long Version, ControlMask, StateMask; } THREAD_POWER_THROTTLING_STATE;
#endif
#endif
