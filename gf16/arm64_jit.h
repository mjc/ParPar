#ifndef GF16_ARM64_JIT_H
#define GF16_ARM64_JIT_H

#include "gf16_global.h"

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__LP64__) && !defined(_WIN32) && !defined(PARPAR_SLIM_GF16) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
# ifdef __APPLE__
#  include <TargetConditionals.h>
#  if TARGET_OS_OSX
#   define GF16_ARM64_JIT
#  endif
# elif defined(__GNUC__) || defined(__clang__)
#  define GF16_ARM64_JIT
# endif
#endif

#ifdef GF16_ARM64_JIT
struct arm64_jit_mem {
	uint8_t* w;
	void* x;
	size_t len;
	bool concurrent;
};

static const size_t arm64_jit_size = 24*1024*1024;

arm64_jit_mem* arm64_jit_alloc();
void arm64_jit_free(arm64_jit_mem* mem);
bool arm64_jit_publish(arm64_jit_mem* mem, size_t offset, const void* src, size_t len);
bool arm64_jit_probe();

static inline void arm64_jit_isb() {
	__asm__ __volatile__("isb" ::: "memory");
}

// JIT entries have no Clang UBSan function type prefix at entry - 8.
#ifdef __clang__
__attribute__((no_sanitize("function")))
#endif
static inline void arm64_jit_call(void* entry, void* dst, const void* const* src, size_t len) {
	((void (*)(void*, const void* const*, size_t))entry)(dst, src, len);
}
#endif
#endif
