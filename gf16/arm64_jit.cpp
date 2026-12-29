#include "arm64_jit.h"

#ifdef GF16_ARM64_JIT
#include <sys/mman.h>
#include <unistd.h>
#include <string.h>

#ifdef __APPLE__
#include <pthread.h>
#include <libkern/OSCacheControl.h>

// Hardened processes may only get one MAP_JIT mapping. Reserve address space
// while workers are active (pages are committed on demand) and unmap when idle.
static pthread_mutex_t arenaLock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t* arena;
static arm64_jit_mem slots[32];
static unsigned activeSlots;

arm64_jit_mem* arm64_jit_alloc() {
	pthread_mutex_lock(&arenaLock);
	if(!arena) {
		void* ptr = mmap(NULL, sizeof(slots)/sizeof(*slots) * arm64_jit_size,
			PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
		if(ptr != MAP_FAILED) arena = (uint8_t*)ptr;
	}
	arm64_jit_mem* mem = NULL;
	if(arena) for(unsigned i=0; i<sizeof(slots)/sizeof(*slots); i++) {
		if(slots[i].x) continue;
		mem = slots + i;
		mem->len = arm64_jit_size;
		mem->x = mem->w = arena + i*mem->len;
		mem->concurrent = true;
		activeSlots++;
		break;
	}
	pthread_mutex_unlock(&arenaLock);
	return mem;
}

void arm64_jit_free(arm64_jit_mem* mem) {
	if(!mem) return;
	pthread_mutex_lock(&arenaLock);
	if(mem->x) {
		mem->x = NULL;
		if(--activeSlots == 0 && arena) {
			munmap(arena, sizeof(slots)/sizeof(*slots) * arm64_jit_size);
			arena = NULL;
		}
	}
	pthread_mutex_unlock(&arenaLock);
}

#ifdef PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP
// Never accept a destination, extent or source from callback context.
// Only the publishing thread can arm a copy, for its own live slot.
static __thread struct {
	size_t slot, offset, len;
	const void* src;
} pending;

static int write_code(void*) {
	if(!pending.src || pending.slot >= sizeof(slots)/sizeof(*slots) ||
		pending.offset >= arm64_jit_size ||
		pending.len > arm64_jit_size - pending.offset)
		return -1;
	memcpy(arena + pending.slot*arm64_jit_size + pending.offset, pending.src, pending.len);
	return 0;
}
PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP(write_code);
#endif

bool arm64_jit_publish(arm64_jit_mem* mem, size_t offset, const void* src, size_t len) {
	if(!src || !len || offset >= mem->len || len > mem->len - offset) return false;
	uint8_t* dst = mem->w + offset;
#ifdef PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP
	if(__builtin_available(macOS 11.4, *)) {
		pending.slot = mem - slots;
		pending.offset = offset;
		pending.len = len;
		pending.src = src;
		int result = pthread_jit_write_with_callback_np(write_code, NULL);
		pending.src = NULL;
		if(result) return false;
	} else
#endif
	if(__builtin_available(macOS 11.0, *)) {
		pthread_jit_write_protect_np(0);
		memcpy(dst, src, len);
		pthread_jit_write_protect_np(1);
	} else return false;
	sys_icache_invalidate(dst, len);
	return true;
}

#else
#ifdef __linux__
# include <sys/syscall.h>
#endif

static bool map_pair(arm64_jit_mem* mem, int fd, size_t len) {
	void* w = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	void* x = mmap(NULL, len, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
	if(w != MAP_FAILED && x != MAP_FAILED && w && x &&
		!(((uintptr_t)w | (uintptr_t)x) & 63)) {
		mem->w = (uint8_t*)w;
		mem->x = x;
		mem->len = len;
		mem->concurrent = true;
		return true;
	}
	if(w != MAP_FAILED) munmap(w, len);
	if(x != MAP_FAILED) munmap(x, len);
	return false;
}

static void unmap_pair(arm64_jit_mem* mem) {
	if(mem->w != mem->x)
		munmap(mem->x, mem->len);
	munmap(mem->w, mem->len);
}

arm64_jit_mem* arm64_jit_alloc() {
	const int flags = MAP_PRIVATE | MAP_ANON;
	void* ptr = mmap(NULL, sizeof(arm64_jit_mem), PROT_READ | PROT_WRITE, flags, -1, 0);
	if(ptr == MAP_FAILED) return NULL;
	arm64_jit_mem* mem = (arm64_jit_mem*)ptr;
	const size_t len = arm64_jit_size;
#if defined(SYS_memfd_create) && defined(MADV_WIPEONFORK) && defined(MADV_DONTFORK)
	// Never inherit shared code with a private cache index. The child
	// sees a zeroed descriptor and takes the same path as allocation failure.
	int fd = (int)syscall(SYS_memfd_create, "gf16", 1 /* MFD_CLOEXEC */);
	if(fd >= 0) {
		bool ok = !ftruncate(fd, len) && map_pair(mem, fd, len);
		close(fd);
		if(ok) {
			if(!madvise(mem->w, len, MADV_DONTFORK) && !madvise(mem->x, len, MADV_DONTFORK)
				&& !madvise(mem, sizeof(*mem), MADV_WIPEONFORK))
				return mem;
			unmap_pair(mem);
		}
	}
#endif
	ptr = mmap(NULL, len, PROT_READ | PROT_WRITE, flags, -1, 0);
	if(ptr == MAP_FAILED) {
		munmap(mem, sizeof(*mem));
		return NULL;
	}
	mem->x = mem->w = (uint8_t*)ptr;
	mem->len = len;
	mem->concurrent = false;
	return mem;
}

void arm64_jit_free(arm64_jit_mem* mem) {
	if(!mem) return;
	if(mem->x) unmap_pair(mem);
	munmap(mem, sizeof(*mem));
}

bool arm64_jit_publish(arm64_jit_mem* mem, size_t offset, const void* src, size_t len) {
	if(!src || !len || offset >= mem->len || len > mem->len - offset) return false;
	bool single = mem->w == mem->x;
	if(single && mprotect(mem->w, mem->len, PROT_READ | PROT_WRITE)) return false;
	char* w = (char*)mem->w + offset;
	char* x = (char*)mem->x + offset;
	memcpy(w, src, len);
	if(single && mprotect(mem->x, mem->len, PROT_READ | PROT_EXEC)) return false;
	// Clean dirty lines through the writing VA before invalidating the
	// instruction cache through the executing VA.
	if(!single) __builtin___clear_cache(w, w + len);
	__builtin___clear_cache(x, x + len);
	return true;
}
#endif

bool arm64_jit_probe() {
	arm64_jit_mem* mem = arm64_jit_alloc();
	if(!mem) return false;
	const uint32_t code[] = {0xd503245f, 0xd65f03c0}; // bti c, ret
	bool ok = arm64_jit_publish(mem, 0, code, sizeof(code));
	if(ok) arm64_jit_call(mem->x, NULL, NULL, 0);
	arm64_jit_free(mem);
	return ok;
}
#endif
