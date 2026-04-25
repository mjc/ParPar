#define GF16_XOR_ARM64_USE_SHA3 0
#include "gf16_xor_arm64_common.h"

#if GF16_XOR_ARM64_ENABLED

#include "gf16_checksum_arm.h"
#include <assert.h>
#include <sys/mman.h>
#if defined(__APPLE__)
# include <pthread.h>
# include <libkern/OSCacheControl.h>
#elif defined(__linux__)
# include <sys/syscall.h>
#endif

int gf16_xor_available_neon = 1;

static HEDLEY_ALWAYS_INLINE size_t gf16_xor_arm64_jit_pagesize(void) {
	long pageSize = sysconf(_SC_PAGESIZE);
	return pageSize > 0 ? (size_t)pageSize : (size_t)16384;
}

void* gf16_xor_arm64_jit_alloc_pool(size_t minSize, void** writeOut, size_t* len) {
	size_t pageSize = gf16_xor_arm64_jit_pagesize();
	size_t poolLen = (minSize + pageSize - 1) & ~(pageSize - 1);
	*writeOut = NULL;
#if defined(__APPLE__)
	void* mem = mmap(NULL, poolLen, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE |
# ifdef MAP_ANONYMOUS
		MAP_ANONYMOUS |
# else
		MAP_ANON |
# endif
		MAP_JIT, -1, 0);
	if(mem == MAP_FAILED)
		return NULL;
	*len = poolLen;
	return mem;
#else
# if defined(__linux__) && defined(SYS_memfd_create)
	// Prefer dual-mapped RW/RX aliases on Linux to avoid mprotect TLB shootdowns.
	int fd = (int)syscall(SYS_memfd_create, "gf16_xorjit_aarch64", 1 /* MFD_CLOEXEC */);
	if(fd >= 0) {
		if(ftruncate(fd, (off_t)poolLen) == 0) {
			void* rw = mmap(NULL, poolLen, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
			void* rx = mmap(NULL, poolLen, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
			if(rw != MAP_FAILED && rx != MAP_FAILED) {
				close(fd);
				*writeOut = rw;
				*len = poolLen;
				return rx;
			}
			if(rw != MAP_FAILED) munmap(rw, poolLen);
			if(rx != MAP_FAILED) munmap(rx, poolLen);
		}
		close(fd);
	}
# endif
	void* mem = mmap(NULL, poolLen, PROT_READ | PROT_WRITE, MAP_PRIVATE |
# ifdef MAP_ANONYMOUS
		MAP_ANONYMOUS,
# else
		MAP_ANON,
# endif
		-1, 0);
	if(mem == MAP_FAILED)
		return NULL;
	*len = poolLen;
	return mem;
#endif
}

void gf16_xor_arm64_jit_free_pool(void* page, void* writePage, size_t len) {
	if(writePage && writePage != page)
		munmap(writePage, len);
	if(page)
		munmap(page, len);
}

#if defined(__APPLE__)
struct gf16_xor_arm64_jit_write_ctx {
	uint8_t* poolBase;
	size_t poolLen;
	size_t offset;
	const void* src;
	size_t len;
};

#if defined(PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP)
static int gf16_xor_arm64_jit_write_callback(void* ctxPtr) {
	const struct gf16_xor_arm64_jit_write_ctx* ctx = (const struct gf16_xor_arm64_jit_write_ctx*)ctxPtr;
	if(!ctx || !ctx->poolBase || !ctx->src || ctx->len == 0)
		return -1;
	if(ctx->offset > ctx->poolLen || ctx->len > ctx->poolLen - ctx->offset)
		return -1;
	memcpy(ctx->poolBase + ctx->offset, ctx->src, ctx->len);
	return 0;
}
PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP(gf16_xor_arm64_jit_write_callback);
#endif

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_set_jit_wp(int enabled) {
# if defined(__has_builtin)
#  if __has_builtin(__builtin_available)
	if(__builtin_available(macOS 11.0, *)) {
		if(pthread_jit_write_protect_supported_np())
			pthread_jit_write_protect_np(enabled);
	}
#  else
	if(pthread_jit_write_protect_supported_np())
		pthread_jit_write_protect_np(enabled);
#  endif
# else
	if(pthread_jit_write_protect_supported_np())
		pthread_jit_write_protect_np(enabled);
# endif
}

static HEDLEY_ALWAYS_INLINE int gf16_xor_arm64_jit_write_begin(void* page, size_t pageLen) {
	UNUSED(page); UNUSED(pageLen);
	gf16_xor_arm64_set_jit_wp(0);
	return 1;
}

static HEDLEY_ALWAYS_INLINE int gf16_xor_arm64_jit_write_end(void* page, size_t pageLen, void* dst, size_t len) {
	UNUSED(page); UNUSED(pageLen);
	gf16_xor_arm64_set_jit_wp(1);
	sys_icache_invalidate(dst, len);
	return 1;
}
#else
static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_jit_flush(void* dst, size_t len) {
# if defined(__GNUC__) || defined(__clang__)
	__builtin___clear_cache((char*)dst, (char*)dst + len);
# else
#  error "AArch64 XOR-JIT requires an instruction-cache flush primitive"
# endif
}

static HEDLEY_ALWAYS_INLINE int gf16_xor_arm64_jit_write_begin(void* page, size_t pageLen) {
	return mprotect(page, pageLen, PROT_READ | PROT_WRITE) == 0;
}

static HEDLEY_ALWAYS_INLINE int gf16_xor_arm64_jit_write_end(void* page, size_t pageLen, void* dst, size_t len) {
	if(mprotect(page, pageLen, PROT_READ | PROT_EXEC) != 0)
		return 0;
	gf16_xor_arm64_jit_flush(dst, len);
	return 1;
}
#endif

int gf16_xor_arm64_jit_copy(
	void* page, void* writePage, size_t pageLen, size_t offset, const void* src, size_t len
) {
	if(!page || !src || len == 0 || offset > pageLen || len > pageLen - offset)
		return 0;
	void* rxDst = (uint8_t*)page + offset;
#if !defined(__APPLE__)
	if(writePage) {
		memcpy((uint8_t*)writePage + offset, src, len);
		gf16_xor_arm64_jit_flush(rxDst, len);
		return 1;
	}
#else
	UNUSED(writePage);
#endif
#if defined(PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP)
# if defined(__has_builtin)
#  if __has_builtin(__builtin_available)
	if(__builtin_available(macOS 11.4, *)) {
		struct gf16_xor_arm64_jit_write_ctx ctx;
		ctx.poolBase = (uint8_t*)page;
		ctx.poolLen = pageLen;
		ctx.offset = offset;
		ctx.src = src;
		ctx.len = len;
		// Returns the callback's return value (0 on success, -1 on bounds failure).
		if(pthread_jit_write_with_callback_np(gf16_xor_arm64_jit_write_callback, &ctx) == 0) {
			sys_icache_invalidate(rxDst, len);
			return 1;
		}
		return 0;
	}
#  endif
# endif
#endif
	if(!gf16_xor_arm64_jit_write_begin(page, pageLen))
		return 0;
	memcpy(rxDst, src, len);
	return gf16_xor_arm64_jit_write_end(page, pageLen, rxDst, len);
}

int gf16_xor_arm64_jit_probe(void) {
	size_t len = 0;
	void* writePage = NULL;
	void* page = gf16_xor_arm64_jit_alloc_pool(sizeof(uint32_t), &writePage, &len);
	if(!page)
		return 0;
	uint32_t retInstr = ARM64_JIT_RET;
	if(!gf16_xor_arm64_jit_copy(page, writePage, len, 0, &retInstr, sizeof(retInstr))) {
		gf16_xor_arm64_jit_free_pool(page, writePage, len);
		return 0;
	}
	gf16_xor_arm64_call_probe((gf16_xor_arm64_jit_probe_fn)page);
	gf16_xor_arm64_jit_free_pool(page, writePage, len);
	return 1;
}

static uint64_t gf16_xor_arm64_next_thread_token = 0;

uint64_t gf16_xor_arm64_thread_token(void) {
	static __thread uint64_t token = 0;
	if(!token)
		token = __atomic_add_fetch(&gf16_xor_arm64_next_thread_token, 1u, __ATOMIC_RELAXED);
	return token;
}

static void gf16_xor_arm64_calc_masks(uint16_t coefficient, uint16_t masks[GF16_XOR_ARM64_LANES]) {
	for(int i=0; i<GF16_XOR_ARM64_LANES; i++)
		masks[i] = 0;

	uint16_t col = coefficient;
	for(int inBit=0; inBit<16; inBit++) {
		unsigned srcLane = 15 - inBit;
		for(int outBit=0; outBit<16; outBit++) {
			if(col & (1u << outBit))
				masks[15 - outBit] |= (uint16_t)(1u << srcLane);
		}
		col = GF16_MULTBY_TWO(col);
	}
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_bit_transpose8x8_u8(uint8x16_t r[8]) {
	const uint8x16_t m1 = vdupq_n_u8(0x55);
	const uint8x16_t m2 = vdupq_n_u8(0x33);
	uint8x16_t a, b;

	#define BIT_SWAP_STAGE(i0, i1, mask, sh) do { \
		a = r[i0]; b = r[i1]; \
		r[i0] = vbslq_u8(mask, a, vshlq_n_u8(b, sh)); \
		r[i1] = vbslq_u8(mask, vshrq_n_u8(a, sh), b); \
	} while(0)

	#define NIBBLE_SWAP_STAGE(i0, i1) do { \
		a = r[i0]; b = r[i1]; \
		r[i0] = vsliq_n_u8(a, b, 4); \
		r[i1] = vsriq_n_u8(b, a, 4); \
	} while(0)

	BIT_SWAP_STAGE(0, 1, m1, 1); BIT_SWAP_STAGE(2, 3, m1, 1);
	BIT_SWAP_STAGE(4, 5, m1, 1); BIT_SWAP_STAGE(6, 7, m1, 1);
	BIT_SWAP_STAGE(0, 2, m2, 2); BIT_SWAP_STAGE(1, 3, m2, 2);
	BIT_SWAP_STAGE(4, 6, m2, 2); BIT_SWAP_STAGE(5, 7, m2, 2);
	NIBBLE_SWAP_STAGE(0, 4); NIBBLE_SWAP_STAGE(1, 5);
	NIBBLE_SWAP_STAGE(2, 6); NIBBLE_SWAP_STAGE(3, 7);

	#undef NIBBLE_SWAP_STAGE
	#undef BIT_SWAP_STAGE
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_prepare_block_impl(void* dst, const void* src) {
	uint8_t* out = (uint8_t*)dst;
	const uint8_t* in = (const uint8_t*)src;
	uint8x16_t lo[8], hi[8];
	for(unsigned k=0; k<8; k++) {
		uint8x16_t raw0 = vld1q_u8(in + k * 32);
		uint8x16_t raw1 = vld1q_u8(in + k * 32 + 16);
		lo[k] = vtrn1q_u8(raw0, raw1);
		hi[k] = vtrn2q_u8(raw0, raw1);
	}
	gf16_xor_arm64_bit_transpose8x8_u8(hi);
	for(unsigned b=0; b<8; b++)
		vst1q_u8(out + (7 - b) * 16, hi[b]);
	gf16_xor_arm64_bit_transpose8x8_u8(lo);
	for(unsigned b=0; b<8; b++)
		vst1q_u8(out + (15 - b) * 16, lo[b]);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_prepare_block_neon(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src) {
	gf16_xor_prepare_block_impl(dst, src);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_prepare_blocku_neon(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t remaining) {
	uint8_t tmp[GF16_XOR_ARM64_STRIDE];
	memset(tmp, 0, sizeof(tmp));
	memcpy(tmp, src, remaining);
	gf16_xor_prepare_block_impl(dst, tmp);
}

#ifdef PARPAR_INVERT_SUPPORT
static HEDLEY_ALWAYS_INLINE void gf16_xor_prepare_block_insitu_neon(void* dst, const void* src) {
	gf16_xor_prepare_block_impl(dst, src);
}

#endif

static HEDLEY_ALWAYS_INLINE void gf16_xor_finish_copy_block_impl(void* dst, const void* src) {
	const uint8_t* in = (const uint8_t*)src;
	uint8_t* out = (uint8_t*)dst;
	uint8x16_t hi[8], lo[8];
	for(unsigned b=0; b<8; b++) {
		hi[b] = vld1q_u8(in + (7 - b) * 16);
		lo[b] = vld1q_u8(in + (15 - b) * 16);
	}
	gf16_xor_arm64_bit_transpose8x8_u8(hi);
	gf16_xor_arm64_bit_transpose8x8_u8(lo);
	for(unsigned k=0; k<8; k++) {
		vst1q_u8(out + k * 32,      vtrn1q_u8(lo[k], hi[k]));
		vst1q_u8(out + k * 32 + 16, vtrn2q_u8(lo[k], hi[k]));
	}
}

static void gf16_xor_finish_block_neon(void *HEDLEY_RESTRICT dst) {
	gf16_xor_finish_copy_block_impl(dst, dst);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_finish_copy_block_neon(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src) {
	gf16_xor_finish_copy_block_impl(dst, src);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_finish_copy_blocku_neon(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t bytes) {
	uint8_t block[GF16_XOR_ARM64_STRIDE];
	gf16_xor_finish_copy_block_impl(block, src);
	memcpy(dst, block, bytes);
}

#ifdef PARPAR_INVERT_SUPPORT
void gf16_xor_prepare_neon(void* dst, const void* src, size_t srcLen) {
	if(dst == src) {
		assert(srcLen % GF16_XOR_ARM64_STRIDE == 0);
		gf16_prepare(dst, src, srcLen, GF16_XOR_ARM64_STRIDE, &gf16_xor_prepare_block_insitu_neon, &gf16_xor_prepare_blocku_neon);
	} else
		gf16_prepare(dst, src, srcLen, GF16_XOR_ARM64_STRIDE, &gf16_xor_prepare_block_neon, &gf16_xor_prepare_blocku_neon);
}

void gf16_xor_finish_neon(void *HEDLEY_RESTRICT dst, size_t len) {
	gf16_finish(dst, len, GF16_XOR_ARM64_STRIDE, &gf16_xor_finish_block_neon);
}

uint16_t gf16_xor16_replace_word_neon(void* data, size_t index, uint16_t newValue) {
	size_t w = index & 127;
	size_t mapped = (index & ~(size_t)127) | ((w & 7) << 4) | (w & 8) | ((w >> 4) & 7);
	return gf16_xor16_replace_word(data, mapped, newValue);
}
#endif

GF_PREPARE_PACKED_FUNCS(gf16_xor, _neon, GF16_XOR_ARM64_STRIDE, gf16_xor_prepare_block_neon, gf16_xor_prepare_blocku_neon, GF16_XOR_ARM64_PACKED_INTERLEAVE, (void)0, uint8x16_t checksum = vdupq_n_u8(0), gf16_checksum_block_neon, gf16_checksum_blocku_neon, gf16_checksum_exp_neon, gf16_checksum_prepare_neon, sizeof(uint8x16_t))
GF_FINISH_PACKED_FUNCS(gf16_xor, _neon, GF16_XOR_ARM64_STRIDE, gf16_xor_finish_copy_block_neon, gf16_xor_finish_copy_blocku_neon, 1, (void)0, gf16_checksum_block_neon, gf16_checksum_blocku_neon, gf16_checksum_exp_neon, &gf16_xor_finish_block_neon, sizeof(uint8x16_t))

GF16_XOR_ARM64_DEFINE_BASE_FUNCS(neon)
#ifdef PARPAR_INVERT_SUPPORT
GF16_XOR_ARM64_DEFINE_INVERT_FUNCS(neon)
#endif

void* gf16_xor_jit_init_neon(int polynomial, int jitOptStrat) {
	UNUSED(jitOptStrat);
	if(polynomial != GF16_POLYNOMIAL)
		return NULL;
	void* raw = NULL;
	ALIGN_ALLOC(raw, sizeof(struct gf16_xor_arm64_scratch), 16);
	struct gf16_xor_arm64_scratch* ret = (struct gf16_xor_arm64_scratch*)raw;
	if(!ret)
		return NULL;
	memset(ret->nibbleDeps, 0, sizeof(ret->nibbleDeps));
	for(unsigned bit=0; bit<16; bit++) {
		uint16_t basisMasks[GF16_XOR_ARM64_LANES];
		gf16_xor_arm64_calc_masks((uint16_t)(1u << bit), basisMasks);
		unsigned nibble = bit >> 2;
		unsigned nibbleBit = bit & 3;
		for(unsigned value=0; value<16; value++) {
			if(!(value & (1u << nibbleBit)))
				continue;
			for(unsigned lane=0; lane<GF16_XOR_ARM64_LANES; lane++)
				ret->nibbleDeps[nibble][value][lane] ^= basisMasks[lane];
		}
	}
	return ret;
}

void* gf16_xor_jit_init_mut_neon() {
	void* raw = NULL;
	ALIGN_ALLOC(raw, sizeof(struct gf16_xor_arm64_mutscratch), 16);
	struct gf16_xor_arm64_mutscratch* ret = (struct gf16_xor_arm64_mutscratch*)raw;
	if(!ret)
		return NULL;
	memset(ret, 0, sizeof(*ret));
	ret->jitPage = gf16_xor_arm64_jit_alloc_pool(GF16_XOR_ARM64_JIT_POOL_SIZE, &ret->jitWritePage, &ret->jitLen);
	if(ret->jitWritePage)
		ret->ownerPid = getpid();
	ret->bankSize = (ret->jitLen >> 1) & ~(size_t)63u;
	return ret;
}

void gf16_xor_jit_uninit_neon(void* scratch) {
	struct gf16_xor_arm64_mutscratch* cache = (struct gf16_xor_arm64_mutscratch*)scratch;
	if(!cache)
		return;
	gf16_xor_arm64_jit_free_pool(cache->jitPage, cache->jitWritePage, cache->jitLen);
	ALIGN_FREE(cache);
}

#else /* !GF16_XOR_ARM64_ENABLED */

int gf16_xor_available_neon = 0;

int gf16_xor_arm64_jit_probe(void) {
	return 0;
}
void* gf16_xor_jit_init_neon(int polynomial, int jitOptStrat) {
	UNUSED(polynomial); UNUSED(jitOptStrat);
	return NULL;
}
void* gf16_xor_jit_init_mut_neon() {
	return NULL;
}
void gf16_xor_jit_uninit_neon(void* scratch) {
	UNUSED(scratch);
}
GF16_XOR_ARM64_DEFINE_BASE_STUBS(neon)
#ifdef PARPAR_INVERT_SUPPORT
void gf16_xor_prepare_neon(void* dst, const void* src, size_t srcLen) {
	UNUSED(dst); UNUSED(src); UNUSED(srcLen);
}
void gf16_xor_finish_neon(void *HEDLEY_RESTRICT dst, size_t len) {
	UNUSED(dst); UNUSED(len);
}
uint16_t gf16_xor16_replace_word_neon(void* data, size_t index, uint16_t newValue) {
	UNUSED(data); UNUSED(index); UNUSED(newValue);
	return 0;
}
GF16_XOR_ARM64_DEFINE_INVERT_STUBS(neon)
#endif
GF_PREPARE_PACKED_FUNCS_STUB(gf16_xor, _neon)
GF_FINISH_PACKED_FUNCS_STUB(gf16_xor, _neon)

#endif /* GF16_XOR_ARM64_ENABLED */
