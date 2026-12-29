#ifndef __GF16_XOR_ARM64_COMMON_H__
#define __GF16_XOR_ARM64_COMMON_H__

#include "gf16_global.h"
#include "gf16_xor.h"
#include "gf16_muladd_multi.h"
#include "gf16_neon_common.h"

#include <stdlib.h>
#include <string.h>
#include <limits.h>

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_WIN32) && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) && (defined(__LP64__) || (defined(UINTPTR_MAX) && UINTPTR_MAX == UINT64_MAX)) && (defined(__GNUC__) || defined(__clang__)) && !defined(PARPAR_SLIM_GF16)
# define GF16_XOR_ARM64_ENABLED 1
# include "arm64_jit.h"
# include <sys/types.h>
# include <unistd.h>
#else
# define GF16_XOR_ARM64_ENABLED 0
#endif

#define GF16_XOR_ARM64_LANES 16
#define GF16_XOR_ARM64_WIDTH 16
#define GF16_XOR_ARM64_STRIDE 256
#define GF16_XOR_ARM64_INTERLEAVE 12
#define GF16_XOR_ARM64_MULTI_REGIONS GF16_XOR_ARM64_INTERLEAVE
#define GF16_XOR_ARM64_PACKED_INTERLEAVE GF16_XOR_ARM64_INTERLEAVE

#if GF16_XOR_ARM64_ENABLED

#define GF16_XOR_ARM64_MODE_SET 1
#define GF16_XOR_ARM64_MODE_APPLY 2
#define GF16_XOR_ARM64_MAX_CODE_WORDS 8192
// Per-worker 2-bank flip-flop JIT cache: 16 MiB total (2 x 8 MiB banks),
// 4,096 entries total (2 x 2,048), 8,192 open-addressed hash slots.
// Demand-paged; sequential cross-thread handoffs (e.g. gfmat_inv coordinator
// <-> worker 0) execute a consumer-side ISB on thread change, single-map
// mprotect failures poison the pool, and Linux dual-map pools guard fork()
// via ownerPid.
#define GF16_XOR_ARM64_CACHE_BANK_ENTRIES 2048
#define GF16_XOR_ARM64_CACHE_ENTRIES (GF16_XOR_ARM64_CACHE_BANK_ENTRIES * 2)
#define GF16_XOR_ARM64_HASH_SIZE 8192
#define GF16_XOR_ARM64_JIT_POOL_SIZE (16 * 1024 * 1024)

struct gf16_xor_arm64_scratch {
	uint16_t nibbleDeps[4][16][GF16_XOR_ARM64_LANES];
};

struct gf16_xor_arm64_cache_entry {
	uint32_t hash;
	uint8_t isMulti;
	uint8_t isContiguous;
	uint8_t mode;
	uint8_t srcCount;
	unsigned srcScale;
	uint16_t coefficients[GF16_XOR_ARM64_MULTI_REGIONS];
	size_t offset;
};

struct gf16_xor_arm64_mutscratch {
	void* jitPage;
	void* jitWritePage; // non-NULL on Linux dual-mapped W+X pools
	size_t jitLen;
	pid_t ownerPid;
	uint8_t jitPoisoned;
	uint64_t lastSyncToken;
	size_t bankSize;
	size_t bankUsed[2];
	unsigned bankCount[2];
	unsigned activeBank;
	uint16_t hashTab[GF16_XOR_ARM64_HASH_SIZE]; // 0 = empty, 1..CACHE_ENTRIES = entries[idx-1]
	struct gf16_xor_arm64_cache_entry entries[GF16_XOR_ARM64_CACHE_ENTRIES];
	uint32_t emitBuf[GF16_XOR_ARM64_MAX_CODE_WORDS];
};

struct gf16_xor_arm64_call_ctx {
	const struct gf16_xor_arm64_scratch* dep;
	struct gf16_xor_arm64_mutscratch* mut;
};

typedef struct {
	uint64_t lo;
	uint64_t hi;
} gf16_xor_arm64_vec;

// Single-TU platform JIT primitives defined in gf16_xor_neon.cpp so Apple's
// PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP registration appears only once.
void* gf16_xor_arm64_jit_alloc_pool(size_t minSize, void** writeOut, size_t* len);
void gf16_xor_arm64_jit_free_pool(void* page, void* writePage, size_t len);
int gf16_xor_arm64_jit_copy(void* page, void* writePage, size_t pageLen, size_t offset, const void* src, size_t len);
uint64_t gf16_xor_arm64_thread_token(void);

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

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_build_masks_with_scratch(
	const struct gf16_xor_arm64_scratch* scratch, uint16_t coefficient, uint16_t masks[GF16_XOR_ARM64_LANES]
) {
	if(!scratch) {
		gf16_xor_arm64_calc_masks(coefficient, masks);
		return;
	}
	const uint16_t* d0 = scratch->nibbleDeps[0][coefficient & 0xfu];
	const uint16_t* d1 = scratch->nibbleDeps[1][(coefficient >> 4) & 0xfu];
	const uint16_t* d2 = scratch->nibbleDeps[2][(coefficient >> 8) & 0xfu];
	const uint16_t* d3 = scratch->nibbleDeps[3][(coefficient >> 12) & 0xfu];
	uint16x8_t lo = veorq_u16(
		veorq_u16(vld1q_u16(d0), vld1q_u16(d1)),
		veorq_u16(vld1q_u16(d2), vld1q_u16(d3))
	);
	uint16x8_t hi = veorq_u16(
		veorq_u16(vld1q_u16(d0 + 8), vld1q_u16(d1 + 8)),
		veorq_u16(vld1q_u16(d2 + 8), vld1q_u16(d3 + 8))
	);
	vst1q_u16(masks, lo);
	vst1q_u16(masks + 8, hi);
}

static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_key_hash(
	uint8_t isMulti, uint8_t isContiguous, uint8_t mode,
	unsigned srcCount, unsigned srcScale, const uint16_t* coefficients
) {
	uint32_t h = 2166136261u;
	h = (h ^ isMulti) * 16777619u;
	h = (h ^ isContiguous) * 16777619u;
	h = (h ^ mode) * 16777619u;
	h = (h ^ srcCount) * 16777619u;
	h = (h ^ srcScale) * 16777619u;
	for(unsigned i=0; i<srcCount; i++) {
		h = (h ^ (coefficients[i] & 0xffu)) * 16777619u;
		h = (h ^ (coefficients[i] >> 8)) * 16777619u;
	}
	return h;
}

static HEDLEY_ALWAYS_INLINE int gf16_xor_arm64_pool_usable(struct gf16_xor_arm64_mutscratch* cache) {
	if(!cache->jitPage || cache->jitPoisoned)
		return 0;
#if !defined(__APPLE__)
	if(cache->jitWritePage && getpid() != cache->ownerPid) {
		// Child inherited parent's MAP_SHARED memfd; poison and fall back without touching parent pool.
		cache->jitPoisoned = 1;
		cache->bankUsed[0] = 0;
		cache->bankUsed[1] = 0;
		cache->bankCount[0] = 0;
		cache->bankCount[1] = 0;
		cache->activeBank = 0;
		memset(cache->hashTab, 0, sizeof(cache->hashTab));
		return 0;
	}
#endif
	return 1;
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_sync_thread(struct gf16_xor_arm64_mutscratch* cache) {
	uint64_t self = gf16_xor_arm64_thread_token();
	if(cache->lastSyncToken != self) {
		__asm__ __volatile__("isb" ::: "memory");
		cache->lastSyncToken = self;
	}
}

static HEDLEY_ALWAYS_INLINE struct gf16_xor_arm64_cache_entry* gf16_xor_arm64_cache_lookup_single(
	struct gf16_xor_arm64_mutscratch* cache, uint32_t hash, uint16_t coefficient, uint8_t mode
) {
	unsigned slot = hash & (GF16_XOR_ARM64_HASH_SIZE - 1);
	while(cache->hashTab[slot]) {
		struct gf16_xor_arm64_cache_entry* e = &cache->entries[cache->hashTab[slot] - 1];
		if(e->hash == hash && !e->isMulti && e->mode == mode && e->coefficients[0] == coefficient)
			return e;
		slot = (slot + 1) & (GF16_XOR_ARM64_HASH_SIZE - 1);
	}
	return NULL;
}

static HEDLEY_ALWAYS_INLINE struct gf16_xor_arm64_cache_entry* gf16_xor_arm64_cache_lookup_multi(
	struct gf16_xor_arm64_mutscratch* cache, uint32_t hash, uint8_t isContiguous,
	unsigned srcCount, const uint16_t* coefficients, unsigned srcScale, uint8_t mode
) {
	unsigned slot = hash & (GF16_XOR_ARM64_HASH_SIZE - 1);
	while(cache->hashTab[slot]) {
		struct gf16_xor_arm64_cache_entry* e = &cache->entries[cache->hashTab[slot] - 1];
		if(e->hash == hash && e->isMulti && e->isContiguous == isContiguous &&
			e->srcCount == srcCount && e->srcScale == srcScale && e->mode == mode) {
			unsigned match = 1;
			for(unsigned srcIndex=0; srcIndex<srcCount; srcIndex++) {
				if(e->coefficients[srcIndex] != coefficients[srcIndex]) {
					match = 0;
					break;
				}
			}
			if(match)
				return e;
		}
		slot = (slot + 1) & (GF16_XOR_ARM64_HASH_SIZE - 1);
	}
	return NULL;
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_cache_flip_bank(struct gf16_xor_arm64_mutscratch* cache) {
	unsigned bank = cache->activeBank ^ 1u;
	cache->activeBank = bank;
	cache->bankUsed[bank] = 0;
	cache->bankCount[bank] = 0;
	memset(cache->hashTab, 0, sizeof(cache->hashTab));
	unsigned keep = bank ^ 1u;
	unsigned keepBase = keep * GF16_XOR_ARM64_CACHE_BANK_ENTRIES;
	for(unsigned i=0; i<cache->bankCount[keep]; i++) {
		unsigned eIdx = keepBase + i;
		unsigned hs = cache->entries[eIdx].hash & (GF16_XOR_ARM64_HASH_SIZE - 1);
		while(cache->hashTab[hs])
			hs = (hs + 1) & (GF16_XOR_ARM64_HASH_SIZE - 1);
		cache->hashTab[hs] = (uint16_t)(eIdx + 1);
	}
}

static HEDLEY_ALWAYS_INLINE void* gf16_xor_arm64_cache_insert(
	struct gf16_xor_arm64_mutscratch* cache, uint32_t hash, uint8_t isMulti, uint8_t isContiguous,
	uint8_t mode, unsigned srcCount, unsigned srcScale, const uint16_t* coefficients,
	size_t codeBytes
) {
	size_t alignedBytes = (codeBytes + 63u) & ~(size_t)63u;
	if(alignedBytes > cache->bankSize)
		return NULL;
	unsigned bank = cache->activeBank;
	if(cache->bankUsed[bank] + alignedBytes > cache->bankSize ||
		cache->bankCount[bank] >= GF16_XOR_ARM64_CACHE_BANK_ENTRIES) {
		gf16_xor_arm64_cache_flip_bank(cache);
		bank = cache->activeBank;
	}
	size_t offset = (size_t)bank * cache->bankSize + cache->bankUsed[bank];
	if(!gf16_xor_arm64_jit_copy(cache->jitPage, cache->jitWritePage, cache->jitLen, offset, cache->emitBuf, codeBytes)) {
#if !defined(__APPLE__)
		if(!cache->jitWritePage)
			cache->jitPoisoned = 1;
#endif
		return NULL;
	}
	cache->lastSyncToken = gf16_xor_arm64_thread_token();
	unsigned idx = bank * GF16_XOR_ARM64_CACHE_BANK_ENTRIES + cache->bankCount[bank]++;
	struct gf16_xor_arm64_cache_entry* e = &cache->entries[idx];
	e->hash = hash;
	e->isMulti = isMulti;
	e->isContiguous = isContiguous;
	e->mode = mode;
	e->srcCount = (uint8_t)srcCount;
	e->srcScale = srcScale;
	memcpy(e->coefficients, coefficients, srcCount * sizeof(uint16_t));
	e->offset = offset;
	unsigned hslot = hash & (GF16_XOR_ARM64_HASH_SIZE - 1);
	while(cache->hashTab[hslot])
		hslot = (hslot + 1) & (GF16_XOR_ARM64_HASH_SIZE - 1);
	cache->hashTab[hslot] = (uint16_t)(idx + 1);
	cache->bankUsed[bank] += alignedBytes;
	return (uint8_t*)cache->jitPage + offset;
}


static HEDLEY_ALWAYS_INLINE gf16_xor_arm64_vec gf16_xor_arm64_load_lane(const uint8_t* src, uint8_t lane) {
	gf16_xor_arm64_vec value;
	value.lo = read64(src + lane*GF16_XOR_ARM64_WIDTH);
	value.hi = read64(src + lane*GF16_XOR_ARM64_WIDTH + 8);
	return value;
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_store_regs(
	uint8_t* dst, const gf16_xor_arm64_vec regs[GF16_XOR_ARM64_LANES]
) {
	for(uint8_t lane=0; lane<GF16_XOR_ARM64_LANES; lane++) {
		write64(dst + lane*GF16_XOR_ARM64_WIDTH, regs[lane].lo);
		write64(dst + lane*GF16_XOR_ARM64_WIDTH + 8, regs[lane].hi);
	}
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_apply_mask_to_reg(
	gf16_xor_arm64_vec* dst, uint16_t mask, const uint8_t* src
) {
	while(mask) {
		uint8_t lane = (uint8_t)__builtin_ctz(mask);
		gf16_xor_arm64_vec srcLane = gf16_xor_arm64_load_lane(src, lane);
		dst->lo ^= srcLane.lo;
		dst->hi ^= srcLane.hi;
		mask &= (uint16_t)(mask - 1);
	}
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_execute_masks(
	const uint16_t masks[GF16_XOR_ARM64_LANES], uint8_t* dst, const uint8_t* src, int apply
) {
	gf16_xor_arm64_vec regs[GF16_XOR_ARM64_LANES];
	for(uint8_t lane=0; lane<GF16_XOR_ARM64_LANES; lane++) {
		if(apply)
			regs[lane] = gf16_xor_arm64_load_lane(dst, lane);
		else
			regs[lane].lo = regs[lane].hi = 0;
		gf16_xor_arm64_apply_mask_to_reg(&regs[lane], masks[lane], src);
	}
	gf16_xor_arm64_store_regs(dst, regs);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_execute_masks_multi_apply(
	unsigned srcCount, const uint16_t masks[][GF16_XOR_ARM64_LANES], uint8_t* dst, const uint8_t* const* srcList
) {
	gf16_xor_arm64_vec regs[GF16_XOR_ARM64_LANES];
	for(uint8_t lane=0; lane<GF16_XOR_ARM64_LANES; lane++)
		regs[lane] = gf16_xor_arm64_load_lane(dst, lane);
	for(unsigned srcIndex=0; srcIndex<srcCount; srcIndex++) {
		for(uint8_t lane=0; lane<GF16_XOR_ARM64_LANES; lane++)
			gf16_xor_arm64_apply_mask_to_reg(&regs[lane], masks[srcIndex][lane], srcList[srcIndex]);
	}
	gf16_xor_arm64_store_regs(dst, regs);
}


static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_add_transformed(
	uint8_t *HEDLEY_RESTRICT dstEnd, const uint8_t *HEDLEY_RESTRICT srcEnd, size_t len, unsigned srcScale
) {
	ASSUME((len & (sizeof(uint8x16_t)*2 - 1)) == 0);
	ASSUME(srcScale == 1);
	for(intptr_t ptr = -(intptr_t)len; ptr; ptr += sizeof(uint8x16_t)*2) {
		uint8x16x2_t dst = vld1q_u8_x2_align(dstEnd + ptr);
		uint8x16x2_t src = _vld1q_u8_x2(srcEnd + ptr*srcScale);
		dst.val[0] = veorq_u8(dst.val[0], src.val[0]);
		dst.val[1] = veorq_u8(dst.val[1], src.val[1]);
		vst1q_u8_x2_align(dstEnd + ptr, dst);
	}
}

#ifdef PARPAR_INVERT_SUPPORT
static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_run_set_blocks(
	void* dst, const void* src, size_t len, const uint16_t masks[GF16_XOR_ARM64_LANES]
) {
	uint8_t* out = (uint8_t*)dst + len;
	const uint8_t* in = (const uint8_t*)src + len;
	for(intptr_t ptr = -(intptr_t)len; ptr; ptr += GF16_XOR_ARM64_STRIDE)
		gf16_xor_arm64_execute_masks(masks, out + ptr, in + ptr, 0);
}
#endif

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_run_apply_blocks(
	void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t len, const uint16_t masks[GF16_XOR_ARM64_LANES]
) {
	uint8_t* out = (uint8_t*)dst + len;
	const uint8_t* in = (const uint8_t*)src + len;
	for(intptr_t ptr = -(intptr_t)len; ptr; ptr += GF16_XOR_ARM64_STRIDE)
		gf16_xor_arm64_execute_masks(masks, out + ptr, in + ptr, 1);
}

static HEDLEY_ALWAYS_INLINE uint16x8_t gf16_xor_arm64_vpopcnt16(uint16x8_t v) {
	return vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(v)));
}

// Emits breadth-first (layer-by-layer) XOR/EOR3 updates across v0..v15 for ILP.

static void gf16_xor_arm64_emit_bfs_apply(
	uint32_t** code, const uint16_t rem[GF16_XOR_ARM64_LANES], const uint8_t regMap[16], int hasSha3
) {
	if(hasSha3) {
		uint8_t laneSrc[GF16_XOR_ARM64_LANES][16];
		uint8_t laneCnt[GF16_XOR_ARM64_LANES];
		unsigned maxCnt = 0;
		for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++) {
			uint16_t m = rem[i];
			unsigned n = 0;
			while(m) {
				unsigned bit = (unsigned)__builtin_ctz(m);
				laneSrc[i][n++] = regMap[bit];
				m &= (uint16_t)(m - 1);
			}
			laneCnt[i] = (uint8_t)n;
			if(n > maxCnt) maxCnt = n;
		}
		for(unsigned pos=0; pos<maxCnt; pos += 2) {
			for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++) {
				unsigned n = laneCnt[i];
				if(pos + 1 < n)
					write32((*code)++, gf16_xor_arm64_emit_eor3_16b(i, i, laneSrc[i][pos], laneSrc[i][pos + 1]));
				else if(pos < n)
					write32((*code)++, gf16_xor_arm64_emit_eor16b(i, i, laneSrc[i][pos]));
			}
		}
	} else {
		uint16_t cur[GF16_XOR_ARM64_LANES];
		memcpy(cur, rem, sizeof(cur));
		for(;;) {
			int any = 0;
			for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++) {
				uint16_t m = cur[i];
				if(m) {
					unsigned bit = (unsigned)__builtin_ctz(m);
					write32((*code)++, gf16_xor_arm64_emit_eor16b(i, i, regMap[bit]));
					cur[i] = (uint16_t)(m & (uint16_t)(m - 1));
					any = 1;
				}
			}
			if(!any) break;
		}
	}
}

#ifdef PARPAR_INVERT_SUPPORT
// Emits XOR tree for `mask` into `dst` (MODE_SET) using register map `regMap`.
static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_emit_set_mask_map(
	uint32_t** code, unsigned dst, uint32_t mask, const uint8_t* regMap
) {
	if(!mask) {
		write32((*code)++, gf16_xor_arm64_emit_eor16b(dst, dst, dst));
		return;
	}
	uint8_t srcLanes[20];
	unsigned srcCount = 0;
	while(mask) {
		unsigned bit = (unsigned)__builtin_ctz(mask);
		srcLanes[srcCount++] = regMap ? regMap[bit] : (uint8_t)(16 + bit);
		mask &= mask - 1;
	}
	if(srcCount == 1) {
		write32((*code)++, gf16_xor_arm64_emit_mov16b(dst, srcLanes[0]));
	} else if(srcCount == 2) {
		write32((*code)++, gf16_xor_arm64_emit_eor16b(dst, srcLanes[0], srcLanes[1]));
	} else if(GF16_XOR_ARM64_USE_SHA3) {
		write32((*code)++, gf16_xor_arm64_emit_eor3_16b(dst, srcLanes[0], srcLanes[1], srcLanes[2]));
		unsigned srcIndex = 3;
		for(; srcIndex+1<srcCount; srcIndex += 2)
			write32((*code)++, gf16_xor_arm64_emit_eor3_16b(dst, dst, srcLanes[srcIndex], srcLanes[srcIndex+1]));
		if(srcIndex < srcCount)
			write32((*code)++, gf16_xor_arm64_emit_eor16b(dst, dst, srcLanes[srcIndex]));
	} else {
		write32((*code)++, gf16_xor_arm64_emit_eor16b(dst, srcLanes[0], srcLanes[1]));
		for(unsigned srcIndex=2; srcIndex<srcCount; srcIndex++)
			write32((*code)++, gf16_xor_arm64_emit_eor16b(dst, dst, srcLanes[srcIndex]));
	}
}

// Zero-peel 3-parent Prim MST for MODE_SET (NEON-vectorized cost search):
// Computes each lane v[u] from scratch, or from 1/2/3 already-finalized destination
// lanes as zero-cost shared intermediates.
static void gf16_xor_arm64_emit_source_set_cse(
	uint32_t** code, unsigned baseReg, unsigned blockOffset, const uint16_t masks16[GF16_XOR_ARM64_LANES]
) {
	for(unsigned lane=0; lane<GF16_XOR_ARM64_LANES; lane += 2)
		write32((*code)++, gf16_xor_arm64_emit_ldpq(16 + lane, 16 + lane + 1, baseReg, blockOffset + lane * GF16_XOR_ARM64_WIDTH));

	const int hasSha3 = GF16_XOR_ARM64_USE_SHA3;
	const uint16x8_t mLo = vld1q_u16(masks16);
	const uint16x8_t mHi = vld1q_u16(masks16 + 8);
	const uint16x8_t vOne = vdupq_n_u16(1);

	ALIGN_TO(16, uint16_t initPop[GF16_XOR_ARM64_LANES]);
	vst1q_u16(initPop, gf16_xor_arm64_vpopcnt16(mLo));
	vst1q_u16(initPop + 8, gf16_xor_arm64_vpopcnt16(mHi));

	ALIGN_TO(16, uint16_t bestCost[GF16_XOR_ARM64_LANES]);
	ALIGN_TO(16, uint16_t alive[GF16_XOR_ARM64_LANES]);
	uint8_t doneList[GF16_XOR_ARM64_LANES];
	unsigned doneCount = 0;
	uint8_t parentCnt[GF16_XOR_ARM64_LANES];
	uint8_t parent1[GF16_XOR_ARM64_LANES];
	uint8_t parent2[GF16_XOR_ARM64_LANES];
	uint8_t parent3[GF16_XOR_ARM64_LANES];
	for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++) {
		unsigned p = initPop[i];
		if(!p)
			bestCost[i] = 1;
		else if(hasSha3)
			bestCost[i] = (uint16_t)(p <= 2 ? 1 : (1 + ((p - 2) >> 1)));
		else
			bestCost[i] = (uint16_t)(p > 1 ? p - 1 : 1);
		alive[i] = 0xffffu;
		parentCnt[i] = 0;
		parent1[i] = 0;
		parent2[i] = 0;
		parent3[i] = 0;
	}
	uint16x8_t vBestLo = vld1q_u16(bestCost);
	uint16x8_t vBestHi = vld1q_u16(bestCost + 8);
	uint16x8_t vAliveLo = vdupq_n_u16(0xffffu);
	uint16x8_t vAliveHi = vdupq_n_u16(0xffffu);

	uint8_t regMap[19];
	for(unsigned i=0; i<16; i++)
		regMap[i] = (uint8_t)(16 + i);

	for(unsigned step=0; step<GF16_XOR_ARM64_LANES; step++) {
		unsigned u = 0;
		unsigned uCost = UINT_MAX;
		for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++) {
			if(alive[i] && bestCost[i] < uCost) {
				uCost = bestCost[i];
				u = i;
			}
		}
		alive[u] = 0;
		if(u < 8) vAliveLo = vld1q_u16(alive);
		else vAliveHi = vld1q_u16(alive + 8);

		if(parentCnt[u] == 0) {
			gf16_xor_arm64_emit_set_mask_map(code, u, masks16[u], NULL);
		} else if(parentCnt[u] == 1) {
			uint8_t p1 = parent1[u];
			uint32_t diff = (uint32_t)(masks16[u] ^ masks16[p1]);
			regMap[16] = p1;
			gf16_xor_arm64_emit_set_mask_map(code, u, diff | (1u << 16), regMap);
		} else if(parentCnt[u] == 2) {
			uint8_t p1 = parent1[u];
			uint8_t p2 = parent2[u];
			uint32_t diff = (uint32_t)(masks16[u] ^ masks16[p1] ^ masks16[p2]);
			regMap[16] = p1;
			regMap[17] = p2;
			gf16_xor_arm64_emit_set_mask_map(code, u, diff | (3u << 16), regMap);
		} else {
			uint8_t p1 = parent1[u];
			uint8_t p2 = parent2[u];
			uint8_t p3 = parent3[u];
			uint32_t diff = (uint32_t)(masks16[u] ^ masks16[p1] ^ masks16[p2] ^ masks16[p3]);
			regMap[16] = p1;
			regMap[17] = p2;
			regMap[18] = p3;
			gf16_xor_arm64_emit_set_mask_map(code, u, diff | (7u << 16), regMap);
		}

		uint16x8_t vMaskU = vdupq_n_u16(masks16[u]);
		uint16x8_t p1Lo = gf16_xor_arm64_vpopcnt16(veorq_u16(vMaskU, mLo));
		uint16x8_t p1Hi = gf16_xor_arm64_vpopcnt16(veorq_u16(vMaskU, mHi));
		uint16x8_t c1Lo = hasSha3 ? vmaxq_u16(vOne, vshrq_n_u16(vaddq_u16(p1Lo, vOne), 1)) : vmaxq_u16(vOne, p1Lo);
		uint16x8_t c1Hi = hasSha3 ? vmaxq_u16(vOne, vshrq_n_u16(vaddq_u16(p1Hi, vOne), 1)) : vmaxq_u16(vOne, p1Hi);
		uint16x8_t imp1Lo = vandq_u16(vcltq_u16(c1Lo, vBestLo), vAliveLo);
		uint16x8_t imp1Hi = vandq_u16(vcltq_u16(c1Hi, vBestHi), vAliveHi);
		if(vmaxvq_u16(vorrq_u16(imp1Lo, imp1Hi))) {
			ALIGN_TO(16, uint16_t c1[GF16_XOR_ARM64_LANES]);
			vst1q_u16(c1, c1Lo);
			vst1q_u16(c1 + 8, c1Hi);
			for(unsigned v=0; v<GF16_XOR_ARM64_LANES; v++) {
				if(alive[v] && c1[v] < bestCost[v]) {
					bestCost[v] = c1[v];
					parentCnt[v] = 1;
					parent1[v] = (uint8_t)u;
				}
			}
			vBestLo = vld1q_u16(bestCost);
			vBestHi = vld1q_u16(bestCost + 8);
		}

		for(unsigned d=0; d<doneCount; d++) {
			uint8_t w = doneList[d];
			uint16_t baseUW = (uint16_t)(masks16[u] ^ masks16[w]);
			uint16x8_t vBase = vdupq_n_u16(baseUW);
			uint16x8_t p2Lo = gf16_xor_arm64_vpopcnt16(veorq_u16(vBase, mLo));
			uint16x8_t p2Hi = gf16_xor_arm64_vpopcnt16(veorq_u16(vBase, mHi));
			uint16x8_t c2Lo = hasSha3 ? vaddq_u16(vshrq_n_u16(p2Lo, 1), vOne) : vaddq_u16(p2Lo, vOne);
			uint16x8_t c2Hi = hasSha3 ? vaddq_u16(vshrq_n_u16(p2Hi, 1), vOne) : vaddq_u16(p2Hi, vOne);
			uint16x8_t imp2Lo = vandq_u16(vcltq_u16(c2Lo, vBestLo), vAliveLo);
			uint16x8_t imp2Hi = vandq_u16(vcltq_u16(c2Hi, vBestHi), vAliveHi);
			if(vmaxvq_u16(vorrq_u16(imp2Lo, imp2Hi))) {
				ALIGN_TO(16, uint16_t c2[GF16_XOR_ARM64_LANES]);
				vst1q_u16(c2, c2Lo);
				vst1q_u16(c2 + 8, c2Hi);
				for(unsigned v=0; v<GF16_XOR_ARM64_LANES; v++) {
					if(alive[v] && c2[v] < bestCost[v]) {
						bestCost[v] = c2[v];
						parentCnt[v] = 2;
						parent1[v] = (uint8_t)u;
						parent2[v] = w;
					}
				}
				vBestLo = vld1q_u16(bestCost);
				vBestHi = vld1q_u16(bestCost + 8);
			}
			if(hasSha3) {
				for(unsigned d2=d+1; d2<doneCount; d2++) {
					uint8_t w2 = doneList[d2];
					uint16x8_t vBase3 = vdupq_n_u16((uint16_t)(baseUW ^ masks16[w2]));
					uint16x8_t p3Lo = gf16_xor_arm64_vpopcnt16(veorq_u16(vBase3, mLo));
					uint16x8_t p3Hi = gf16_xor_arm64_vpopcnt16(veorq_u16(vBase3, mHi));
					uint16x8_t c3Lo = vaddq_u16(vshrq_n_u16(vaddq_u16(p3Lo, vOne), 1), vOne);
					uint16x8_t c3Hi = vaddq_u16(vshrq_n_u16(vaddq_u16(p3Hi, vOne), 1), vOne);
					uint16x8_t imp3Lo = vandq_u16(vcltq_u16(c3Lo, vBestLo), vAliveLo);
					uint16x8_t imp3Hi = vandq_u16(vcltq_u16(c3Hi, vBestHi), vAliveHi);
					if(vmaxvq_u16(vorrq_u16(imp3Lo, imp3Hi))) {
						ALIGN_TO(16, uint16_t c3[GF16_XOR_ARM64_LANES]);
						vst1q_u16(c3, c3Lo);
						vst1q_u16(c3 + 8, c3Hi);
						for(unsigned v=0; v<GF16_XOR_ARM64_LANES; v++) {
							if(alive[v] && c3[v] < bestCost[v]) {
								bestCost[v] = c3[v];
								parentCnt[v] = 3;
								parent1[v] = (uint8_t)u;
								parent2[v] = w;
								parent3[v] = w2;
							}
						}
						vBestLo = vld1q_u16(bestCost);
						vBestHi = vld1q_u16(bestCost + 8);
					}
				}
			}
		}
		doneList[doneCount++] = (uint8_t)u;
	}
}
#endif

// Half-block monotone CSE for MODE_APPLY:
// Scans all non-empty columns (inputs + monotone temps) with direct col[]/oddMask
// updates, zero-mov cross-half/cross-input odd-row carry, and BFS emission.

static void gf16_xor_arm64_emit_half_apply(
	uint32_t** code, unsigned baseReg, unsigned blockOffset, const uint8_t pairOffsets[4],
	uint16_t rem[GF16_XOR_ARM64_LANES], unsigned nInitBits, const uint8_t regMap[16],
	unsigned carryMax, const uint16_t* nextHalfMasks,
	uint16_t* carryDstMasks, uint16_t* carriedRegMaskOut,
	uint8_t* carryRegsOut, unsigned* carryCountOut
) {
	static const uint16_t gtMaskTbl[16][16] = {
		{0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0,0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0,0,0,0,0,0xffff,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0,0,0,0,0,0,0xffff,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0,0,0,0,0,0,0,0xffff,0xffff,0xffff},
		{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0xffff,0xffff},
		{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0xffff},
		{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}
	};

	ASSUME(nInitBits >= 8 && nInitBits <= 11);
	for(unsigned p=0; p<4; p++)
		write32((*code)++, gf16_xor_arm64_emit_ldpq(
			regMap[2 * p], regMap[2 * p + 1], baseReg, blockOffset + pairOffsets[p] * GF16_XOR_ARM64_WIDTH
		));

	const int hasSha3 = GF16_XOR_ARM64_USE_SHA3;
	ALIGN_TO(16, uint16_t col[16]);
	memset(col, 0, sizeof(col));
	uint16_t oddMask = 0;
	for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++) {
		uint16_t r = rem[i];
		if(__builtin_popcount(r) & 1)
			oddMask |= (uint16_t)(1u << i);
		while(r) {
			unsigned b = (unsigned)__builtin_ctz(r);
			col[b] |= (uint16_t)(1u << i);
			r &= (uint16_t)(r - 1);
		}
	}
	uint16_t freeMask = (uint16_t)~((1u << nInitBits) - 1u);

	for(unsigned rnd=0; rnd<12; rnd++) {
		if(!freeMask) {
			for(unsigned b=0; b<16; b++) {
				if(col[b] == 0) { freeMask |= (uint16_t)(1u << b); break; }
			}
			if(!freeMask)
				break;
		}
		unsigned freeSlot = (unsigned)__builtin_ctz(freeMask);

		uint8_t liveIn[16];
		unsigned liveInCnt = 0;
		ALIGN_TO(16, uint16_t inCol[16]);
		memset(inCol, 0, sizeof(inCol));
		for(unsigned b=0; b<16; b++) {
			if(b != freeSlot && col[b]) {
				liveIn[liveInCnt++] = (uint8_t)b;
				inCol[b] = col[b];
			}
		}
		if(liveInCnt < 2)
			break;
		uint16x8_t colLo = vld1q_u16(inCol);
		uint16x8_t colHi = vld1q_u16(inCol + 8);
		ALIGN_TO(16, uint16_t colPop[16]);
		vst1q_u16(colPop, gf16_xor_arm64_vpopcnt16(colLo));
		vst1q_u16(colPop + 8, gf16_xor_arm64_vpopcnt16(colHi));
		uint16x8_t vOdd = vdupq_n_u16(oddMask);

		int bestGain = 0;
		int bestPopRed = 0;
		unsigned bestB1 = 0, bestB2 = 0, bestB3 = 16;

		for(unsigned i1=0; i1<liveInCnt; i1++) {
			unsigned b1 = liveIn[i1];
			int minPop = bestGain + 1;
			if((int)colPop[b1] <= minPop) continue;
			uint16_t c1 = inCol[b1];
			uint16x8_t vc1 = vdupq_n_u16(c1);
			uint16x8_t c12Lo = vandq_u16(vc1, colLo);
			uint16x8_t c12Hi = vandq_u16(vc1, colHi);
			uint16x8_t p12Lo = vandq_u16(gf16_xor_arm64_vpopcnt16(c12Lo), vld1q_u16(gtMaskTbl[b1]));
			uint16x8_t p12Hi = vandq_u16(gf16_xor_arm64_vpopcnt16(c12Hi), vld1q_u16(gtMaskTbl[b1] + 8));
			uint16_t maxP12 = vmaxvq_u16(vmaxq_u16(p12Lo, p12Hi));
			if((int)maxP12 <= minPop) continue;

			ALIGN_TO(16, uint16_t p12[16]);
			vst1q_u16(p12, p12Lo);
			vst1q_u16(p12 + 8, p12Hi);

			if(!hasSha3) {
				for(unsigned i2=i1+1; i2<liveInCnt; i2++) {
					unsigned b2 = liveIn[i2];
					int pop12 = (int)p12[b2];
					int g2 = pop12 - 1;
					if(g2 > bestGain || (g2 == bestGain && pop12 > bestPopRed)) {
						bestGain = g2; bestPopRed = pop12;
						bestB1 = b1; bestB2 = b2; bestB3 = 16;
					}
				}
				continue;
			}

			ALIGN_TO(16, uint16_t o12[16]);
			vst1q_u16(o12, gf16_xor_arm64_vpopcnt16(vandq_u16(c12Lo, vOdd)));
			vst1q_u16(o12 + 8, gf16_xor_arm64_vpopcnt16(vandq_u16(c12Hi, vOdd)));

			for(unsigned i2=i1+1; i2<liveInCnt; i2++) {
				unsigned b2 = liveIn[i2];
				int pop12 = (int)p12[b2];
				if(pop12 <= bestGain + 1) continue;
				int g2 = (int)o12[b2] - 1;
				if(g2 > bestGain || (g2 == bestGain && pop12 > bestPopRed)) {
					bestGain = g2; bestPopRed = pop12;
					bestB1 = b1; bestB2 = b2; bestB3 = 16;
				}
				if(i2 + 1 >= liveInCnt) continue;

				uint16_t c12 = (uint16_t)(c1 & inCol[b2]);
				uint16x8_t vc12 = vdupq_n_u16(c12);
				uint16x8_t p123Lo = vandq_u16(gf16_xor_arm64_vpopcnt16(vandq_u16(vc12, colLo)), vld1q_u16(gtMaskTbl[b2]));
				uint16x8_t p123Hi = vandq_u16(gf16_xor_arm64_vpopcnt16(vandq_u16(vc12, colHi)), vld1q_u16(gtMaskTbl[b2] + 8));
				uint16_t maxP123 = vmaxvq_u16(vmaxq_u16(p123Lo, p123Hi));
				int maxG3 = (int)maxP123 - 1;
				if(maxG3 > bestGain || (maxG3 == bestGain && (int)maxP123 * 2 > bestPopRed)) {
					ALIGN_TO(16, uint16_t p123[16]);
					vst1q_u16(p123, p123Lo);
					vst1q_u16(p123 + 8, p123Hi);
					for(unsigned i3=i2+1; i3<liveInCnt; i3++) {
						unsigned b3 = liveIn[i3];
						if(p123[b3] == maxP123) {
							bestGain = maxG3; bestPopRed = (int)maxP123 * 2;
							bestB1 = b1; bestB2 = b2; bestB3 = b3;
							break;
						}
					}
				}
			}
		}

		if(bestGain <= 0)
			break;

		uint16_t affected;
		uint16_t bestPat;
		uint16_t dstBit = (uint16_t)(1u << freeSlot);
		if(bestB3 < 16) {
			affected = (uint16_t)(col[bestB1] & col[bestB2] & col[bestB3]);
			bestPat = (uint16_t)((1u << bestB1) | (1u << bestB2) | (1u << bestB3));
			col[bestB1] &= (uint16_t)~affected;
			col[bestB2] &= (uint16_t)~affected;
			col[bestB3] &= (uint16_t)~affected;
			write32((*code)++, gf16_xor_arm64_emit_eor3_16b(regMap[freeSlot], regMap[bestB1], regMap[bestB2], regMap[bestB3]));
		} else {
			affected = (uint16_t)(col[bestB1] & col[bestB2]);
			bestPat = (uint16_t)((1u << bestB1) | (1u << bestB2));
			col[bestB1] &= (uint16_t)~affected;
			col[bestB2] &= (uint16_t)~affected;
			oddMask ^= affected;
			write32((*code)++, gf16_xor_arm64_emit_eor16b(regMap[freeSlot], regMap[bestB1], regMap[bestB2]));
		}
		col[freeSlot] = affected;
		freeMask &= (uint16_t)~dstBit;
		uint16_t u = affected;
		while(u) {
			unsigned i = (unsigned)__builtin_ctz(u);
			rem[i] = (uint16_t)((rem[i] ^ bestPat) | dstBit);
			u &= (uint16_t)(u - 1);
		}
	}

#if GF16_XOR_ARM64_USE_SHA3
	if(carryMax && oddMask) {
		uint16_t nextOddMask = 0;
		if(nextHalfMasks) {
			ALIGN_TO(16, uint16_t nextPop[GF16_XOR_ARM64_LANES]);
			vst1q_u16(nextPop, gf16_xor_arm64_vpopcnt16(vld1q_u16(nextHalfMasks)));
			vst1q_u16(nextPop + 8, gf16_xor_arm64_vpopcnt16(vld1q_u16(nextHalfMasks + 8)));
			for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++) {
				if(nextPop[i] & 1u)
					nextOddMask |= (uint16_t)(1u << i);
			}
		}
		uint16_t pickedBits = 0;
		uint16_t carriedRegMask = 0;
		unsigned carryCount = 0;
		uint16x8_t colLo = vld1q_u16(col);
		uint16x8_t colHi = vld1q_u16(col + 8);
		for(unsigned c=0; c<carryMax && oddMask; c++) {
			uint16_t bothMask = (uint16_t)(oddMask & nextOddMask);
			uint16_t oddOnlyMask = (uint16_t)(oddMask & (uint16_t)~nextOddMask);
			uint16x8_t vBoth = vdupq_n_u16(bothMask);
			uint16x8_t vOddOnly = vdupq_n_u16(oddOnlyMask);
			uint16x8_t scLo = vaddq_u16(
				vshlq_n_u16(gf16_xor_arm64_vpopcnt16(vandq_u16(colLo, vBoth)), 2),
				gf16_xor_arm64_vpopcnt16(vandq_u16(colLo, vOddOnly))
			);
			uint16x8_t scHi = vaddq_u16(
				vshlq_n_u16(gf16_xor_arm64_vpopcnt16(vandq_u16(colHi, vBoth)), 2),
				gf16_xor_arm64_vpopcnt16(vandq_u16(colHi, vOddOnly))
			);
			ALIGN_TO(16, uint16_t sc[16]);
			vst1q_u16(sc, scLo);
			vst1q_u16(sc + 8, scHi);
			unsigned bestBit = 0;
			uint16_t bestScore = 0;
			for(unsigned b=0; b<16; b++) {
				if(pickedBits & (1u << b)) continue;
				if(sc[b] > bestScore) { bestScore = sc[b]; bestBit = b; }
			}
			if(bestScore == 0) break;
			pickedBits |= (uint16_t)(1u << bestBit);
			uint8_t physReg = regMap[bestBit];
			carryRegsOut[carryCount] = physReg;
			carriedRegMask |= (uint16_t)(1u << (physReg - 16));
			uint16_t users = (uint16_t)(col[bestBit] & oddMask);
			oddMask &= (uint16_t)~users;
			uint16_t srcBit = (uint16_t)(1u << bestBit);
			uint16_t dstBit = (uint16_t)(1u << (8 + carryCount));
			uint16_t u = users;
			while(u) {
				unsigned i = (unsigned)__builtin_ctz(u);
				rem[i] &= (uint16_t)~srcBit;
				carryDstMasks[i] |= dstBit;
				u &= (uint16_t)(u - 1);
			}
			carryCount++;
		}
		*carriedRegMaskOut = carriedRegMask;
		*carryCountOut = carryCount;
	}
#else
	UNUSED(carryMax); UNUSED(nextHalfMasks); UNUSED(carryDstMasks);
	UNUSED(carriedRegMaskOut); UNUSED(carryRegsOut); UNUSED(carryCountOut);
#endif
	gf16_xor_arm64_emit_bfs_apply(code, rem, regMap, hasSha3);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_split_even_odd_pairs(
	const uint16_t masks16[GF16_XOR_ARM64_LANES],
	uint16_t halfA[GF16_XOR_ARM64_LANES],
	uint16_t halfB[GF16_XOR_ARM64_LANES]
) {
	for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++) {
		uint16_t m = masks16[i];
		halfA[i] = (uint16_t)((m & 0x0003u) | ((m >> 2) & 0x000cu) | ((m >> 4) & 0x0030u) | ((m >> 6) & 0x00c0u));
		halfB[i] = (uint16_t)(((m >> 2) & 0x0003u) | ((m >> 4) & 0x000cu) | ((m >> 6) & 0x0030u) | ((m >> 8) & 0x00c0u));
	}
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_build_half_regmap(
	uint16_t carriedRegMask, const uint8_t* carryRegs, unsigned carryCount, uint8_t regMap[16]
) {
	unsigned nextLoad = 0;
	unsigned nextScratch = 8 + carryCount;
	for(unsigned c=0; c<carryCount; c++)
		regMap[8 + c] = carryRegs[c];
	for(unsigned r=0; r<16; r++) {
		if(carriedRegMask & (1u << r)) continue;
		if(nextLoad < 8)
			regMap[nextLoad++] = (uint8_t)(16 + r);
		else
			regMap[nextScratch++] = (uint8_t)(16 + r);
	}
}

static void gf16_xor_arm64_emit_source_apply(
	uint32_t** code, unsigned baseReg, unsigned blockOffset,
	const uint16_t masks16[GF16_XOR_ARM64_LANES]
) {
	static const uint8_t pairOffsetsA[4] = {0, 4, 8, 12};
	static const uint8_t pairOffsetsB[4] = {2, 6, 10, 14};
	ALIGN_TO(16, uint16_t halfA[GF16_XOR_ARM64_LANES]);
	ALIGN_TO(16, uint16_t halfB[GF16_XOR_ARM64_LANES]);
	gf16_xor_arm64_split_even_odd_pairs(masks16, halfA, halfB);

	uint8_t regMap1[16];
	for(unsigned i=0; i<16; i++)
		regMap1[i] = (uint8_t)(16 + i);
	uint16_t carriedRegMask = 0;
	uint8_t carryRegs[3] = {0, 0, 0};
	unsigned carryCount = 0;
	ALIGN_TO(16, uint16_t carryDstMasks[GF16_XOR_ARM64_LANES]);
	memset(carryDstMasks, 0, sizeof(carryDstMasks));
	gf16_xor_arm64_emit_half_apply(
		code, baseReg, blockOffset, pairOffsetsA, halfA, 8, regMap1,
		3, halfB, carryDstMasks, &carriedRegMask, carryRegs, &carryCount
	);
	for(unsigned i=0; i<GF16_XOR_ARM64_LANES; i++)
		halfB[i] |= carryDstMasks[i];
	uint8_t regMap2[16];
	gf16_xor_arm64_build_half_regmap(carriedRegMask, carryRegs, carryCount, regMap2);
	gf16_xor_arm64_emit_half_apply(
		code, baseReg, blockOffset, pairOffsetsB, halfB, 8 + carryCount, regMap2,
		0, NULL, NULL, NULL, NULL, NULL
	);
}

static HEDLEY_ALWAYS_INLINE int gf16_xor_arm64_stride_scale(unsigned srcScale, unsigned* scaledStride) {
	if(srcScale > UINT_MAX / GF16_XOR_ARM64_STRIDE)
		return 0;
	*scaledStride = GF16_XOR_ARM64_STRIDE * srcScale;
	return 1;
}

static HEDLEY_ALWAYS_INLINE void* gf16_xor_arm64_get_single_jit(
	const struct gf16_xor_arm64_scratch* scratch, struct gf16_xor_arm64_mutscratch* cache,
	uint16_t coefficient, uint8_t mode
) {
	if(!gf16_xor_arm64_pool_usable(cache))
		return NULL;
	uint32_t hash = gf16_xor_arm64_key_hash(0, 0, mode, 1, 1, &coefficient);
	struct gf16_xor_arm64_cache_entry* e = gf16_xor_arm64_cache_lookup_single(cache, hash, coefficient, mode);
	if(e) {
		gf16_xor_arm64_sync_thread(cache);
		return (uint8_t*)cache->jitPage + e->offset;
	}

	uint16_t masks[GF16_XOR_ARM64_LANES];
	gf16_xor_arm64_build_masks_with_scratch(scratch, coefficient, masks);
	int apply = (mode == GF16_XOR_ARM64_MODE_APPLY);

	uint32_t* code = cache->emitBuf;
	uint32_t* codeLimit = cache->emitBuf + GF16_XOR_ARM64_MAX_CODE_WORDS - 64;
	gf16_xor_arm64_emit_save_preserved(&code, 0);
	while(((code - cache->emitBuf) & 15) != 0)
		write32(code++, ARM64_JIT_NOP);
	uint32_t* loop = code;
	if(apply) {
		for(unsigned lane=0; lane<GF16_XOR_ARM64_LANES; lane += 2)
			write32(code++, gf16_xor_arm64_emit_ldpq(lane, lane+1, 0, lane*GF16_XOR_ARM64_WIDTH));
		gf16_xor_arm64_emit_source_apply(&code, 1, 0, masks);
	}
#ifdef PARPAR_INVERT_SUPPORT
	else {
		gf16_xor_arm64_emit_source_set_cse(&code, 1, 0, masks);
	}
#endif
	if(code > codeLimit)
		return NULL;
	for(unsigned lane=0; lane<GF16_XOR_ARM64_LANES; lane += 2)
		write32(code++, gf16_xor_arm64_emit_stpq(lane, lane+1, 0, lane*GF16_XOR_ARM64_WIDTH));
	write32(code++, gf16_xor_arm64_emit_add_imm(0, 0, GF16_XOR_ARM64_STRIDE));
	write32(code++, gf16_xor_arm64_emit_add_imm(1, 1, GF16_XOR_ARM64_STRIDE));
	write32(code++, gf16_xor_arm64_emit_subs_imm(2, 2, GF16_XOR_ARM64_STRIDE));
	int32_t branchOffset = (int32_t)(loop - code);
	write32(code++, gf16_xor_arm64_emit_b_cond(branchOffset, 1));
	gf16_xor_arm64_emit_restore_preserved(&code, 0);
	write32(code++, ARM64_JIT_RET);

	size_t codeBytes = (size_t)((uint8_t*)code - (uint8_t*)cache->emitBuf);
	ASSUME(codeBytes <= sizeof(cache->emitBuf));
	return gf16_xor_arm64_cache_insert(cache, hash, 0, 0, mode, 1, 1, &coefficient, codeBytes);
}

#if GF16_XOR_ARM64_USE_SHA3
static void gf16_xor_arm64_emit_full16_apply(
	uint32_t** code, unsigned baseReg, unsigned blockOffset,
	uint16_t rem[GF16_XOR_ARM64_LANES],
	unsigned carryCountIn, uint16_t carriedRegMaskIn,
	const uint8_t carryRegsIn[2], const uint16_t carryUsersIn[2],
	int allowCarryOut, const uint16_t* nextMasks,
	unsigned* carryCountOut, uint16_t* carriedRegMaskOut,
	uint8_t carryRegsOut[2], uint16_t carryUsersOut[2]
);
#endif

static size_t gf16_xor_arm64_compile_multi_apply(
	const struct gf16_xor_arm64_scratch* scratch, struct gf16_xor_arm64_mutscratch* cache,
	unsigned srcCount, const uint16_t* coefficients, unsigned srcScale, uint8_t isContiguous
) {
	unsigned scaledStride;
	if(!gf16_xor_arm64_stride_scale(srcScale, &scaledStride))
		return 0;

	ALIGN_TO(16, uint16_t masks[GF16_XOR_ARM64_MULTI_REGIONS][GF16_XOR_ARM64_LANES]);
	unsigned numBaseRegs = isContiguous ? ((srcCount + 3) >> 2) : srcCount;
	int saveX19X20 = !isContiguous && srcCount > 14;
	for(unsigned srcIndex=0; srcIndex<srcCount; srcIndex++)
		gf16_xor_arm64_build_masks_with_scratch(scratch, coefficients[srcIndex], masks[srcIndex]);

	uint32_t* code = cache->emitBuf;
	uint32_t* codeLimit = cache->emitBuf + GF16_XOR_ARM64_MAX_CODE_WORDS - 64;
	gf16_xor_arm64_emit_save_preserved(&code, saveX19X20);
	if(isContiguous) {
		write32(code++, gf16_xor_arm64_emit_ldr64(9, 1, 0));
		for(unsigned g=1; g<numBaseRegs; g++)
			write32(code++, gf16_xor_arm64_emit_add_imm(9 + g, 9, g * 4 * GF16_XOR_ARM64_STRIDE));
	} else {
		for(unsigned srcIndex=0; srcIndex<srcCount; srcIndex++)
			write32(code++, gf16_xor_arm64_emit_ldr64(gf16_xor_arm64_multi_src_reg(srcIndex), 1, srcIndex * sizeof(void*)));
	}
	write32(code++, gf16_xor_arm64_emit_movz64(8, (uint16_t)(scaledStride & 0xffffu), 0));
	if(scaledStride >> 16)
		write32(code++, gf16_xor_arm64_emit_movk64(8, (uint16_t)((scaledStride >> 16) & 0xffffu), 1));

	while(((code - cache->emitBuf) & 15) != 0)
		write32(code++, ARM64_JIT_NOP);
	uint32_t* loop = code;
	for(unsigned lane=0; lane<GF16_XOR_ARM64_LANES; lane += 2)
		write32(code++, gf16_xor_arm64_emit_ldpq(lane, lane+1, 0, lane*GF16_XOR_ARM64_WIDTH));

#if GF16_XOR_ARM64_USE_SHA3
	{
		unsigned carryCount = 0;
		uint16_t carriedRegMask = 0;
		uint8_t carryRegs[2] = {0, 0};
		uint16_t carryUsers[2] = {0, 0};
		for(unsigned srcIndex=0; srcIndex<srcCount; srcIndex++) {
			if(code + 260 > codeLimit)
				return 0;
			unsigned baseReg = isContiguous ? (9 + (srcIndex >> 2)) : gf16_xor_arm64_multi_src_reg(srcIndex);
			unsigned blockOffset = isContiguous ? ((srcIndex & 3) * GF16_XOR_ARM64_STRIDE) : 0;
			ALIGN_TO(16, uint16_t rem[GF16_XOR_ARM64_LANES]);
			memcpy(rem, masks[srcIndex], sizeof(rem));
			unsigned nextCarryCount = 0;
			uint16_t nextCarriedRegMask = 0;
			uint8_t nextCarryRegs[2] = {0, 0};
			uint16_t nextCarryUsers[2] = {0, 0};
			int hasNext = (srcIndex + 1 < srcCount);
			gf16_xor_arm64_emit_full16_apply(
				&code, baseReg, blockOffset, rem,
				carryCount, carriedRegMask, carryRegs, carryUsers,
				hasNext, hasNext ? masks[srcIndex + 1] : NULL,
				&nextCarryCount, &nextCarriedRegMask, nextCarryRegs, nextCarryUsers
			);
			if(!isContiguous || (srcIndex & 3) == 3 || srcIndex + 1 == srcCount)
				write32(code++, gf16_xor_arm64_emit_add_reg64(baseReg, baseReg, 8));
			carryCount = nextCarryCount;
			carriedRegMask = nextCarriedRegMask;
			carryRegs[0] = nextCarryRegs[0];
			carryRegs[1] = nextCarryRegs[1];
			carryUsers[0] = nextCarryUsers[0];
			carryUsers[1] = nextCarryUsers[1];
		}
	}
#else
	{
		static const uint8_t pairOffsets[2][4] = {
			{0, 4, 8, 12},
			{2, 6, 10, 14}
		};
		static const uint8_t regMap[16] = {
			16, 17, 18, 19, 20, 21, 22, 23,
			24, 25, 26, 27, 28, 29, 30, 31
		};
		const unsigned totalHalves = srcCount * 2;
		ALIGN_TO(16, uint16_t halfMasks[2 * GF16_XOR_ARM64_MULTI_REGIONS][GF16_XOR_ARM64_LANES]);
		for(unsigned idx=0; idx<srcCount; idx++)
			gf16_xor_arm64_split_even_odd_pairs(masks[idx], halfMasks[2 * idx], halfMasks[2 * idx + 1]);

		for(unsigned h=0; h<totalHalves; h++) {
			if(code + 180 > codeLimit)
				return 0;
			unsigned srcIndex = h >> 1;
			unsigned baseReg = isContiguous ? (9 + (srcIndex >> 2)) : gf16_xor_arm64_multi_src_reg(srcIndex);
			unsigned blockOffset = isContiguous ? ((srcIndex & 3) * GF16_XOR_ARM64_STRIDE) : 0;
			ALIGN_TO(16, uint16_t rem[GF16_XOR_ARM64_LANES]);
			memcpy(rem, halfMasks[h], sizeof(rem));
			gf16_xor_arm64_emit_half_apply(
				&code, baseReg, blockOffset, pairOffsets[h & 1], rem, 8, regMap,
				0, NULL, NULL, NULL, NULL, NULL
			);
			if((h & 1) && (!isContiguous || (srcIndex & 3) == 3 || srcIndex + 1 == srcCount))
				write32(code++, gf16_xor_arm64_emit_add_reg64(baseReg, baseReg, 8));
		}
	}
#endif

	for(unsigned lane=0; lane<GF16_XOR_ARM64_LANES; lane += 2)
		write32(code++, gf16_xor_arm64_emit_stpq(lane, lane+1, 0, lane*GF16_XOR_ARM64_WIDTH));
	write32(code++, gf16_xor_arm64_emit_add_imm(0, 0, GF16_XOR_ARM64_STRIDE));
	write32(code++, gf16_xor_arm64_emit_subs_imm(2, 2, GF16_XOR_ARM64_STRIDE));
	int32_t branchOffset = (int32_t)(loop - code);
	write32(code++, gf16_xor_arm64_emit_b_cond(branchOffset, 1));
	gf16_xor_arm64_emit_restore_preserved(&code, saveX19X20);
	write32(code++, ARM64_JIT_RET);

	size_t codeBytes = (size_t)((uint8_t*)code - (uint8_t*)cache->emitBuf);
	ASSUME(codeBytes <= sizeof(cache->emitBuf));
	return codeBytes;
}

static HEDLEY_ALWAYS_INLINE void* gf16_xor_arm64_get_multi_jit(
	const struct gf16_xor_arm64_scratch* scratch, struct gf16_xor_arm64_mutscratch* cache,
	unsigned srcCount, const uint16_t* coefficients, unsigned srcScale, uint8_t isContiguous
) {
	if(!gf16_xor_arm64_pool_usable(cache) || srcCount == 0 || srcCount > GF16_XOR_ARM64_MULTI_REGIONS)
		return NULL;
	uint32_t hash = gf16_xor_arm64_key_hash(1, isContiguous, GF16_XOR_ARM64_MODE_APPLY, srcCount, srcScale, coefficients);
	struct gf16_xor_arm64_cache_entry* e = gf16_xor_arm64_cache_lookup_multi(
		cache, hash, isContiguous, srcCount, coefficients, srcScale, GF16_XOR_ARM64_MODE_APPLY
	);
	if(e) {
		gf16_xor_arm64_sync_thread(cache);
		return (uint8_t*)cache->jitPage + e->offset;
	}

	size_t codeBytes = gf16_xor_arm64_compile_multi_apply(
		scratch, cache, srcCount, coefficients, srcScale, isContiguous
	);
	if(!codeBytes)
		return NULL;
	return gf16_xor_arm64_cache_insert(
		cache, hash, 1, isContiguous, GF16_XOR_ARM64_MODE_APPLY, srcCount, srcScale, coefficients, codeBytes
	);
}

// Zero-byte-transpose bit-plane layout (256 B = 16 lanes x 16 bytes).

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_muladd_single(
	const struct gf16_xor_arm64_scratch* depScratch,
	void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src,
	size_t len, uint16_t coefficient, struct gf16_xor_arm64_mutscratch* cache
) {
	if(len == 0 || coefficient == 0)
		return;
	if(cache) {
		void* fn = gf16_xor_arm64_get_single_jit(depScratch, cache, coefficient, GF16_XOR_ARM64_MODE_APPLY);
		if(fn) {
			gf16_xor_arm64_call_single((gf16_xor_arm64_jit_single_fn)fn, dst, src, len);
			return;
		}
	}
	uint16_t masks[GF16_XOR_ARM64_LANES];
	gf16_xor_arm64_build_masks_with_scratch(depScratch, coefficient, masks);
	gf16_xor_arm64_run_apply_blocks(dst, src, len, masks);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_muladd_x(
	const void *HEDLEY_RESTRICT ctxPtr,
	GF16_BLKMAC_SRCDSTLIST,
	size_t len, const uint16_t *HEDLEY_RESTRICT coefficients,
	const int doPrefetch, const char* _pf
) {
	const struct gf16_xor_arm64_call_ctx* ctx = (const struct gf16_xor_arm64_call_ctx*)ctxPtr;
	const struct gf16_xor_arm64_scratch* depScratch = ctx->dep;
	struct gf16_xor_arm64_mutscratch* cache = ctx->mut;
	GF16_BLKMAC_SRCDST_UNUSED(GF16_XOR_ARM64_MULTI_REGIONS, 1);
	UNUSED(dstScale); UNUSED(doPrefetch); UNUSED(_pf);
	if(len == 0)
		return;
	uint8_t *HEDLEY_RESTRICT _dst = _dst1;
	const uint8_t* srcList[GF16_XOR_ARM64_MULTI_REGIONS] = {
		_src1, _src2, _src3, _src4, _src5, _src6, _src7, _src8
#if GF16_XOR_ARM64_MULTI_REGIONS >= 12
		, _src9, _src10, _src11, _src12
#endif
#if GF16_XOR_ARM64_MULTI_REGIONS >= 16
		, _src13, _src14, _src15, _src16
#endif
	};

	unsigned addIndices[GF16_XOR_ARM64_MULTI_REGIONS];
	unsigned addCount = 0;
	uint16_t activeCoefficients[GF16_XOR_ARM64_MULTI_REGIONS];
	unsigned activeIndices[GF16_XOR_ARM64_MULTI_REGIONS];
	unsigned activeCount = 0;
	for(int srcIndex=0; srcIndex<srcCount; srcIndex++) {
		if(!coefficients[srcIndex])
			continue;
		if(srcScale == 1 && coefficients[srcIndex] == 1) {
			addIndices[addCount++] = (unsigned)srcIndex;
			continue;
		}
		activeCoefficients[activeCount] = coefficients[srcIndex];
		activeIndices[activeCount] = (unsigned)srcIndex;
		activeCount++;
	}

	if(addCount && activeCount) {
		for(unsigned addIndex=0; addIndex<addCount; addIndex++) {
			activeCoefficients[activeCount] = 1;
			activeIndices[activeCount] = addIndices[addIndex];
			activeCount++;
		}
		addCount = 0;
	}

	if(addCount) {
		for(unsigned addIndex=0; addIndex<addCount; addIndex++)
			gf16_xor_arm64_add_transformed(_dst, srcList[addIndices[addIndex]], len, srcScale);
	}

	if(cache && activeCount) {
		if(cache->jitPage && !cache->jitPoisoned) {
			uint8_t* dstBase = _dst - len;
			const uint8_t* baseSrcList[GF16_XOR_ARM64_MULTI_REGIONS];
			uint8_t isContiguous = (activeCount >= 2 && srcScale > 1);
			for(unsigned i=0; i<activeCount; i++) {
				baseSrcList[i] = srcList[activeIndices[i]] - len*srcScale;
				if(isContiguous && i > 0 && baseSrcList[i] != baseSrcList[0] + (size_t)i * GF16_XOR_ARM64_STRIDE)
					isContiguous = 0;
			}
			void* fn = gf16_xor_arm64_get_multi_jit(depScratch, cache, activeCount, activeCoefficients, srcScale, isContiguous);
			if(fn) {
				gf16_xor_arm64_call_multi((gf16_xor_arm64_jit_multi_fn)fn, dstBase, baseSrcList, len);
				return;
			}
		}
		if(srcScale == 1) {
			uint8_t* dstBase = _dst - len;
			for(unsigned srcIndex=0; srcIndex<activeCount; srcIndex++) {
				gf16_xor_arm64_muladd_single(
					depScratch,
					dstBase,
					srcList[activeIndices[srcIndex]] - len,
					len,
					activeCoefficients[srcIndex],
					cache
				);
			}
			return;
		}
	}

	if(!activeCount)
		return;

	uint16_t activeMasks[GF16_XOR_ARM64_MULTI_REGIONS][GF16_XOR_ARM64_LANES];
	for(unsigned activeIndex=0; activeIndex<activeCount; activeIndex++)
		gf16_xor_arm64_build_masks_with_scratch(depScratch, activeCoefficients[activeIndex], activeMasks[activeIndex]);

	for(intptr_t ptr = -(intptr_t)len; ptr; ptr += GF16_XOR_ARM64_STRIDE) {
		uint8_t* dst = _dst + ptr;
		const uint8_t* blockSrcList[GF16_XOR_ARM64_MULTI_REGIONS];
		for(unsigned srcIndex=0; srcIndex<activeCount; srcIndex++)
			blockSrcList[srcIndex] = srcList[activeIndices[srcIndex]] + ptr*srcScale;
		gf16_xor_arm64_execute_masks_multi_apply(activeCount, activeMasks, dst, blockSrcList);
	}
}


#define GF16_XOR_ARM64_DEFINE_BASE_FUNCS(SUFFIX) \
void gf16_xor_jit_muladd_##SUFFIX(const void *HEDLEY_RESTRICT scratch, void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t len, uint16_t coefficient, void *HEDLEY_RESTRICT mutScratch) { \
	gf16_xor_arm64_muladd_single((const struct gf16_xor_arm64_scratch*)scratch, dst, src, len, coefficient, (struct gf16_xor_arm64_mutscratch*)mutScratch); \
} \
void gf16_xor_jit_blkmac_packed_##SUFFIX(const void *HEDLEY_RESTRICT scratch, unsigned packedRegions, unsigned regions, unsigned dstRegions, void *HEDLEY_RESTRICT dst, const void* HEDLEY_RESTRICT src, size_t len, const uint16_t *HEDLEY_RESTRICT coefficients, void *HEDLEY_RESTRICT mutScratch) { \
	struct gf16_xor_arm64_call_ctx ctx; \
	ctx.dep = (const struct gf16_xor_arm64_scratch*)scratch; \
	ctx.mut = (struct gf16_xor_arm64_mutscratch*)mutScratch; \
	gf16_blkmac_packed_xout(&ctx, &gf16_xor_arm64_muladd_x, GF16_XOR_ARM64_MULTI_REGIONS, packedRegions, regions, 1, dstRegions, dst, src, len, GF16_XOR_ARM64_STRIDE, coefficients); \
}

#define GF16_XOR_ARM64_DEFINE_INVERT_FUNCS(SUFFIX) \
void gf16_xor_jit_mul_##SUFFIX(const void *HEDLEY_RESTRICT scratch, void* dst, const void* src, size_t len, uint16_t coefficient, void *HEDLEY_RESTRICT mutScratch) { \
	if(len == 0) \
		return; \
	if(coefficient == 0) { \
		memset(dst, 0, len); \
		return; \
	} \
	const struct gf16_xor_arm64_scratch* depScratch = (const struct gf16_xor_arm64_scratch*)scratch; \
	if(mutScratch) { \
		struct gf16_xor_arm64_mutscratch* cache = (struct gf16_xor_arm64_mutscratch*)mutScratch; \
		void* fn = gf16_xor_arm64_get_single_jit(depScratch, cache, coefficient, GF16_XOR_ARM64_MODE_SET); \
		if(fn) { \
			gf16_xor_arm64_call_single((gf16_xor_arm64_jit_single_fn)fn, dst, src, len); \
			return; \
		} \
	} \
	uint16_t masks[GF16_XOR_ARM64_LANES]; \
	gf16_xor_arm64_build_masks_with_scratch(depScratch, coefficient, masks); \
	gf16_xor_arm64_run_set_blocks(dst, src, len, masks); \
} \
void gf16_xor_jit_muladd_multi_##SUFFIX(const void *HEDLEY_RESTRICT scratch, unsigned regions, size_t offset, void *HEDLEY_RESTRICT dst, const void* const*HEDLEY_RESTRICT src, size_t len, const uint16_t *HEDLEY_RESTRICT coefficients, void *HEDLEY_RESTRICT mutScratch) { \
	struct gf16_xor_arm64_call_ctx ctx; \
	ctx.dep = (const struct gf16_xor_arm64_scratch*)scratch; \
	ctx.mut = (struct gf16_xor_arm64_mutscratch*)mutScratch; \
	gf16_muladd_multi(&ctx, &gf16_xor_arm64_muladd_x, GF16_XOR_ARM64_MULTI_REGIONS, regions, offset, dst, src, len, coefficients); \
} \
void gf16_xor_jit_muladd_multi_stridepf_##SUFFIX(const void *HEDLEY_RESTRICT scratch, unsigned regions, size_t srcStride, void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t len, const uint16_t *HEDLEY_RESTRICT coefficients, void *HEDLEY_RESTRICT mutScratch, const void* prefetch) { \
	struct gf16_xor_arm64_call_ctx ctx; \
	ctx.dep = (const struct gf16_xor_arm64_scratch*)scratch; \
	ctx.mut = (struct gf16_xor_arm64_mutscratch*)mutScratch; \
	gf16_muladd_multi_stridepf(&ctx, &gf16_xor_arm64_muladd_x, GF16_XOR_ARM64_MULTI_REGIONS, regions, srcStride, dst, src, len, coefficients, 0, prefetch); \
}

#else /* !GF16_XOR_ARM64_ENABLED */

#define GF16_XOR_ARM64_DEFINE_BASE_STUBS(SUFFIX) \
void gf16_xor_jit_muladd_##SUFFIX(const void *HEDLEY_RESTRICT scratch, void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t len, uint16_t coefficient, void *HEDLEY_RESTRICT mutScratch) { \
	UNUSED(scratch); UNUSED(dst); UNUSED(src); UNUSED(len); UNUSED(coefficient); UNUSED(mutScratch); \
} \
void gf16_xor_jit_blkmac_packed_##SUFFIX(const void *HEDLEY_RESTRICT scratch, unsigned packedRegions, unsigned regions, unsigned dstRegions, void *HEDLEY_RESTRICT dst, const void* HEDLEY_RESTRICT src, size_t len, const uint16_t *HEDLEY_RESTRICT coefficients, void *HEDLEY_RESTRICT mutScratch) { \
	UNUSED(scratch); UNUSED(packedRegions); UNUSED(regions); UNUSED(dstRegions); UNUSED(dst); UNUSED(src); UNUSED(len); UNUSED(coefficients); UNUSED(mutScratch); \
}

#define GF16_XOR_ARM64_DEFINE_INVERT_STUBS(SUFFIX) \
void gf16_xor_jit_mul_##SUFFIX(const void *HEDLEY_RESTRICT scratch, void* dst, const void* src, size_t len, uint16_t coefficient, void *HEDLEY_RESTRICT mutScratch) { \
	UNUSED(scratch); UNUSED(dst); UNUSED(src); UNUSED(len); UNUSED(coefficient); UNUSED(mutScratch); \
} \
void gf16_xor_jit_muladd_multi_##SUFFIX(const void *HEDLEY_RESTRICT scratch, unsigned regions, size_t offset, void *HEDLEY_RESTRICT dst, const void* const*HEDLEY_RESTRICT src, size_t len, const uint16_t *HEDLEY_RESTRICT coefficients, void *HEDLEY_RESTRICT mutScratch) { \
	UNUSED(scratch); UNUSED(regions); UNUSED(offset); UNUSED(dst); UNUSED(src); UNUSED(len); UNUSED(coefficients); UNUSED(mutScratch); \
} \
void gf16_xor_jit_muladd_multi_stridepf_##SUFFIX(const void *HEDLEY_RESTRICT scratch, unsigned regions, size_t srcStride, void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t len, const uint16_t *HEDLEY_RESTRICT coefficients, void *HEDLEY_RESTRICT mutScratch, const void* prefetch) { \
	UNUSED(scratch); UNUSED(regions); UNUSED(srcStride); UNUSED(dst); UNUSED(src); UNUSED(len); UNUSED(coefficients); UNUSED(mutScratch); UNUSED(prefetch); \
}

#endif /* GF16_XOR_ARM64_ENABLED */
#endif /* __GF16_XOR_ARM64_COMMON_H__ */
