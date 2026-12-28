
#define _GF16_XORJIT_COPY_ALIGN 32
#include "gf16_xor_common.h"
#undef _GF16_XORJIT_COPY_ALIGN
#include <string.h>
#include <stdlib.h>

#if defined(__AVX2__) && defined(PLATFORM_AMD64)
int gf16_xor_available_avx2 = 1;
#else
int gf16_xor_available_avx2 = 0;
#endif


#if defined(__AVX2__) && defined(PLATFORM_AMD64)

#define XORDEP_AVX_XOR_OPTIMAL 1
#define XOR256_SINGLE_MAX_CODE 2048u
#define XOR256_MAX_PROBES 32
#define XOR256_TABLE_SIZE 32768
#define XOR256_POOL_SIZE (16u * 1024u * 1024u)

struct gf16_xor256_entry {
	uint32_t key;    /* (coeff) | (mode << 16) | (pf << 18) | (1u << 31) */
	uint32_t offset; /* 0 = empty, else (byte offset in pool + 1) */
};

struct gf16_xor256_shared_scratch {
	struct gf16_xor_scratch base; /* must be first */
	jit_wx_pair* pool;
	size_t used;
	uint32_t lock;
	struct gf16_xor256_entry table[XOR256_TABLE_SIZE];
};

static HEDLEY_ALWAYS_INLINE void xor256_lock(uint32_t* lock) {
	while(__atomic_test_and_set(lock, __ATOMIC_ACQUIRE)) {
		_mm_pause();
	}
}

static HEDLEY_ALWAYS_INLINE void xor256_unlock(uint32_t* lock) {
	__atomic_clear(lock, __ATOMIC_RELEASE);
}

static HEDLEY_ALWAYS_INLINE uint32_t xor256_tzcnt16(uint16_t v) {
#if defined(__GNUC__) || defined(__clang__)
	return (uint32_t)__builtin_ctz(v);
#else
	uint32_t c = 0;
	while((v & 1) == 0) { v >>= 1; c++; }
	return c;
#endif
}

static inline uint8_t xor_write_avx_load_dep_mask(uint8_t* HEDLEY_RESTRICT* jitptr, uint8_t dstReg, uint16_t mask, int allowZeroCopy) {
	if(mask == 0) return dstReg;
	uint32_t first = xor256_tzcnt16(mask);
	mask &= (uint16_t)(mask - 1);
	if(mask == 0 && allowZeroCopy && first >= 3) {
		return (uint8_t)first;
	}
	if(first < 3) {
		*jitptr += _jit_vmovdqa_load(*jitptr, dstReg, AX, (int32_t)first * 32 - 128);
	} else {
		*jitptr += _jit_vmovdqa(*jitptr, dstReg, (uint_fast8_t)first);
	}
	while(mask) {
		uint32_t b = xor256_tzcnt16(mask);
		mask &= (uint16_t)(mask - 1);
		if(b < 3) {
			*jitptr += _jit_vpxor_m(*jitptr, dstReg, dstReg, AX, (int32_t)b * 32 - 128);
		} else {
			*jitptr += _jit_vpxor_r(*jitptr, dstReg, dstReg, (uint_fast8_t)b);
		}
	}
	return dstReg;
}

static inline void xor_write_avx_xor_dep_mask(uint8_t* HEDLEY_RESTRICT* jitptr, uint8_t dstReg, uint16_t mask) {
	while(mask) {
		uint32_t b = xor256_tzcnt16(mask);
		mask &= (uint16_t)(mask - 1);
		if(b < 3) {
			*jitptr += _jit_vpxor_m(*jitptr, dstReg, dstReg, AX, (int32_t)b * 32 - 128);
		} else {
			*jitptr += _jit_vpxor_r(*jitptr, dstReg, dstReg, (uint_fast8_t)b);
		}
	}
}

static inline void* xor_write_jit_avx(const void *HEDLEY_RESTRICT _scratch, uint8_t *HEDLEY_RESTRICT jitptr, uint16_t val, const int mode, const int prefetch) {
	const struct gf16_xor_scratch *HEDLEY_RESTRICT scratch = (const struct gf16_xor_scratch*)_scratch;

	__m256i depmask = _mm256_load_si256((const __m256i*)scratch->deps + (val & 0xf)*4);
	depmask = _mm256_xor_si256(depmask,
		_mm256_load_si256((const __m256i*)(scratch->deps + ((val << 3) & 0x780)) + 1)
	);
	depmask = _mm256_xor_si256(depmask,
		_mm256_load_si256((const __m256i*)(scratch->deps + ((val >> 1) & 0x780)) + 2)
	);
	depmask = _mm256_xor_si256(depmask,
		_mm256_load_si256((const __m256i*)(scratch->deps + ((val >> 5) & 0x780)) + 3)
	);

	ALIGN_TO(16, uint16_t d1[8]);
	ALIGN_TO(16, uint16_t d2[8]);
	_mm_store_si128((__m128i*)d1, _mm256_castsi256_si128(depmask));
	_mm_store_si128((__m128i*)d2, _mm256_extracti128_si256(depmask, 1));

	if(prefetch) {
		jitptr += _jit_add_i(jitptr, SI, 256);
		jitptr += _jit_prefetch_m(jitptr, (uint_fast8_t)prefetch, SI, -128);
		jitptr += _jit_prefetch_m(jitptr, (uint_fast8_t)prefetch, SI, -64);
		jitptr += _jit_prefetch_m(jitptr, (uint_fast8_t)prefetch, SI, 0);
		jitptr += _jit_prefetch_m(jitptr, (uint_fast8_t)prefetch, SI, 64);
	}

	if(mode == XORDEP_JIT_MODE_MULADD) {
		for(unsigned bit=0; bit<8; bit++) {
			int32_t destOffs = (int32_t)(bit << 6) - 128;
			int32_t destOffs2 = destOffs + 32;
			uint16_t m1 = d1[bit];
			uint16_t m2 = d2[bit];
			uint16_t common = m1 & m2;
			m1 &= (uint16_t)~common;
			m2 &= (uint16_t)~common;

			/* Seed ymm0 / ymm1 with dst load, fusing first reg bit when available */
			uint16_t m1_hi = m1 & 0xfff8u;
			if(m1_hi) {
				uint32_t b = xor256_tzcnt16(m1_hi);
				m1 &= (uint16_t)~(1u << b);
				jitptr += _jit_vpxor_m(jitptr, 0, (uint_fast8_t)b, DX, destOffs);
			} else {
				jitptr += _jit_vmovdqa_load(jitptr, 0, DX, destOffs);
			}

			uint16_t m2_hi = m2 & 0xfff8u;
			if(m2_hi) {
				uint32_t b = xor256_tzcnt16(m2_hi);
				m2 &= (uint16_t)~(1u << b);
				jitptr += _jit_vpxor_m(jitptr, 1, (uint_fast8_t)b, DX, destOffs2);
			} else {
				jitptr += _jit_vmovdqa_load(jitptr, 1, DX, destOffs2);
			}

			/* Full common_mask extraction into ymm2 (or direct reg if single bit >= 3) */
			uint8_t common_reg = 2;
			if(common) {
				common_reg = xor_write_avx_load_dep_mask(&jitptr, 2, common, 1);
			}

			xor_write_avx_xor_dep_mask(&jitptr, 0, m1);
			xor_write_avx_xor_dep_mask(&jitptr, 1, m2);

			if(common) {
				jitptr += _jit_vpxor_r(jitptr, 0, 0, common_reg);
				jitptr += _jit_vpxor_r(jitptr, 1, 1, common_reg);
			}

			jitptr += _jit_vmovdqa_store(jitptr, DX, destOffs, 0);
			jitptr += _jit_vmovdqa_store(jitptr, DX, destOffs2, 1);
		}
	} else {
		for(unsigned bit=0; bit<8; bit++) {
			int32_t destOffs = (int32_t)(bit << 6) - 128;
			int32_t destOffs2 = destOffs + 32;
			uint16_t m1 = d1[bit];
			uint16_t m2 = d2[bit];
			uint16_t common = m1 & m2;
			m1 &= (uint16_t)~common;
			m2 &= (uint16_t)~common;

			uint8_t reg1 = xor_write_avx_load_dep_mask(&jitptr, 0, m1, 1);
			uint8_t reg2 = xor_write_avx_load_dep_mask(&jitptr, 1, m2, 1);
			uint8_t common_reg = xor_write_avx_load_dep_mask(&jitptr, 2, common, 1);

			if(m1) {
				if(common) {
					jitptr += _jit_vpxor_r(jitptr, 0, reg1, common_reg);
					jitptr += _jit_vmovdqa_store(jitptr, DX, destOffs, 0);
				} else {
					jitptr += _jit_vmovdqa_store(jitptr, DX, destOffs, reg1);
				}
			} else if(common) {
				jitptr += _jit_vmovdqa_store(jitptr, DX, destOffs, common_reg);
			}

			if(m2) {
				if(common) {
					jitptr += _jit_vpxor_r(jitptr, 1, reg2, common_reg);
					jitptr += _jit_vmovdqa_store(jitptr, DX, destOffs2, 1);
				} else {
					jitptr += _jit_vmovdqa_store(jitptr, DX, destOffs2, reg2);
				}
			} else if(common) {
				jitptr += _jit_vmovdqa_store(jitptr, DX, destOffs2, common_reg);
			}
		}
	}

	/* cmp rdx, rcx; jl rel32 */
	write64(jitptr, 0x800FC03948 | (DX <<16) | (CX <<19) | ((uint64_t)JL <<32));
	return jitptr+5;
}

static void xor_write_init_jit(uint8_t *jitCodeNorm, uint8_t *jitCodeInsitu, uint_fast16_t* sizeNorm, uint_fast16_t* sizeInsitu) {
	if(jitCodeNorm) {
		uint8_t *jitCodeStart = jitCodeNorm;
		jitCodeNorm += _jit_add_i(jitCodeNorm, AX, 512);
		jitCodeNorm += _jit_add_i(jitCodeNorm, DX, 512);
		for(int i=3; i<16; i++) {
			jitCodeNorm += _jit_vmovdqa_load(jitCodeNorm, i, AX, lshift32(i-4, 5));
		}
		if(sizeNorm) *sizeNorm = (uint_fast16_t)(jitCodeNorm-jitCodeStart);
	}

	if(jitCodeInsitu) {
		uint8_t *jitCodeStart = jitCodeInsitu;
		jitCodeInsitu += _jit_add_i(jitCodeInsitu, DX, 512);
		for(int i=0; i<16; i++) {
			jitCodeInsitu += _jit_vmovdqa_load(jitCodeInsitu, i, DX, lshift32(i-4, 5));
		}
		for(int i=0; i<3; i++) {
			jitCodeInsitu += _jit_vmovdqa_store(jitCodeInsitu, AX, lshift32(i-4, 5), i);
		}
		if(sizeInsitu) *sizeInsitu = (uint_fast16_t)(jitCodeInsitu-jitCodeStart);
	}
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_jit_mul_avx2_base(const void *HEDLEY_RESTRICT scratch, void* dst, const void* src, size_t len, uint16_t coefficient, void *HEDLEY_RESTRICT mutScratch, const int mode, const int doPrefetch, const void* prefetch) {
	UNUSED(mutScratch);
	const uint32_t key = (uint32_t)coefficient | ((uint32_t)mode << 16) | ((uint32_t)(doPrefetch != 0) << 18) | (1u << 31);
	const unsigned h = ((key * 0x9e3779b1u) >> 17) & (XOR256_TABLE_SIZE - 1);
	uint32_t foundOff = 0;

	struct gf16_xor256_shared_scratch* cache = (struct gf16_xor256_shared_scratch*)scratch;
	const struct gf16_xor_scratch* info = &cache->base;

	/* Lock-free fast path */
	for(unsigned p=0; p<XOR256_MAX_PROBES; p++) {
		struct gf16_xor256_entry* e = &cache->table[(h + p) & (XOR256_TABLE_SIZE - 1)];
		uint32_t off = __atomic_load_n(&e->offset, __ATOMIC_ACQUIRE);
		if(off == 0) break;
		if(e->key == key) {
			foundOff = off;
			break;
		}
	}

	int heldOverflowLock = 0;
	if(!foundOff) {
		xor256_lock(&cache->lock);
		unsigned insertIdx = XOR256_TABLE_SIZE;
		for(unsigned p=0; p<XOR256_MAX_PROBES; p++) {
			unsigned idx = (h + p) & (XOR256_TABLE_SIZE - 1);
			struct gf16_xor256_entry* e = &cache->table[idx];
			if(e->offset == 0) {
				insertIdx = idx;
				break;
			}
			if(e->key == key) {
				foundOff = e->offset;
				break;
			}
		}
		if(!foundOff) {
			size_t codeOff = (cache->used + 31u) & ~(size_t)31u;
			int canCache = (insertIdx < XOR256_TABLE_SIZE) && (codeOff + XOR256_SINGLE_MAX_CODE <= XOR256_POOL_SIZE);
			if(!canCache) {
				codeOff = XOR256_POOL_SIZE - XOR256_SINGLE_MAX_CODE;
				heldOverflowLock = 1;
			}
			uint8_t* slotW = cache->pool->w + codeOff;
			uint8_t* jitptr = slotW;
			if(mode == XORDEP_JIT_MODE_MUL_INSITU) {
				xor_write_init_jit(NULL, jitptr, NULL, NULL);
				jitptr += info->codeStartInsitu;
			} else {
				xor_write_init_jit(jitptr, NULL, NULL, NULL);
				jitptr += info->codeStart;
			}
			jitptr = (uint8_t*)xor_write_jit_avx(info, jitptr, coefficient, mode, doPrefetch);
			write32(jitptr, (int32_t)(slotW - jitptr - 4));
			jitptr[4] = 0xC3; /* ret */
			jitptr += 5;
			foundOff = (uint32_t)(codeOff + 1);
			if(canCache) {
				size_t used = codeOff + (size_t)(jitptr - slotW);
				if(used > cache->used) cache->used = used;
				cache->table[insertIdx].key = key;
				__atomic_store_n(&cache->table[insertIdx].offset, foundOff, __ATOMIC_RELEASE);
			}
		}
		if(!heldOverflowLock) xor256_unlock(&cache->lock);
	}

	void* fn = (uint8_t*)cache->pool->x + (foundOff - 1);

	if(mode == XORDEP_JIT_MODE_MUL_INSITU) {
		ALIGN_TO(32, __m256i spill[3]);
		gf16_xor256_jit_stub(
			(intptr_t)spill + 128,
			(intptr_t)dst + len - 384,
			(intptr_t)dst - 384,
			(intptr_t)prefetch - 128,
			fn
		);
	} else {
		gf16_xor256_jit_stub(
			(intptr_t)src - 384,
			(intptr_t)dst + len - 384,
			(intptr_t)dst - 384,
			(intptr_t)prefetch - 128,
			fn
		);
	}

	if(heldOverflowLock) xor256_unlock(&cache->lock);
	_mm256_zeroupper();
}
#endif /* defined(__AVX2__) && defined(PLATFORM_AMD64) */

#ifdef PARPAR_INVERT_SUPPORT
void gf16_xor_jit_mul_avx2(const void *HEDLEY_RESTRICT scratch, void* dst, const void* src, size_t len, uint16_t coefficient, void *HEDLEY_RESTRICT mutScratch) {
#if defined(__AVX2__) && defined(PLATFORM_AMD64)
	if(coefficient == 0) {
		memset(dst, 0, len);
		return;
	}
	gf16_xor_jit_mul_avx2_base(scratch, dst, src, len, coefficient, mutScratch, dst==src ? XORDEP_JIT_MODE_MUL_INSITU : XORDEP_JIT_MODE_MUL, 0, NULL);
#else
	UNUSED(scratch); UNUSED(dst); UNUSED(src); UNUSED(len); UNUSED(coefficient); UNUSED(mutScratch);
#endif
}
#endif

void gf16_xor_jit_muladd_avx2(const void *HEDLEY_RESTRICT scratch, void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t len, uint16_t coefficient, void *HEDLEY_RESTRICT mutScratch) {
#if defined(__AVX2__) && defined(PLATFORM_AMD64)
	if(coefficient == 0) return;
	gf16_xor_jit_mul_avx2_base(scratch, dst, src, len, coefficient, mutScratch, XORDEP_JIT_MODE_MULADD, 0, NULL);
#else
	UNUSED(scratch); UNUSED(dst); UNUSED(src); UNUSED(len); UNUSED(coefficient); UNUSED(mutScratch);
#endif
}

void gf16_xor_jit_muladd_prefetch_avx2(const void *HEDLEY_RESTRICT scratch, void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t len, uint16_t coefficient, void *HEDLEY_RESTRICT mutScratch, const void* prefetch) {
#if defined(__AVX2__) && defined(PLATFORM_AMD64)
	if(coefficient == 0) return;
	gf16_xor_jit_mul_avx2_base(scratch, dst, src, len, coefficient, mutScratch, XORDEP_JIT_MODE_MULADD, _MM_HINT_T1, prefetch);
#else
	UNUSED(scratch); UNUSED(dst); UNUSED(src); UNUSED(len); UNUSED(coefficient); UNUSED(mutScratch); UNUSED(prefetch);
#endif
}


#if defined(__AVX2__) && defined(PLATFORM_AMD64)
/*
 * Pure-AVX2 vertical 8x8 bit-transpose (self-inverse delta-swap).
 * Zero vpmovmskb instructions, zero scalar stores!
 * Operates across 8 ymm registers in-place.
 *
 * For prepare: feed r[j] = byte j of words (7-j) -> r[p] receives bit (7-p) of words 0..7 (LSB = word 0, MSB = word 7).
 * For finish:  feed r[p] = plane p (MSB = bit 7, LSB = bit 0) -> r[7-j] receives full byte of word j.
 */
static HEDLEY_ALWAYS_INLINE void xor256_bit_transpose_8x8(
	__m256i* r0, __m256i* r1, __m256i* r2, __m256i* r3,
	__m256i* r4, __m256i* r5, __m256i* r6, __m256i* r7
) {
	const __m256i m55 = _mm256_set1_epi8(0x55);
	const __m256i m33 = _mm256_set1_epi8(0x33);
	const __m256i m0f = _mm256_set1_epi8(0x0f);
	__m256i t;

	/* Stage 1: d = 1 (use vpaddb for shift-left-by-1 to offload shift ports on Zen 3/4) */
#define XSWAP1(a, b, m) \
	t = _mm256_and_si256(_mm256_xor_si256(a, _mm256_srli_epi16(b, 1)), m); \
	a = _mm256_xor_si256(a, t); \
	b = _mm256_xor_si256(b, _mm256_add_epi8(t, t))
#define XSWAP(a, b, s, m) \
	t = _mm256_and_si256(_mm256_xor_si256(a, _mm256_srli_epi16(b, s)), m); \
	a = _mm256_xor_si256(a, t); \
	b = _mm256_xor_si256(b, _mm256_slli_epi16(t, s))

	XSWAP1(*r0, *r1, m55);
	XSWAP1(*r2, *r3, m55);
	XSWAP1(*r4, *r5, m55);
	XSWAP1(*r6, *r7, m55);

	/* Stage 2: d = 2 */
	XSWAP(*r0, *r2, 2, m33);
	XSWAP(*r1, *r3, 2, m33);
	XSWAP(*r4, *r6, 2, m33);
	XSWAP(*r5, *r7, 2, m33);

	/* Stage 3: d = 4 */
	XSWAP(*r0, *r4, 4, m0f);
	XSWAP(*r1, *r5, 4, m0f);
	XSWAP(*r2, *r6, 4, m0f);
	XSWAP(*r3, *r7, 4, m0f);
#undef XSWAP
#undef XSWAP1
}

static HEDLEY_ALWAYS_INLINE __m256i xor256_load_pair(const uint8_t* src, int j) {
	return _mm256_inserti128_si256(
		_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(src + 16*j))),
		_mm_loadu_si128((const __m128i*)(src + 16*(j+16))),
		1
	);
}

static HEDLEY_ALWAYS_INLINE void xor256_prep_byte_transpose_8(
	__m256i v0, __m256i v1, __m256i v2, __m256i v3,
	__m256i v4, __m256i v5, __m256i v6, __m256i v7,
	__m256i* lo0, __m256i* lo1, __m256i* lo2, __m256i* lo3,
	__m256i* hi0, __m256i* hi1, __m256i* hi2, __m256i* hi3
) {
	__m256i b0 = _mm256_unpacklo_epi8(v0, v1);
	__m256i b1 = _mm256_unpackhi_epi8(v0, v1);
	__m256i b2 = _mm256_unpacklo_epi8(v2, v3);
	__m256i b3 = _mm256_unpackhi_epi8(v2, v3);
	__m256i b4 = _mm256_unpacklo_epi8(v4, v5);
	__m256i b5 = _mm256_unpackhi_epi8(v4, v5);
	__m256i b6 = _mm256_unpacklo_epi8(v6, v7);
	__m256i b7 = _mm256_unpackhi_epi8(v6, v7);

	__m256i c0 = _mm256_unpacklo_epi16(b0, b2);
	__m256i c1 = _mm256_unpackhi_epi16(b0, b2);
	__m256i c2 = _mm256_unpacklo_epi16(b4, b6);
	__m256i c3 = _mm256_unpackhi_epi16(b4, b6);
	__m256i c4 = _mm256_unpacklo_epi16(b1, b3);
	__m256i c5 = _mm256_unpackhi_epi16(b1, b3);
	__m256i c6 = _mm256_unpacklo_epi16(b5, b7);
	__m256i c7 = _mm256_unpackhi_epi16(b5, b7);

	*lo0 = _mm256_unpacklo_epi32(c0, c2);
	*lo1 = _mm256_unpackhi_epi32(c0, c2);
	*lo2 = _mm256_unpacklo_epi32(c1, c3);
	*lo3 = _mm256_unpackhi_epi32(c1, c3);
	*hi0 = _mm256_unpacklo_epi32(c4, c6);
	*hi1 = _mm256_unpackhi_epi32(c4, c6);
	*hi2 = _mm256_unpacklo_epi32(c5, c7);
	*hi3 = _mm256_unpackhi_epi32(c5, c7);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_prepare_block_avx2_impl(void* dst, const void* src) {
	const uint8_t* _src = (const uint8_t*)src;
	__m256i* _dst = (__m256i*)dst;
	const __m256i shuf = _mm256_setr_epi8(
		0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15,
		0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15
	);

	/* First half: G[0..7] | G[16..23] */
	__m256i dL0, dL1, dL2, dL3, dH0, dH1, dH2, dH3;
	xor256_prep_byte_transpose_8(
		_mm256_shuffle_epi8(xor256_load_pair(_src, 0), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 1), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 2), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 3), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 4), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 5), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 6), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 7), shuf),
		&dL0, &dL1, &dL2, &dL3, &dH0, &dH1, &dH2, &dH3
	);

	/* Second half: G[8..15] | G[24..31] */
	__m256i eL0, eL1, eL2, eL3, eH0, eH1, eH2, eH3;
	xor256_prep_byte_transpose_8(
		_mm256_shuffle_epi8(xor256_load_pair(_src, 8), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 9), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 10), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 11), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 12), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 13), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 14), shuf),
		_mm256_shuffle_epi8(xor256_load_pair(_src, 15), shuf),
		&eL0, &eL1, &eL2, &eL3, &eH0, &eH1, &eH2, &eH3
	);

	/* High byte planes (MSB first: dst[0..7]) */
	__m256i h0 = _mm256_unpacklo_epi64(dH0, eH0);
	__m256i h1 = _mm256_unpackhi_epi64(dH0, eH0);
	__m256i h2 = _mm256_unpacklo_epi64(dH1, eH1);
	__m256i h3 = _mm256_unpackhi_epi64(dH1, eH1);
	__m256i h4 = _mm256_unpacklo_epi64(dH2, eH2);
	__m256i h5 = _mm256_unpackhi_epi64(dH2, eH2);
	__m256i h6 = _mm256_unpacklo_epi64(dH3, eH3);
	__m256i h7 = _mm256_unpackhi_epi64(dH3, eH3);

	/* Feed reversed so bit j of output byte = word j */
	xor256_bit_transpose_8x8(&h7, &h6, &h5, &h4, &h3, &h2, &h1, &h0);

	/* Low byte planes (dst[8..15]) */
	__m256i l0 = _mm256_unpacklo_epi64(dL0, eL0);
	__m256i l1 = _mm256_unpackhi_epi64(dL0, eL0);
	__m256i l2 = _mm256_unpacklo_epi64(dL1, eL1);
	__m256i l3 = _mm256_unpackhi_epi64(dL1, eL1);
	__m256i l4 = _mm256_unpacklo_epi64(dL2, eL2);
	__m256i l5 = _mm256_unpackhi_epi64(dL2, eL2);
	__m256i l6 = _mm256_unpacklo_epi64(dL3, eL3);
	__m256i l7 = _mm256_unpackhi_epi64(dL3, eL3);

	xor256_bit_transpose_8x8(&l7, &l6, &l5, &l4, &l3, &l2, &l1, &l0);

	/* All 512B already in registers -> safe for both in-situ and out-of-place */
	_mm256_store_si256(_dst +  0, h7);
	_mm256_store_si256(_dst +  1, h6);
	_mm256_store_si256(_dst +  2, h5);
	_mm256_store_si256(_dst +  3, h4);
	_mm256_store_si256(_dst +  4, h3);
	_mm256_store_si256(_dst +  5, h2);
	_mm256_store_si256(_dst +  6, h1);
	_mm256_store_si256(_dst +  7, h0);
	_mm256_store_si256(_dst +  8, l7);
	_mm256_store_si256(_dst +  9, l6);
	_mm256_store_si256(_dst + 10, l5);
	_mm256_store_si256(_dst + 11, l4);
	_mm256_store_si256(_dst + 12, l3);
	_mm256_store_si256(_dst + 13, l2);
	_mm256_store_si256(_dst + 14, l1);
	_mm256_store_si256(_dst + 15, l0);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_prepare_block_avx2(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src) {
	gf16_xor_prepare_block_avx2_impl(dst, src);
}

#ifdef PARPAR_INVERT_SUPPORT
static HEDLEY_ALWAYS_INLINE void gf16_xor_prepare_block_insitu_avx2(void* dst, const void* src) {
	assert(dst == src);
	gf16_xor_prepare_block_avx2_impl(dst, src);
}
#endif

static HEDLEY_ALWAYS_INLINE void gf16_xor_prepare_blocku_avx2(void* dst, const void* src, size_t remaining) {
	uint8_t tmp[32*16] = {0};
	memcpy(tmp, src, remaining);
	gf16_xor_prepare_block_avx2_impl(dst, tmp);
}

static HEDLEY_ALWAYS_INLINE void xor256_finish_unpack_store(
	__m256i* dst, int baseOffs,
	__m256i w0, __m256i w1, __m256i w2, __m256i w3,
	__m256i w4, __m256i w5, __m256i w6, __m256i w7
) {
	__m256i a0 = _mm256_unpacklo_epi16(w0, w1);
	__m256i a1 = _mm256_unpackhi_epi16(w0, w1);
	__m256i a2 = _mm256_unpacklo_epi16(w2, w3);
	__m256i a3 = _mm256_unpackhi_epi16(w2, w3);
	__m256i a4 = _mm256_unpacklo_epi16(w4, w5);
	__m256i a5 = _mm256_unpackhi_epi16(w4, w5);
	__m256i a6 = _mm256_unpacklo_epi16(w6, w7);
	__m256i a7 = _mm256_unpackhi_epi16(w6, w7);

	__m256i b0 = _mm256_unpacklo_epi32(a0, a2);
	__m256i b1 = _mm256_unpackhi_epi32(a0, a2);
	__m256i b2 = _mm256_unpacklo_epi32(a1, a3);
	__m256i b3 = _mm256_unpackhi_epi32(a1, a3);
	__m256i b4 = _mm256_unpacklo_epi32(a4, a6);
	__m256i b5 = _mm256_unpackhi_epi32(a4, a6);
	__m256i b6 = _mm256_unpacklo_epi32(a5, a7);
	__m256i b7 = _mm256_unpackhi_epi32(a5, a7);

	__m256i g0 = _mm256_unpacklo_epi64(b0, b4);
	__m256i g1 = _mm256_unpackhi_epi64(b0, b4);
	__m256i g2 = _mm256_unpacklo_epi64(b1, b5);
	__m256i g3 = _mm256_unpackhi_epi64(b1, b5);
	__m256i g4 = _mm256_unpacklo_epi64(b2, b6);
	__m256i g5 = _mm256_unpackhi_epi64(b2, b6);
	__m256i g6 = _mm256_unpacklo_epi64(b3, b7);
	__m256i g7 = _mm256_unpackhi_epi64(b3, b7);

	/* Unaligned-safe for user dst buffers */
	_mm256_storeu_si256(dst + baseOffs + 0, _mm256_permute2x128_si256(g0, g1, 0x20));
	_mm256_storeu_si256(dst + baseOffs + 1, _mm256_permute2x128_si256(g2, g3, 0x20));
	_mm256_storeu_si256(dst + baseOffs + 2, _mm256_permute2x128_si256(g4, g5, 0x20));
	_mm256_storeu_si256(dst + baseOffs + 3, _mm256_permute2x128_si256(g6, g7, 0x20));
	_mm256_storeu_si256(dst + baseOffs + 8, _mm256_permute2x128_si256(g0, g1, 0x31));
	_mm256_storeu_si256(dst + baseOffs + 9, _mm256_permute2x128_si256(g2, g3, 0x31));
	_mm256_storeu_si256(dst + baseOffs + 10, _mm256_permute2x128_si256(g4, g5, 0x31));
	_mm256_storeu_si256(dst + baseOffs + 11, _mm256_permute2x128_si256(g6, g7, 0x31));
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_finish_block_avx2_impl(void* dst, const void* src) {
	const __m256i* _src = (const __m256i*)src;
	__m256i* _dst = (__m256i*)dst;

	__m256i h0 = _mm256_load_si256(_src +  0);
	__m256i h1 = _mm256_load_si256(_src +  1);
	__m256i h2 = _mm256_load_si256(_src +  2);
	__m256i h3 = _mm256_load_si256(_src +  3);
	__m256i h4 = _mm256_load_si256(_src +  4);
	__m256i h5 = _mm256_load_si256(_src +  5);
	__m256i h6 = _mm256_load_si256(_src +  6);
	__m256i h7 = _mm256_load_si256(_src +  7);

	__m256i l0 = _mm256_load_si256(_src +  8);
	__m256i l1 = _mm256_load_si256(_src +  9);
	__m256i l2 = _mm256_load_si256(_src + 10);
	__m256i l3 = _mm256_load_si256(_src + 11);
	__m256i l4 = _mm256_load_si256(_src + 12);
	__m256i l5 = _mm256_load_si256(_src + 13);
	__m256i l6 = _mm256_load_si256(_src + 14);
	__m256i l7 = _mm256_load_si256(_src + 15);

	xor256_bit_transpose_8x8(&h0, &h1, &h2, &h3, &h4, &h5, &h6, &h7);
	xor256_bit_transpose_8x8(&l0, &l1, &l2, &l3, &l4, &l5, &l6, &l7);

	xor256_finish_unpack_store(_dst, 0,
		_mm256_unpacklo_epi8(l7, h7),
		_mm256_unpacklo_epi8(l6, h6),
		_mm256_unpacklo_epi8(l5, h5),
		_mm256_unpacklo_epi8(l4, h4),
		_mm256_unpacklo_epi8(l3, h3),
		_mm256_unpacklo_epi8(l2, h2),
		_mm256_unpacklo_epi8(l1, h1),
		_mm256_unpacklo_epi8(l0, h0)
	);
	xor256_finish_unpack_store(_dst, 4,
		_mm256_unpackhi_epi8(l7, h7),
		_mm256_unpackhi_epi8(l6, h6),
		_mm256_unpackhi_epi8(l5, h5),
		_mm256_unpackhi_epi8(l4, h4),
		_mm256_unpackhi_epi8(l3, h3),
		_mm256_unpackhi_epi8(l2, h2),
		_mm256_unpackhi_epi8(l1, h1),
		_mm256_unpackhi_epi8(l0, h0)
	);
}

void gf16_xor_finish_block_avx2(void *HEDLEY_RESTRICT dst) {
	gf16_xor_finish_block_avx2_impl(dst, dst);
}

void gf16_xor_finish_copy_block_avx2(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src) {
	gf16_xor_finish_block_avx2_impl(dst, src);
}

void gf16_xor_finish_copy_blocku_avx2(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t bytes) {
	ALIGN_TO(32, uint16_t block[256]);
	gf16_xor_finish_block_avx2_impl(block, src);
	memcpy(dst, block, bytes);
}
#endif


#define MWORD_SIZE 32
#define _mword __m256i
#define _MM(f) _mm256_ ## f
#define _MMI(f) _mm256_ ## f ## _si256
#define _FNSUFFIX _avx2
#define _MM_END _mm256_zeroupper();

#if defined(__AVX2__) && defined(PLATFORM_AMD64)
# define _AVAILABLE
# include "gf16_checksum_x86.h"
#endif
#include "gf16_xor_common_funcs.h"
#undef _AVAILABLE

#undef MWORD_SIZE
#undef _mword
#undef _MM
#undef _MMI
#undef _FNSUFFIX
#undef _MM_END


#if defined(__AVX2__) && defined(PLATFORM_AMD64)
GF_FINISH_PACKED_FUNCS(gf16_xor, _avx2, sizeof(__m256i)*16, gf16_xor_finish_copy_block_avx2, gf16_xor_finish_copy_blocku_avx2, 1, _mm256_zeroupper(), gf16_checksum_block_avx2, gf16_checksum_blocku_avx2, gf16_checksum_exp_avx2, &gf16_xor_finish_block_avx2, sizeof(__m256i))
#else
GF_FINISH_PACKED_FUNCS_STUB(gf16_xor, _avx2)
#endif



#if defined(__AVX2__) && defined(PLATFORM_AMD64)
# include "gf16_bitdep_init_avx2.h"
#endif


void* gf16_xor_jit_init_avx2(int polynomial, int jitOptStrat) {
#if defined(__AVX2__) && defined(PLATFORM_AMD64)
	struct gf16_xor256_shared_scratch* ret;
	uint8_t tmpCode[XORDEP_JIT_CODE_SIZE];

	ALIGN_ALLOC(ret, sizeof(struct gf16_xor256_shared_scratch), 32);
	if(!ret) return NULL;
	memset(ret, 0, sizeof(struct gf16_xor256_shared_scratch));

	ret->pool = jit_alloc(XOR256_POOL_SIZE);
	if(!ret->pool) {
		ALIGN_FREE(ret);
		return NULL;
	}
	gf16_bitdep_init256(ret->base.deps, polynomial, 0);
	ret->base.jitOptStrat = jitOptStrat;
	xor_write_init_jit(tmpCode, tmpCode, &(ret->base.codeStart), &(ret->base.codeStartInsitu));
	return ret;
#else
	UNUSED(polynomial); UNUSED(jitOptStrat);
	return NULL;
#endif
}

void gf16_xor_jit_free_avx2(void* scratch) {
#if defined(__AVX2__) && defined(PLATFORM_AMD64)
	if(!scratch) return;
	struct gf16_xor256_shared_scratch* cache = (struct gf16_xor256_shared_scratch*)scratch;
	if(cache->pool) jit_free(cache->pool);
	ALIGN_FREE(cache);
#else
	UNUSED(scratch);
#endif
}

void* gf16_xor_jit_init_mut_avx2() {
	return NULL;
}
