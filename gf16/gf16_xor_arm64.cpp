#include "gf16_xor_arm64.h"
#ifdef GF16_ARM64_JIT
#include "gf16_xor.h"

struct gf16_xor_arm64_deps {
	gf16_xor_arm64_emitter emit;
	struct gf16_xor_arm64_mat nibble[4][16];
};

void* gf16_xor_arm64_init(gf16_xor_arm64_emitter emit) {
	void* ptr = NULL;
	ALIGN_ALLOC(ptr, sizeof(struct gf16_xor_arm64_deps), 16);
	if(!ptr) return NULL;
	struct gf16_xor_arm64_deps* deps = (struct gf16_xor_arm64_deps*)ptr;
	memset(deps, 0, sizeof(*deps));
	deps->emit = emit;
	// Plane zero is the most significant bit, in both input and output.
	for(unsigned n=0; n<4; n++) for(unsigned v=1; v<16; v++) {
		struct gf16_xor_arm64_mat* mat = &deps->nibble[n][v];
		uint16_t coeff = (uint16_t)(v << (n*4));
		for(int j=15; j>=0; j--) {
			for(unsigned i=0; i<16; i++) if(coeff & (0x8000u >> i)) {
				mat->row[i] |= (uint16_t)(1u << j);
				mat->col[j] |= (uint16_t)(1u << i);
			}
			coeff = GF16_MULTBY_TWO(coeff);
		}
	}
	return deps;
}

static struct gf16_xor_arm64_mat gf16_xor_arm64_build_mat(const struct gf16_xor_arm64_deps* deps, uint16_t coeff) {
	struct gf16_xor_arm64_mat result = deps->nibble[0][coeff & 15];
	for(unsigned n=1; n<4; n++) {
		const struct gf16_xor_arm64_mat* other = &deps->nibble[n][(coeff >> (n*4)) & 15];
		for(unsigned i=0; i<16; i++) {
			result.row[i] ^= other->row[i];
			result.col[i] ^= other->col[i];
		}
	}
	return result;
}

void gf16_xor_arm64_mat_substitute(struct gf16_xor_arm64_mat* mat, unsigned k, unsigned j, unsigned m) {
	uint16_t users = mat->col[k];
	mat->col[j] ^= users;
	if(m < 16) mat->col[m] ^= users;
	uint16_t mask = (uint16_t)((1u << j) | (m < 16 ? (1u << m) : 0u));
	while(users)
		mat->row[gf16_xor_arm64_take_bit(&users)] ^= mask;
}

static HEDLEY_ALWAYS_INLINE uint16x8_t gf16_xor_arm64_popcount16(uint16x8_t v) {
	return vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(v)));
}

uint8x16_t gf16_xor_arm64_mat_overlaps(const struct gf16_xor_arm64_mat* mat, unsigned k) {
	uint16x8_t users = vdupq_n_u16(mat->col[k]);
	uint16x8_t lo = gf16_xor_arm64_popcount16(vandq_u16(users, vld1q_u16(mat->col)));
	uint16x8_t hi = gf16_xor_arm64_popcount16(vandq_u16(users, vld1q_u16(mat->col + 8)));
	static const uint8_t index[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
	return vbicq_u8(vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)), vceqq_u8(vld1q_u8(index), vdupq_n_u8((uint8_t)k)));
}

uint16_t gf16_xor_arm64_mat_odd(const struct gf16_xor_arm64_mat* mat) {
	uint16_t parity = 0;
	for(unsigned i=0; i<16; i++) parity ^= mat->col[i];
	return parity;
}

static size_t gf16_xor_arm64_compile(
	struct gf16_xor_arm64_code* code, const struct gf16_xor_arm64_deps* deps,
	unsigned count, unsigned scale, const uint16_t* coeff, bool set
) {
	if(!count || count > GF16_XOR_ARM64_INTERLEAVE || !scale || scale > GF16_XOR_ARM64_INTERLEAVE || (set && count != 1))
		return 0;
	code->size = 0;
	code->overflow = false;
	gf16_xor_arm64_put(code, 0xd503245f); // bti c
	gf16_xor_arm64_put(code, 0xd10103ff); // sub sp, sp, #64
	for(unsigned i=0; i<8; i+=2) // AAPCS64 preserves d8..d15
		gf16_xor_arm64_put(code, 0x6d000000u | (i << 15) | ((9+i) << 10) | (31 << 5) | (8+i));
	bool contiguous = scale > 1;
	for(unsigned i=0; i<count; i += contiguous ? 4 : 1)
		gf16_xor_arm64_put(code, 0xf9400000u | (i << 10) | (1 << 5) | (3 + (contiguous ? (i >> 2) : i))); // ldr xN, [x1, #8*i]

	unsigned loop = code->size;
	for(unsigned i=0; i<16; i+=2) {
		if(set) {
			gf16_xor_arm64_eor(code, i, i, i);
			gf16_xor_arm64_eor(code, i+1, i+1, i+1);
		} else {
			gf16_xor_arm64_load(code, 0, i, i, i+1);
		}
	}
	struct gf16_xor_arm64_mat masks[GF16_XOR_ARM64_INTERLEAVE];
	for(unsigned i=0; i<count; i++)
		masks[i] = gf16_xor_arm64_build_mat(deps, coeff[i]);
	struct gf16_xor_arm64_carry carry;
	memset(&carry, 0, sizeof(carry));
	for(unsigned i=0; i<count; i++) {
		unsigned base = 3 + (contiguous ? (i >> 2) : i);
		unsigned lane = contiguous ? ((i & 3) * 16) : 0;
		deps->emit(code, base, lane, &masks[i], &carry, i+1 < count ? &masks[i+1] : NULL);
		if(!contiguous || (i & 3) == 3 || i+1 == count)
			gf16_xor_arm64_put(code, 0x91000000u | ((scale * GF16_XOR_ARM64_BLOCK_SIZE) << 10) | (base << 5) | base);
	}
	for(unsigned i=0; i<16; i+=2)
		gf16_xor_arm64_put(code, 0xad000000u | (i << 15) | ((i+1) << 10) | i); // stp qI, qI+1, [x0, #16*i]
	gf16_xor_arm64_put(code, 0x91040000); // add x0, x0, #256
	gf16_xor_arm64_put(code, 0xf1040042); // subs x2, x2, #256
	gf16_xor_arm64_put(code, 0x54000001u | (((loop - code->size) & 0x7ffffu) << 5)); // b.ne loop
	for(unsigned i=0; i<8; i+=2)
		gf16_xor_arm64_put(code, 0x6d400000u | (i << 15) | ((9+i) << 10) | (31 << 5) | (8+i));
	gf16_xor_arm64_put(code, 0x910103ff); // add sp, sp, #64
	gf16_xor_arm64_put(code, 0xd65f03c0); // ret
	return code->overflow ? 0 : code->size * sizeof(uint32_t);
}

// Keep the preceding bank alive while filling the next one. An 8 MiB
// bank holds about 1800 typical 12-input NEON kernels without mid-pass
// self-eviction. Allow up to 3072 entries for smaller kernels, leaving
// a quarter of the probe table free.
#define GF16_XOR_ARM64_BANK_BYTES (arm64_jit_size / 2)
#define GF16_XOR_ARM64_CACHE_SLOTS 4096

struct gf16_xor_arm64_entry {
	uint32_t offset;
	uint8_t count, scale;
	bool set;
	uint16_t coeff[GF16_XOR_ARM64_INTERLEAVE];
};

struct gf16_xor_arm64_bank {
	unsigned used, entries;
	struct gf16_xor_arm64_entry table[GF16_XOR_ARM64_CACHE_SLOTS];
};

struct gf16_xor_arm64_cache {
	struct arm64_jit_mem* mem;
	unsigned current;
	struct gf16_xor_arm64_bank bank[2];
};

static struct gf16_xor_arm64_entry* gf16_xor_arm64_bank_find(
	struct gf16_xor_arm64_bank* bank, unsigned hash,
	unsigned count, unsigned scale, bool set, const uint16_t* coeff
) {
	struct gf16_xor_arm64_entry* e = bank->table + (hash & (GF16_XOR_ARM64_CACHE_SLOTS - 1));
	while(e->count) {
		if(e->count == count && e->scale == scale && e->set == set &&
			!memcmp(e->coeff, coeff, count * sizeof(*coeff)))
			break;
		e = bank->table + (++hash & (GF16_XOR_ARM64_CACHE_SLOTS - 1));
	}
	return e;
}

static void* gf16_xor_arm64_generate(
	struct gf16_xor_arm64_cache* cache, const struct gf16_xor_arm64_deps* deps,
	unsigned count, unsigned scale, const uint16_t* coeff, bool set,
	unsigned hash, struct gf16_xor_arm64_entry* entry
) {
	struct gf16_xor_arm64_code code;
	size_t bytes = gf16_xor_arm64_compile(&code, deps, count, scale, coeff, set);
	if(!bytes) return NULL;
	struct gf16_xor_arm64_bank* bank = cache->bank + cache->current;
	if(bank->used + bytes > GF16_XOR_ARM64_BANK_BYTES || bank->entries == GF16_XOR_ARM64_CACHE_SLOTS * 3 / 4) {
		cache->current ^= 1;
		bank = cache->bank + cache->current;
		memset(bank, 0, sizeof(*bank));
		entry = bank->table + (hash & (GF16_XOR_ARM64_CACHE_SLOTS - 1));
	}
	unsigned offset = (unsigned)(cache->current * GF16_XOR_ARM64_BANK_BYTES + bank->used);
	if(!arm64_jit_publish(cache->mem, offset, code.words, bytes)) {
		// A failed RX transition may leave even old entries non-executable.
		arm64_jit_free(cache->mem);
		cache->mem = NULL;
		return NULL;
	}
	entry->offset = offset;
	entry->count = (uint8_t)count;
	entry->scale = (uint8_t)scale;
	entry->set = set;
	memcpy(entry->coeff, coeff, count * sizeof(*coeff));
	bank->entries++;
	bank->used += (unsigned)((bytes + 63) & ~(size_t)63);
	return (uint8_t*)cache->mem->x + offset;
}

static void gf16_xor_arm64_run(
	const void* scratch, void* mut, void* dst, const void* const* src, size_t len,
	unsigned count, unsigned scale, const uint16_t* coeff, bool set
) {
	const struct gf16_xor_arm64_deps* deps = (const struct gf16_xor_arm64_deps*)scratch;
	struct gf16_xor_arm64_cache* cache = (struct gf16_xor_arm64_cache*)mut;
	if(!len) return;
	if(cache && cache->mem && cache->mem->x) {
		unsigned hash = (count * 16 + scale) * 2 + set;
		for(unsigned i=0; i<count; i++) hash = (hash ^ coeff[i]) * 16777619u;
		hash ^= hash >> 16;
		struct gf16_xor_arm64_entry* entry = gf16_xor_arm64_bank_find(&cache->bank[cache->current], hash, count, scale, set, coeff);
		struct gf16_xor_arm64_entry* hit = entry->count ? entry :
			gf16_xor_arm64_bank_find(&cache->bank[cache->current ^ 1], hash, count, scale, set, coeff);
		void* fn = hit->count ? (uint8_t*)cache->mem->x + hit->offset :
			gf16_xor_arm64_generate(cache, deps, count, scale, coeff, set, hash, entry);
		if(fn) {
			arm64_jit_call(fn, dst, src, len);
			return;
		}
	}

	// Scratch allocation or publication failed after the layout was chosen.
	// Stage one block so that in-place multiplication also works.
	for(unsigned j=0; j<count; j++) {
		struct gf16_xor_arm64_mat mat = gf16_xor_arm64_build_mat(deps, coeff[j]);
		for(size_t off=0; off<len; off+=GF16_XOR_ARM64_BLOCK_SIZE) {
			const uint8_t* in = (const uint8_t*)src[j] + off*scale;
			uint8_t* out = (uint8_t*)dst + off;
			uint8x16_t tmp[16];
			for(unsigned i=0; i<16; i++) {
				tmp[i] = set ? vdupq_n_u8(0) : vld1q_u8(out + i*16);
				uint16_t mask = mat.row[i];
				while(mask)
					tmp[i] = veorq_u8(tmp[i], vld1q_u8(in + 16*gf16_xor_arm64_take_bit(&mask)));
			}
			memcpy(out, tmp, GF16_XOR_ARM64_BLOCK_SIZE);
		}
	}
}

void* gf16_xor_jit_init_mut_arm64() {
	struct gf16_xor_arm64_cache* cache = (struct gf16_xor_arm64_cache*)calloc(1, sizeof(struct gf16_xor_arm64_cache));
	if(cache) cache->mem = arm64_jit_alloc();
	return cache;
}

void gf16_xor_jit_uninit_arm64(void* scratch) {
	struct gf16_xor_arm64_cache* cache = (struct gf16_xor_arm64_cache*)scratch;
	if(!cache) return;
	arm64_jit_free(cache->mem);
	free(cache);
}

void gf16_xor_jit_muladd_arm64(const void* scratch, void* dst, const void* src, size_t len, uint16_t coeff, void* mut) {
	gf16_xor_arm64_run(scratch, mut, dst, &src, len, 1, 1, &coeff, false);
}

void gf16_xor_jit_blkmac_packed_arm64(
	const void* scratch, unsigned packedRegions, unsigned regions, unsigned dstRegions,
	void* dst, const void* src, size_t len, const uint16_t* coeff, void* mut
) {
	ASSUME(dstRegions == 1);
	UNUSED(dstRegions);
	for(unsigned j=0; j<regions; j+=GF16_XOR_ARM64_INTERLEAVE) {
		unsigned scale = packedRegions-j < GF16_XOR_ARM64_INTERLEAVE ? packedRegions-j : GF16_XOR_ARM64_INTERLEAVE;
		unsigned count = regions-j < GF16_XOR_ARM64_INTERLEAVE ? regions-j : GF16_XOR_ARM64_INTERLEAVE;
		const void* inputs[GF16_XOR_ARM64_INTERLEAVE];
		for(unsigned i=0; i<count; i++)
			inputs[i] = (const uint8_t*)src + j*len + i*GF16_XOR_ARM64_BLOCK_SIZE;
		gf16_xor_arm64_run(scratch, mut, dst, inputs, len, count, scale, coeff+j, false);
	}
}

#ifdef PARPAR_INVERT_SUPPORT
void gf16_xor_jit_mul_arm64(const void* scratch, void* dst, const void* src, size_t len, uint16_t coeff, void* mut) {
	gf16_xor_arm64_run(scratch, mut, dst, &src, len, 1, 1, &coeff, true);
}

void gf16_xor_jit_muladd_multi_arm64(
	const void* scratch, unsigned regions, size_t offset, void* dst,
	const void* const* src, size_t len, const uint16_t* coeff, void* mut
) {
	for(unsigned j=0; j<regions; j+=GF16_XOR_ARM64_INTERLEAVE) {
		unsigned count = regions-j < GF16_XOR_ARM64_INTERLEAVE ? regions-j : GF16_XOR_ARM64_INTERLEAVE;
		const void* inputs[GF16_XOR_ARM64_INTERLEAVE];
		for(unsigned i=0; i<count; i++)
			inputs[i] = (const uint8_t*)src[j+i] + offset;
		gf16_xor_arm64_run(scratch, mut, (uint8_t*)dst+offset, inputs, len, count, 1, coeff+j, false);
	}
}

void gf16_xor_jit_muladd_multi_stridepf_arm64(
	const void* scratch, unsigned regions, size_t stride, void* dst,
	const void* src, size_t len, const uint16_t* coeff, void* mut, const void* prefetch
) {
	UNUSED(prefetch);
	for(unsigned j=0; j<regions; j+=GF16_XOR_ARM64_INTERLEAVE) {
		unsigned count = regions-j < GF16_XOR_ARM64_INTERLEAVE ? regions-j : GF16_XOR_ARM64_INTERLEAVE;
		const void* inputs[GF16_XOR_ARM64_INTERLEAVE];
		for(unsigned i=0; i<count; i++)
			inputs[i] = (const uint8_t*)src + (j+i)*stride;
		gf16_xor_arm64_run(scratch, mut, dst, inputs, len, count, 1, coeff+j, false);
	}
}
#endif

static HEDLEY_ALWAYS_INLINE void transpose8(uint8x16_t r[8]) {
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

static HEDLEY_ALWAYS_INLINE void prepare_block(void* dst, const void* src) {
	uint8_t* out = (uint8_t*)dst;
	const uint8_t* in = (const uint8_t*)src;
	uint8x16_t lo[8], hi[8];
	for(unsigned k=0; k<8; k++) {
		uint8x16_t raw0 = vld1q_u8(in + k * 32);
		uint8x16_t raw1 = vld1q_u8(in + k * 32 + 16);
		lo[k] = vtrn1q_u8(raw0, raw1);
		hi[k] = vtrn2q_u8(raw0, raw1);
	}
	transpose8(hi);
	for(unsigned b=0; b<8; b++)
		vst1q_u8(out + (7 - b) * 16, hi[b]);
	transpose8(lo);
	for(unsigned b=0; b<8; b++)
		vst1q_u8(out + (15 - b) * 16, lo[b]);
}

static HEDLEY_ALWAYS_INLINE void prepare_partial(void* dst, const void* src, size_t remaining) {
	uint8_t tmp[GF16_XOR_ARM64_BLOCK_SIZE];
	memset(tmp, 0, sizeof(tmp));
	memcpy(tmp, src, remaining);
	prepare_block(dst, tmp);
}

static HEDLEY_ALWAYS_INLINE void finish_block(void* dst, const void* src) {
	const uint8_t* in = (const uint8_t*)src;
	uint8_t* out = (uint8_t*)dst;
	uint8x16_t hi[8], lo[8];
	for(unsigned b=0; b<8; b++) {
		hi[b] = vld1q_u8(in + (7 - b) * 16);
		lo[b] = vld1q_u8(in + (15 - b) * 16);
	}
	transpose8(hi);
	transpose8(lo);
	for(unsigned k=0; k<8; k++) {
		vst1q_u8(out + k * 32,      vtrn1q_u8(lo[k], hi[k]));
		vst1q_u8(out + k * 32 + 16, vtrn2q_u8(lo[k], hi[k]));
	}
}

static void finish_inplace(void *HEDLEY_RESTRICT dst) {
	finish_block(dst, dst);
}

static HEDLEY_ALWAYS_INLINE void finish_partial(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT src, size_t bytes) {
	uint8_t block[GF16_XOR_ARM64_BLOCK_SIZE];
	finish_block(block, src);
	memcpy(dst, block, bytes);
}

#ifdef PARPAR_INVERT_SUPPORT
void gf16_xor_prepare_arm64(void* dst, const void* src, size_t srcLen) {
	gf16_prepare(dst, src, srcLen, GF16_XOR_ARM64_BLOCK_SIZE, &prepare_block, &prepare_partial);
}

void gf16_xor_finish_arm64(void *HEDLEY_RESTRICT dst, size_t len) {
	gf16_finish(dst, len, GF16_XOR_ARM64_BLOCK_SIZE, &finish_inplace);
}

uint16_t gf16_xor16_replace_word_arm64(void* data, size_t index, uint16_t newValue) {
	// VTRN interleaves the low and high groups of eight words.
	size_t w = index & 127;
	size_t mapped = (index & ~(size_t)127) | ((w & 7) << 4) | (w & 8) | ((w >> 4) & 7);
	return gf16_xor16_replace_word(data, mapped, newValue);
}
#endif

GF_PREPARE_PACKED_FUNCS(gf16_xor, _arm64, GF16_XOR_ARM64_BLOCK_SIZE, prepare_block, prepare_partial, GF16_XOR_ARM64_INTERLEAVE, (void)0, uint8x16_t checksum = vdupq_n_u8(0), gf16_checksum_block_neon, gf16_checksum_blocku_neon, gf16_checksum_exp_neon, gf16_checksum_prepare_neon, sizeof(uint8x16_t))
GF_FINISH_PACKED_FUNCS(gf16_xor, _arm64, GF16_XOR_ARM64_BLOCK_SIZE, finish_block, finish_partial, 1, (void)0, gf16_checksum_block_neon, gf16_checksum_blocku_neon, gf16_checksum_exp_neon, &finish_inplace, sizeof(uint8x16_t))

#endif
