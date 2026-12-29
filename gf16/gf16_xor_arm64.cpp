#include "gf16_xor_arm64.h"
#ifdef GF16_ARM64_JIT
#include "gf16_xor.h"

// Keep two 8 MiB banks live across rollover and a third ready to reclaim
// once no worker is pinned to the generation it held. An 8 MiB bank holds
// about 1800 typical 12-input NEON kernels without mid-pass self-eviction.
#define GF16_XOR_ARM64_BANKS 3
#define GF16_XOR_ARM64_BANK_BYTES (arm64_jit_size / GF16_XOR_ARM64_BANKS)
#define GF16_XOR_ARM64_CACHE_SLOTS 4096
#define GF16_XOR_ARM64_MAX_WORKERS 64

struct gf16_xor_arm64_entry {
	uint32_t offset; // 0 = empty, else byte offset in mem + 1
	uint8_t count, scale;
	bool set;
	uint16_t coeff[GF16_XOR_ARM64_INTERLEAVE];
};

struct gf16_xor_arm64_bank {
	unsigned used, entries;
	struct gf16_xor_arm64_entry table[GF16_XOR_ARM64_CACHE_SLOTS];
};

struct gf16_xor_arm64_pin {
	uint64_t gen; // 0 = idle, else pinned bankGen (reads gen and gen - 1)
	uint8_t inUse;
	uint8_t pad[119]; // separate cache lines on 64 B and 128 B CPUs
};

struct gf16_xor_arm64_deps {
	struct gf16_xor_arm64_pin pins[GF16_XOR_ARM64_MAX_WORKERS];
	gf16_xor_arm64_emitter emit;
	struct gf16_xor_arm64_mat nibble[4][16];
	struct arm64_jit_mem* mem;
	uint64_t bankGen; // monotonic >= 3; live banks are bankGen%3 and (bankGen-1)%3
	uint8_t disabled;
	uint8_t padMeta[128]; // keep read-mostly metadata off lock/pubGen line
	uint8_t lock;
	uint64_t pubGen;  // bumped with RELEASE after every arm64_jit_publish
	uint8_t padLock[128];
	struct gf16_xor_arm64_bank bank[GF16_XOR_ARM64_BANKS];
};

struct gf16_xor_arm64_worker {
	struct gf16_xor_arm64_deps* owner;
	unsigned slot;
	uint64_t seenPubGen;
};

static inline void gf16_xor_arm64_lock(uint8_t* lock) {
	while(__atomic_test_and_set(lock, __ATOMIC_ACQUIRE))
		__asm__ __volatile__("yield" ::: "memory");
}

static inline void gf16_xor_arm64_unlock(uint8_t* lock) {
	__atomic_clear(lock, __ATOMIC_RELEASE);
}

void* gf16_xor_arm64_init(gf16_xor_arm64_emitter emit) {
	void* ptr = NULL;
	ALIGN_ALLOC(ptr, sizeof(struct gf16_xor_arm64_deps), 128);
	if(!ptr) return NULL;
	struct gf16_xor_arm64_deps* deps = (struct gf16_xor_arm64_deps*)ptr;
	memset(deps, 0, sizeof(*deps));
	deps->emit = emit;
	deps->mem = arm64_jit_alloc();
	deps->bankGen = GF16_XOR_ARM64_BANKS;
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

void gf16_xor_jit_free_arm64(void* scratch) {
	struct gf16_xor_arm64_deps* deps = (struct gf16_xor_arm64_deps*)scratch;
	if(!deps) return;
	arm64_jit_free(deps->mem);
	ALIGN_FREE(deps);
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

static struct gf16_xor_arm64_entry* gf16_xor_arm64_bank_find(
	struct gf16_xor_arm64_bank* bank, unsigned hash,
	unsigned count, unsigned scale, bool set, const uint16_t* coeff,
	uint32_t* outOffset
) {
	for(;;) {
		struct gf16_xor_arm64_entry* e = bank->table + (hash & (GF16_XOR_ARM64_CACHE_SLOTS - 1));
		uint32_t off = __atomic_load_n(&e->offset, __ATOMIC_ACQUIRE);
		if(!off) {
			*outOffset = 0;
			return e;
		}
		if(e->count == count && e->scale == scale && e->set == set &&
			!memcmp(e->coeff, coeff, count * sizeof(*coeff))) {
			*outOffset = off;
			return e;
		}
		hash++;
	}
}

static uint32_t gf16_xor_arm64_generate(
	struct gf16_xor_arm64_deps* deps, struct arm64_jit_mem* mem,
	unsigned count, unsigned scale, const uint16_t* coeff, bool set,
	unsigned hash, struct gf16_xor_arm64_entry* entry
) {
	struct gf16_xor_arm64_code code;
	size_t bytes = gf16_xor_arm64_compile(&code, deps, count, scale, coeff, set);
	if(!bytes) return 0;

	uint64_t g = deps->bankGen;
	unsigned curIdx = (unsigned)(g % GF16_XOR_ARM64_BANKS);
	struct gf16_xor_arm64_bank* bank = &deps->bank[curIdx];
	bool rolled = false;
	if(bank->used + bytes > GF16_XOR_ARM64_BANK_BYTES || bank->entries == GF16_XOR_ARM64_CACHE_SLOTS * 3 / 4) {
		// Reclaim bank (g + 1) % 3, which held generation g - 2.
		// Any worker with pin >= g only accesses g and g - 1, never g - 2.
		if(mem->concurrent) {
			__atomic_thread_fence(__ATOMIC_SEQ_CST);
			for(unsigned i=0; i<GF16_XOR_ARM64_MAX_WORKERS; i++) {
				for(;;) {
					uint64_t p = __atomic_load_n(&deps->pins[i].gen, __ATOMIC_ACQUIRE);
					if(!p || p >= g) break;
					__asm__ __volatile__("yield" ::: "memory");
				}
			}
		}
		curIdx = (unsigned)((g + 1) % GF16_XOR_ARM64_BANKS);
		bank = &deps->bank[curIdx];
		memset(bank, 0, sizeof(*bank));
		entry = bank->table + (hash & (GF16_XOR_ARM64_CACHE_SLOTS - 1));
		rolled = true;
	}

	unsigned offset = (unsigned)(curIdx * GF16_XOR_ARM64_BANK_BYTES + bank->used);
	if(!arm64_jit_publish(mem, offset, code.words, bytes)) {
		// A failed RX transition may leave even old entries non-executable.
		__atomic_store_n(&deps->disabled, (uint8_t)1, __ATOMIC_RELEASE);
		return 0;
	}
	entry->count = (uint8_t)count;
	entry->scale = (uint8_t)scale;
	entry->set = set;
	memcpy(entry->coeff, coeff, count * sizeof(*coeff));
	bank->entries++;
	bank->used += (unsigned)((bytes + 63) & ~(size_t)63);
	__atomic_store_n(&deps->pubGen, deps->pubGen + 1, __ATOMIC_RELEASE);
	__atomic_store_n(&entry->offset, (uint32_t)(offset + 1), __ATOMIC_RELEASE);
	if(rolled)
		__atomic_store_n(&deps->bankGen, g + 1, __ATOMIC_SEQ_CST);
	return (uint32_t)(offset + 1);
}

static void gf16_xor_arm64_run(
	const void* scratch, void* mut, void* dst, const void* const* src, size_t len,
	unsigned count, unsigned scale, const uint16_t* coeff, bool set
) {
	struct gf16_xor_arm64_deps* deps = const_cast<struct gf16_xor_arm64_deps*>(
		static_cast<const struct gf16_xor_arm64_deps*>(scratch)
	);
	struct gf16_xor_arm64_worker* worker = (struct gf16_xor_arm64_worker*)mut;
	if(!len) return;

	struct arm64_jit_mem* mem = deps->mem;
	if(mem && mem->x && !__atomic_load_n(&deps->disabled, __ATOMIC_ACQUIRE) && worker && worker->owner == deps) {
		unsigned hash = (count * 16 + scale) * 2 + set;
		for(unsigned i=0; i<count; i++) hash = (hash ^ coeff[i]) * 16777619u;
		hash ^= hash >> 16;

		uint64_t* pin = &deps->pins[worker->slot].gen;
		uint32_t off = 0;
		bool heldLock = false;

		if(mem->concurrent) {
			uint64_t g;
			for(;;) {
				g = __atomic_load_n(&deps->bankGen, __ATOMIC_RELAXED);
				__atomic_store_n(pin, g, __ATOMIC_SEQ_CST);
				if(__atomic_load_n(&deps->bankGen, __ATOMIC_SEQ_CST) == g) break;
			}
			gf16_xor_arm64_bank_find(&deps->bank[g % GF16_XOR_ARM64_BANKS], hash, count, scale, set, coeff, &off);
			if(!off)
				gf16_xor_arm64_bank_find(&deps->bank[(g - 1) % GF16_XOR_ARM64_BANKS], hash, count, scale, set, coeff, &off);
			if(!off)
				__atomic_store_n(pin, (uint64_t)0, __ATOMIC_RELEASE);
		}

		if(!off) {
			gf16_xor_arm64_lock(&deps->lock);
			heldLock = true;
			if(!__atomic_load_n(&deps->disabled, __ATOMIC_RELAXED)) {
				uint64_t g = deps->bankGen;
				struct gf16_xor_arm64_entry* entry = gf16_xor_arm64_bank_find(
					&deps->bank[g % GF16_XOR_ARM64_BANKS], hash, count, scale, set, coeff, &off);
				if(!off)
					gf16_xor_arm64_bank_find(
						&deps->bank[(g - 1) % GF16_XOR_ARM64_BANKS], hash, count, scale, set, coeff, &off);
				if(!off) {
					off = gf16_xor_arm64_generate(deps, mem, count, scale, coeff, set, hash, entry);
					g = deps->bankGen;
				}
				if(off && mem->concurrent) {
					__atomic_store_n(pin, g, __ATOMIC_SEQ_CST);
					gf16_xor_arm64_unlock(&deps->lock);
					heldLock = false;
				}
			}
			if(!off) {
				gf16_xor_arm64_unlock(&deps->lock);
				heldLock = false;
			}
		}

		if(off) {
			uint64_t pg = __atomic_load_n(&deps->pubGen, __ATOMIC_ACQUIRE);
			if(worker->seenPubGen != pg) {
				arm64_jit_isb();
				worker->seenPubGen = pg;
			}
			arm64_jit_call((uint8_t*)mem->x + (off - 1), dst, src, len);
			if(heldLock)
				gf16_xor_arm64_unlock(&deps->lock);
			else
				__atomic_store_n(pin, (uint64_t)0, __ATOMIC_RELEASE);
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

void* gf16_xor_jit_init_mut_arm64(void* scratch) {
	struct gf16_xor_arm64_deps* deps = (struct gf16_xor_arm64_deps*)scratch;
	if(!deps) return NULL;
	struct gf16_xor_arm64_worker* worker = (struct gf16_xor_arm64_worker*)calloc(1, sizeof(*worker));
	if(!worker) return NULL;
	gf16_xor_arm64_lock(&deps->lock);
	unsigned slot = GF16_XOR_ARM64_MAX_WORKERS;
	for(unsigned i=0; i<GF16_XOR_ARM64_MAX_WORKERS; i++) {
		if(!deps->pins[i].inUse) {
			deps->pins[i].inUse = 1;
			__atomic_store_n(&deps->pins[i].gen, (uint64_t)0, __ATOMIC_RELEASE);
			slot = i;
			break;
		}
	}
	gf16_xor_arm64_unlock(&deps->lock);
	if(slot == GF16_XOR_ARM64_MAX_WORKERS) {
		free(worker);
		return NULL;
	}
	worker->owner = deps;
	worker->slot = slot;
	return worker;
}

void gf16_xor_jit_uninit_arm64(void* mut) {
	struct gf16_xor_arm64_worker* worker = (struct gf16_xor_arm64_worker*)mut;
	if(!worker) return;
	struct gf16_xor_arm64_deps* deps = worker->owner;
	if(deps) {
		gf16_xor_arm64_lock(&deps->lock);
		__atomic_store_n(&deps->pins[worker->slot].gen, (uint64_t)0, __ATOMIC_RELEASE);
		deps->pins[worker->slot].inUse = 0;
		gf16_xor_arm64_unlock(&deps->lock);
	}
	free(worker);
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
