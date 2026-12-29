#ifndef GF16_XOR_ARM64_H
#define GF16_XOR_ARM64_H

#include "arm64_jit.h"
#ifdef GF16_ARM64_JIT
#include "gf16_neon_common.h"

// x0 = dst, x1 = source pointers, x2 = byte count, x3..14 = sources.
// v0..15 accumulate the output, v16..31 hold the current input.
// Fixed cost: BTI + stack allocation + 4 saves + 8 destination loads +
// 8 stores + 3 loop instructions + 4 restores + stack release + RET.
// SET replaces 8 loads with 16 clears. Each source adds LDR, ADD, 8 LDP
// and at most 16*16 EORs. SHA3 needs <= 16*8 EOR3s plus <= 16 carry drains.
#define GF16_XOR_ARM64_INTERLEAVE 12
#define GF16_XOR_ARM64_BLOCK_SIZE 256
#define GF16_XOR_ARM64_MAX_WORDS (31 + GF16_XOR_ARM64_INTERLEAVE * (10 + 256))

struct gf16_xor_arm64_code {
	uint32_t words[GF16_XOR_ARM64_MAX_WORDS];
	unsigned size;
	bool overflow;
};

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_put(struct gf16_xor_arm64_code* code, uint32_t word) {
	if(code->size < GF16_XOR_ARM64_MAX_WORDS)
		code->words[code->size++] = word;
	else
		code->overflow = true;
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_load(
	struct gf16_xor_arm64_code* code, unsigned base, unsigned lane, unsigned a, unsigned b
) {
	gf16_xor_arm64_put(code, 0xad400000u | (lane << 15) | (b << 10) | (base << 5) | a);
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_eor(
	struct gf16_xor_arm64_code* code, unsigned d, unsigned a, unsigned b
) {
	gf16_xor_arm64_put(code, 0x6e201c00u | (b << 16) | (a << 5) | d);
}

static HEDLEY_ALWAYS_INLINE unsigned gf16_xor_arm64_take_bit(uint16_t* bits) {
	unsigned bit = (unsigned)__builtin_ctz(*bits);
	*bits &= (uint16_t)(*bits - 1);
	return bit;
}

// Bit i of col[j] says that accumulator i needs source plane j.
// Replacing register k by k XOR j toggles j in every row using k.
struct gf16_xor_arm64_mat {
	uint16_t row[16], col[16];
};

void gf16_xor_arm64_mat_substitute(struct gf16_xor_arm64_mat* mat, unsigned k, unsigned j, unsigned m);
uint8x16_t gf16_xor_arm64_mat_overlaps(const struct gf16_xor_arm64_mat* mat, unsigned k);
uint16_t gf16_xor_arm64_mat_odd(const struct gf16_xor_arm64_mat* mat);

struct gf16_xor_arm64_carry {
	unsigned count;
	unsigned reg[2];
	uint16_t users[2];
};

typedef void (*gf16_xor_arm64_emitter)(
	struct gf16_xor_arm64_code*, unsigned, unsigned, struct gf16_xor_arm64_mat*,
	struct gf16_xor_arm64_carry*, const struct gf16_xor_arm64_mat*
);
void* gf16_xor_arm64_init(gf16_xor_arm64_emitter emit);

#endif
#endif
