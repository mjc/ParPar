#include "gf16_xor_arm64.h"
#ifdef GF16_ARM64_JIT

static void gf16_xor_emit_neon(
	struct gf16_xor_arm64_code* code, unsigned base, unsigned lane, struct gf16_xor_arm64_mat* mat,
	struct gf16_xor_arm64_carry* carry, const struct gf16_xor_arm64_mat* next
) {
	UNUSED(carry); UNUSED(next);
	for(unsigned i=0; i<16; i+=2)
		gf16_xor_arm64_load(code, base, lane+i, 16+i, 17+i);

	// Destructively combine two columns when the EORs saved on rows
	// using both outweigh the extra EORs on rows using only k.
	for(unsigned round=0; round<24; round++) {
		int gain = 1;
		unsigned a = 16, b = 16;
		for(unsigned k=0; k<16; k++) {
			int n = __builtin_popcount(mat->col[k]);
			if(n <= gain) continue;
			uint8x16_t overlap = gf16_xor_arm64_mat_overlaps(mat, k);
			int best = 2 * vmaxvq_u8(overlap) - n;
			if(best > gain) {
				gain = best;
				a = k;
				uint8_t scores[16];
				vst1q_u8(scores, overlap);
				b = 0;
				while(scores[b] != (best + n) / 2) b++;
			}
		}
		if(a == 16) break;
		gf16_xor_arm64_eor(code, 16+a, 16+a, 16+b);
		gf16_xor_arm64_mat_substitute(mat, a, b, 16);
	}

	// Schedule one operation per accumulator before revisiting a row.
	bool more;
	do {
		more = false;
		for(unsigned i=0; i<16; i++) if(mat->row[i]) {
			gf16_xor_arm64_eor(code, i, i, 16 + gf16_xor_arm64_take_bit(&mat->row[i]));
			more |= mat->row[i] != 0;
		}
	} while(more);
}

void* gf16_xor_jit_init_neon() {
	return gf16_xor_arm64_init(gf16_xor_emit_neon);
}
#endif
