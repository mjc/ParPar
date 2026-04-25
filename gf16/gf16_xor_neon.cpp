#include "gf16_xor_arm64.h"
#ifdef GF16_ARM64_JIT

static void gf16_xor_emit_neon(struct gf16_xor_arm64_code* code, unsigned base, unsigned lane, struct gf16_xor_arm64_mat* mat) {
	for(unsigned i=0; i<16; i+=2)
		gf16_xor_arm64_load(code, base, lane+i, 16+i, 17+i);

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
