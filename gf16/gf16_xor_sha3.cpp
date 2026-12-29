#include "gf16_xor_arm64.h"
#ifdef GF16_ARM64_JIT

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_eor3(
	struct gf16_xor_arm64_code* code, unsigned d, unsigned a, unsigned b
) {
	gf16_xor_arm64_put(code, 0xce000000u | (a << 16) | (b << 10) | (d << 5) | d);
}

// Cost of a row with n remaining operands is ceil(n/2). Toggling j
// saves overlap(k,j) minus the even rows using k. Toggling j and m
// preserves parity and saves the two overlaps minus all rows using k.
static uint16_t gf16_xor_reduce_sha3(struct gf16_xor_arm64_code* code, struct gf16_xor_arm64_mat* mat) {
	uint16_t odd = gf16_xor_arm64_mat_odd(mat);
	for(unsigned round=0; round<24; round++) {
		int gain = 1;
		unsigned a = 16, b = 16, c = 16;
		for(unsigned k=0; k<16; k++) {
			int n = __builtin_popcount(mat->col[k]);
			if(n <= gain) continue;
			uint8x16_t overlap = gf16_xor_arm64_mat_overlaps(mat, k);
			int first = vmaxvq_u8(overlap);
			if(first <= gain) continue;
			int pair = first - __builtin_popcount(mat->col[k] & ~odd);
			if(pair <= gain && 2*first - n <= gain) continue;
			uint8_t scores[16];
			vst1q_u8(scores, overlap);
			unsigned j = 0;
			while(scores[j] != first) j++;
			if(pair > gain) {
				gain = pair;
				a = k; b = j; c = 16;
			}
			if(2*first - n <= gain) continue;
			scores[j] = 0;
			int second = vmaxvq_u8(vld1q_u8(scores));
			if(first + second - n > gain) {
				gain = first + second - n;
				a = k; b = j; c = 0;
				while(scores[c] != second) c++;
			}
		}
		if(a == 16) break;
		if(c == 16) {
			gf16_xor_arm64_eor(code, 16+a, 16+a, 16+b);
			odd ^= mat->col[a]; // only a two-column substitution changes parity
		} else {
			gf16_xor_arm64_eor3(code, 16+a, 16+b, 16+c);
		}
		gf16_xor_arm64_mat_substitute(mat, a, b, c);
	}
	return odd;
}

static void gf16_xor_emit_sha3(struct gf16_xor_arm64_code* code, unsigned base, unsigned lane, struct gf16_xor_arm64_mat* mat) {
	for(unsigned i=0; i<16; i+=2)
		gf16_xor_arm64_load(code, base, lane+i, 16+i, 17+i);

	gf16_xor_reduce_sha3(code, mat);

	bool more;
	do {
		more = false;
		for(unsigned i=0; i<16; i++) if(mat->row[i]) {
			unsigned j = 16 + gf16_xor_arm64_take_bit(&mat->row[i]);
			if(mat->row[i])
				gf16_xor_arm64_eor3(code, i, j, 16 + gf16_xor_arm64_take_bit(&mat->row[i]));
			else
				gf16_xor_arm64_eor(code, i, i, j);
			more |= mat->row[i] != 0;
		}
	} while(more);
}

void* gf16_xor_jit_init_sha3() {
	return gf16_xor_arm64_init(gf16_xor_emit_sha3);
}
#endif
