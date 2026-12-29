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
static uint16_t gf16_xor_reduce_sha3(
	struct gf16_xor_arm64_code* code, struct gf16_xor_arm64_mat* mat, const unsigned* reg
) {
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
			gf16_xor_arm64_eor(code, reg[a], reg[a], reg[b]);
			odd ^= mat->col[a]; // only a two-column substitution changes parity
		} else {
			gf16_xor_arm64_eor3(code, reg[a], reg[b], reg[c]);
		}
		gf16_xor_arm64_mat_substitute(mat, a, b, c);
	}
	return odd;
}

static void gf16_xor_emit_sha3(
	struct gf16_xor_arm64_code* code, unsigned base, unsigned lane, struct gf16_xor_arm64_mat* mat,
	struct gf16_xor_arm64_carry* carry, const struct gf16_xor_arm64_mat* next
) {
	// Keep up to two previous source registers live until the last LDP.
	// Pair each carried operand with a lightly used column of this input.
	unsigned reg[16], pos = 0;
	for(unsigned r=16; r<32; r++) {
		if(carry->count && carry->reg[0] == r) continue;
		if(carry->count == 2 && carry->reg[1] == r) continue;
		reg[pos++] = r;
	}
	for(unsigned i=0; i<carry->count; i++) reg[pos++] = carry->reg[i];
	for(unsigned i=0; i<14; i+=2) gf16_xor_arm64_load(code, base, lane+i, reg[i], reg[i+1]);
	for(unsigned i=0; i<carry->count; i++) while(carry->users[i]) {
		unsigned row = gf16_xor_arm64_take_bit(&carry->users[i]);
		uint16_t choices = mat->row[row] & 0x3fff;
		if(!choices) {
			gf16_xor_arm64_eor(code, row, row, carry->reg[i]);
			continue;
		}
		unsigned j = gf16_xor_arm64_take_bit(&choices);
		while(choices) {
			unsigned k = gf16_xor_arm64_take_bit(&choices);
			if(__builtin_popcount(mat->col[k]) < __builtin_popcount(mat->col[j])) j = k;
		}
		gf16_xor_arm64_eor3(code, row, carry->reg[i], reg[j]);
		mat->row[row] ^= (uint16_t)(1u << j);
		mat->col[j] ^= (uint16_t)(1u << row);
	}
	gf16_xor_arm64_load(code, base, lane+14, reg[14], reg[15]);
	carry->count = 0;

	uint16_t odd = gf16_xor_reduce_sha3(code, mat, reg);
	if(next && odd) {
		uint16_t nextOdd = gf16_xor_arm64_mat_odd(next);
		while(odd && carry->count < 2) {
			unsigned best = 0;
			int score = 0;
			for(unsigned j=0; j<16; j++) {
				uint16_t users = mat->col[j] & odd;
				int s = __builtin_popcount(users) + 3 * __builtin_popcount(users & nextOdd);
				if(s > score) { score = s; best = j; }
			}
			uint16_t users = mat->col[best] & odd;
			carry->reg[carry->count] = reg[best];
			carry->users[carry->count++] = users;
			odd ^= users;
			while(users)
				mat->row[gf16_xor_arm64_take_bit(&users)] ^= (uint16_t)(1u << best);
		}
	}

	bool more;
	do {
		more = false;
		for(unsigned i=0; i<16; i++) if(mat->row[i]) {
			unsigned j = reg[gf16_xor_arm64_take_bit(&mat->row[i])];
			if(mat->row[i])
				gf16_xor_arm64_eor3(code, i, j, reg[gf16_xor_arm64_take_bit(&mat->row[i])]);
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
