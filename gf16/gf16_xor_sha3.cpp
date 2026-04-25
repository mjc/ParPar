#define GF16_XOR_ARM64_USE_SHA3 1
#include "gf16_xor_arm64_common.h"

#if GF16_XOR_ARM64_ENABLED

int gf16_xor_available_sha3 = 1;

static HEDLEY_ALWAYS_INLINE uint64x2_t gf16_xor_arm64_transpose8x8_u64x2(uint64x2_t x) {
	static const uint8_t m1Bytes[16] = {
		0xAA, 0x00, 0xAA, 0x00, 0xAA, 0x00, 0xAA, 0x00,
		0xAA, 0x00, 0xAA, 0x00, 0xAA, 0x00, 0xAA, 0x00
	};
	static const uint8_t m2Bytes[16] = {
		0xCC, 0xCC, 0x00, 0x00, 0xCC, 0xCC, 0x00, 0x00,
		0xCC, 0xCC, 0x00, 0x00, 0xCC, 0xCC, 0x00, 0x00
	};
	static const uint8_t m3Bytes[16] = {
		0xF0, 0xF0, 0xF0, 0xF0, 0x00, 0x00, 0x00, 0x00,
		0xF0, 0xF0, 0xF0, 0xF0, 0x00, 0x00, 0x00, 0x00
	};
	uint64x2_t m1 = vreinterpretq_u64_u8(vld1q_u8(m1Bytes));
	uint64x2_t m2 = vreinterpretq_u64_u8(vld1q_u8(m2Bytes));
	uint64x2_t m3 = vreinterpretq_u64_u8(vld1q_u8(m3Bytes));
	uint64x2_t t;
	t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 7)), m1);
	x = veorq_u64(veorq_u64(x, t), vshlq_n_u64(t, 7));
	t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 14)), m2);
	x = veorq_u64(veorq_u64(x, t), vshlq_n_u64(t, 14));
	t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 28)), m3);
	x = veorq_u64(veorq_u64(x, t), vshlq_n_u64(t, 28));
	return x;
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_transpose16x16(
	const uint16_t rem[16], uint16x8_t* colLoOut, uint16x8_t* colHiOut
) {
	uint8x16_t a = vreinterpretq_u8_u16(vld1q_u16(rem));
	uint8x16_t b = vreinterpretq_u8_u16(vld1q_u16(rem + 8));
	uint64x2_t lo = gf16_xor_arm64_transpose8x8_u64x2(vreinterpretq_u64_u8(vuzp1q_u8(a, b)));
	uint64x2_t hi = gf16_xor_arm64_transpose8x8_u64x2(vreinterpretq_u64_u8(vuzp2q_u8(a, b)));
	uint8x16_t lo8 = vreinterpretq_u8_u64(lo);
	uint8x16_t hi8 = vreinterpretq_u8_u64(hi);
	*colLoOut = vreinterpretq_u16_u8(vzip1q_u8(lo8, vextq_u8(lo8, lo8, 8)));
	*colHiOut = vreinterpretq_u16_u8(vzip1q_u8(hi8, vextq_u8(hi8, hi8, 8)));
}

static HEDLEY_ALWAYS_INLINE uint16_t gf16_xor_arm64_calc_odd_mask_vec(uint16x8_t rLo, uint16x8_t rHi) {
	static const uint16_t wLoArr[8] = {1, 2, 4, 8, 16, 32, 64, 128};
	static const uint16_t wHiArr[8] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
	uint16x8_t pLo = gf16_xor_arm64_vpopcnt16(rLo);
	uint16x8_t pHi = gf16_xor_arm64_vpopcnt16(rHi);
	uint16x8_t one = vdupq_n_u16(1);
	uint16x8_t mLo = vandq_u16(vtstq_u16(pLo, one), vld1q_u16(wLoArr));
	uint16x8_t mHi = vandq_u16(vtstq_u16(pHi, one), vld1q_u16(wHiArr));
	return vaddvq_u16(vorrq_u16(mLo, mHi));
}

static HEDLEY_ALWAYS_INLINE uint16_t gf16_xor_arm64_movemask_u8(uint8x16_t mask) {
	static const uint8_t bitWeights[16] = {
		1, 2, 4, 8, 16, 32, 64, 128,
		1, 2, 4, 8, 16, 32, 64, 128
	};
	uint8x16_t bits = vandq_u8(mask, vld1q_u8(bitWeights));
	uint8x16_t p1 = vpaddq_u8(bits, bits);
	uint8x16_t p2 = vpaddq_u8(p1, p1);
	uint8x16_t p3 = vpaddq_u8(p2, p2);
	return vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
}

static const uint8_t gf16_xor_arm64_diag_clear[16][16] = {
	{0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0xff},
	{0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00}
};

static HEDLEY_ALWAYS_INLINE uint8x16_t gf16_xor_arm64_update_ov_col(
	uint8_t ov[16][16], uint8_t nRows[16],
	const uint16_t col[16], uint16x8_t colLo, uint16x8_t colHi, unsigned c
) {
	uint16x8_t vcc = vdupq_n_u16(col[c]);
	uint16x8_t pLo = gf16_xor_arm64_vpopcnt16(vandq_u16(vcc, colLo));
	uint16x8_t pHi = gf16_xor_arm64_vpopcnt16(vandq_u16(vcc, colHi));
	uint8x16_t row = vuzp1q_u8(vreinterpretq_u8_u16(pLo), vreinterpretq_u8_u16(pHi));
	uint8x16_t rowZero = vandq_u8(row, vld1q_u8(gf16_xor_arm64_diag_clear[c]));
	vst1q_u8(ov[c], rowZero);
	uint64_t lo = vgetq_lane_u64(vreinterpretq_u64_u8(row), 0);
	uint64_t hi = vgetq_lane_u64(vreinterpretq_u64_u8(row), 1);
	unsigned shift = (c & 7u) * 8u;
	uint64_t clearByte = ~((uint64_t)0xffu << shift);
	if(c < 8) {
		nRows[c] = (uint8_t)(lo >> shift);
		lo &= clearByte;
	} else {
		nRows[c] = (uint8_t)(hi >> shift);
		hi &= clearByte;
	}
	ov[ 0][c] = (uint8_t)lo;
	ov[ 1][c] = (uint8_t)(lo >>  8);
	ov[ 2][c] = (uint8_t)(lo >> 16);
	ov[ 3][c] = (uint8_t)(lo >> 24);
	ov[ 4][c] = (uint8_t)(lo >> 32);
	ov[ 5][c] = (uint8_t)(lo >> 40);
	ov[ 6][c] = (uint8_t)(lo >> 48);
	ov[ 7][c] = (uint8_t)(lo >> 56);
	ov[ 8][c] = (uint8_t)hi;
	ov[ 9][c] = (uint8_t)(hi >>  8);
	ov[10][c] = (uint8_t)(hi >> 16);
	ov[11][c] = (uint8_t)(hi >> 24);
	ov[12][c] = (uint8_t)(hi >> 32);
	ov[13][c] = (uint8_t)(hi >> 40);
	ov[14][c] = (uint8_t)(hi >> 48);
	ov[15][c] = (uint8_t)(hi >> 56);
	return rowZero;
}

// Full-16 in-place column-op APPLY synthesizer (EOR3) with incremental uint8_t
// ov[16][16], exact algebraic top-2 selection, minPopCol carry drain, and
// zero-mov/zero-ldp 2-register cross-input odd-row carry.
static void gf16_xor_arm64_emit_full16_apply(
	uint32_t** code, unsigned baseReg, unsigned blockOffset,
	uint16_t rem[GF16_XOR_ARM64_LANES],
	unsigned carryCountIn, uint16_t carriedRegMaskIn,
	const uint8_t carryRegsIn[2], const uint16_t carryUsersIn[2],
	int allowCarryOut, const uint16_t* nextMasks,
	unsigned* carryCountOut, uint16_t* carriedRegMaskOut,
	uint8_t carryRegsOut[2], uint16_t carryUsersOut[2]
) {
	*carryCountOut = 0;
	*carriedRegMaskOut = 0;
	carryRegsOut[0] = 0;
	carryRegsOut[1] = 0;
	carryUsersOut[0] = 0;
	carryUsersOut[1] = 0;

	uint8_t regMap[16];
	unsigned pos = 0;
	for(unsigned r=0; r<16; r++) {
		if(!(carriedRegMaskIn & (1u << r)))
			regMap[pos++] = (uint8_t)(16 + r);
	}
	for(unsigned c=0; c<carryCountIn; c++)
		regMap[pos++] = carryRegsIn[c];

	ALIGN_TO(16, uint16_t col[16]);
	uint16x8_t colLo, colHi;
	gf16_xor_arm64_transpose16x16(rem, &colLo, &colHi);
	vst1q_u16(col, colLo);
	vst1q_u16(col + 8, colHi);

	ALIGN_TO(16, uint8_t nRows[16]);
	{
		uint16x8_t nrLo = gf16_xor_arm64_vpopcnt16(colLo);
		uint16x8_t nrHi = gf16_xor_arm64_vpopcnt16(colHi);
		vst1q_u8(nRows, vuzp1q_u8(vreinterpretq_u8_u16(nrLo), vreinterpretq_u8_u16(nrHi)));
	}

	if(carryCountIn > 0) {
		for(unsigned lane=0; lane<14; lane += 2)
			write32((*code)++, gf16_xor_arm64_emit_ldpq(
				regMap[lane], regMap[lane + 1], baseReg, blockOffset + lane * GF16_XOR_ARM64_WIDTH
			));
		for(unsigned c=0; c<carryCountIn; c++) {
			uint8_t cReg = carryRegsIn[c];
			uint16_t u = carryUsersIn[c];
			while(u) {
				unsigned i = (unsigned)__builtin_ctz(u);
				u &= (uint16_t)(u - 1);
				uint16_t avail = (uint16_t)(rem[i] & 0x3fffu);
				if(avail) {
					unsigned bestB = (unsigned)__builtin_ctz(avail);
					uint8_t bestCnt = nRows[bestB];
					uint16_t a = (uint16_t)(avail & (uint16_t)(avail - 1));
					while(a) {
						unsigned b = (unsigned)__builtin_ctz(a);
						if(nRows[b] < bestCnt) {
							bestCnt = nRows[b];
							bestB = b;
						}
						a &= (uint16_t)(a - 1);
					}
					write32((*code)++, gf16_xor_arm64_emit_eor3_16b(i, i, cReg, regMap[bestB]));
					rem[i] &= (uint16_t)~(1u << bestB);
					col[bestB] &= (uint16_t)~(1u << i);
					nRows[bestB]--;
				} else {
					write32((*code)++, gf16_xor_arm64_emit_eor16b(i, i, cReg));
				}
			}
		}
		write32((*code)++, gf16_xor_arm64_emit_ldpq(
			regMap[14], regMap[15], baseReg, blockOffset + 14 * GF16_XOR_ARM64_WIDTH
		));
		colLo = vld1q_u16(col);
		colHi = vld1q_u16(col + 8);
	} else {
		for(unsigned lane=0; lane<16; lane += 2)
			write32((*code)++, gf16_xor_arm64_emit_ldpq(
				regMap[lane], regMap[lane + 1], baseReg, blockOffset + lane * GF16_XOR_ARM64_WIDTH
			));
	}

	uint16x8_t remLo = vld1q_u16(rem);
	uint16x8_t remHi = vld1q_u16(rem + 8);
	uint16_t oddMask = gf16_xor_arm64_calc_odd_mask_vec(remLo, remHi);

	ALIGN_TO(16, uint8_t nEven[16]);
	{
		uint16x8_t vEven = vdupq_n_u16((uint16_t)~oddMask);
		uint16x8_t neLo = gf16_xor_arm64_vpopcnt16(vandq_u16(colLo, vEven));
		uint16x8_t neHi = gf16_xor_arm64_vpopcnt16(vandq_u16(colHi, vEven));
		vst1q_u8(nEven, vuzp1q_u8(vreinterpretq_u8_u16(neLo), vreinterpretq_u8_u16(neHi)));
	}

	ALIGN_TO(16, uint8_t ov[16][16]);
	ALIGN_TO(16, uint8_t top1[16]);
	for(unsigned k=0; k<16; k++) {
		uint16x8_t vck = vdupq_n_u16(col[k]);
		uint16x8_t pLo = gf16_xor_arm64_vpopcnt16(vandq_u16(vck, colLo));
		uint16x8_t pHi = gf16_xor_arm64_vpopcnt16(vandq_u16(vck, colHi));
		uint8x16_t row = vuzp1q_u8(vreinterpretq_u8_u16(pLo), vreinterpretq_u8_u16(pHi));
		uint8x16_t rowZero = vandq_u8(row, vld1q_u8(gf16_xor_arm64_diag_clear[k]));
		vst1q_u8(ov[k], rowZero);
		top1[k] = vmaxvq_u8(rowZero);
	}

	static const uint16_t rowBitLoArr[8] = {1, 2, 4, 8, 16, 32, 64, 128};
	static const uint16_t rowBitHiArr[8] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
	const uint16x8_t rowBitLo = vld1q_u16(rowBitLoArr);
	const uint16x8_t rowBitHi = vld1q_u16(rowBitHiArr);

	uint16_t dirtyTop1 = 0;
	for(unsigned rnd=0; rnd<24; rnd++) {
		uint16_t dm = dirtyTop1;
		while(dm) {
			unsigned k = (unsigned)__builtin_ctz(dm);
			dm &= (uint16_t)(dm - 1);
			if(nRows[k] >= 2) {
				top1[k] = vmaxvq_u8(vld1q_u8(ov[k]));
				dirtyTop1 &= (uint16_t)~(1u << k);
			}
		}

		int bestGain = 1;
		int bestPr = -1000;
		unsigned bestK = 16, bestJ = 16, bestM = 16;

		uint8x16_t vNr = vld1q_u8(nRows);
		uint8x16_t vNe = vld1q_u8(nEven);
		uint8x16_t vT1 = vld1q_u8(top1);
		uint8x16_t vValid = vandq_u8(vcgeq_u8(vNr, vdupq_n_u8(2)), vcgtq_u8(vT1, vdupq_n_u8(0)));
		int8x16_t vOne = vdupq_n_s8(1);
		int8x16_t vMin = vdupq_n_s8(-128);
		int8x16_t vT1S = vreinterpretq_s8_u8(vT1);
		int8x16_t vMaxG2 = vbslq_s8(vValid, vsubq_s8(vsubq_s8(vT1S, vreinterpretq_s8_u8(vNe)), vOne), vMin);
		int8x16_t vMaxG3 = vbslq_s8(vValid, vsubq_s8(vsubq_s8(vaddq_s8(vT1S, vT1S), vreinterpretq_s8_u8(vNr)), vOne), vMin);
		int8x16_t vUpper = vmaxq_s8(vMaxG2, vMaxG3);
		if((int)vmaxvq_s8(vUpper) < bestGain)
			break;

		uint16_t cand = gf16_xor_arm64_movemask_u8(vcgeq_s8(vUpper, vdupq_n_s8((int8_t)bestGain)));
		while(cand) {
			unsigned k = (unsigned)__builtin_ctz(cand);
			cand &= (uint16_t)(cand - 1);
			unsigned nrk = nRows[k];
			unsigned t1 = top1[k];
			int maxG2 = (int)t1 - (int)nEven[k] - 1;
			int maxG3 = 2 * (int)t1 - (int)nrk - 1;
			if(maxG2 < bestGain && maxG3 < bestGain)
				continue;

			uint8x16_t vrow = vld1q_u8(ov[k]);
			uint8x16_t eq1Vec = vceqq_u8(vrow, vdupq_n_u8((uint8_t)t1));
			uint16_t eq1 = gf16_xor_arm64_movemask_u8(eq1Vec);
			unsigned j1 = (unsigned)__builtin_ctz(eq1);

			int pr2 = 2 * (int)t1 - (int)nrk;
			if(maxG2 > bestGain || (maxG2 == bestGain && pr2 > bestPr)) {
				bestGain = maxG2;
				bestPr = pr2;
				bestK = k;
				bestJ = j1;
				bestM = 16;
			}

			if(maxG3 < bestGain)
				continue;

			uint16_t eq1Rest = (uint16_t)(eq1 & (uint16_t)(eq1 - 1));
			if(eq1Rest) {
				int pr3 = 2 * (2 * (int)t1 - (int)nrk);
				if(maxG3 > bestGain || (maxG3 == bestGain && pr3 > bestPr)) {
					bestGain = maxG3;
					bestPr = pr3;
					bestK = k;
					bestJ = j1;
					bestM = (unsigned)__builtin_ctz(eq1Rest);
				}
			} else {
				uint8x16_t vrow2 = vbicq_u8(vrow, eq1Vec);
				uint8_t top2 = vmaxvq_u8(vrow2);
				if(top2 == 0)
					continue;
				int s = (int)t1 + (int)top2 - (int)nrk;
				int g3 = s - 1;
				int pr3 = 2 * s;
				if(g3 > bestGain || (g3 == bestGain && pr3 > bestPr)) {
					uint16_t eq2 = gf16_xor_arm64_movemask_u8(vceqq_u8(vrow2, vdupq_n_u8(top2)));
					bestGain = g3;
					bestPr = pr3;
					bestK = k;
					bestJ = j1;
					bestM = (unsigned)__builtin_ctz(eq2);
				}
			}
		}

		if(bestK >= 16)
			break;

		uint16_t ck = col[bestK];
		uint16_t flipBits;
		if(bestM < 16) {
			write32((*code)++, gf16_xor_arm64_emit_eor3_16b(regMap[bestK], regMap[bestK], regMap[bestJ], regMap[bestM]));
			col[bestJ] ^= ck;
			col[bestM] ^= ck;
			flipBits = (uint16_t)((1u << bestJ) | (1u << bestM));
		} else {
			write32((*code)++, gf16_xor_arm64_emit_eor16b(regMap[bestK], regMap[bestK], regMap[bestJ]));
			col[bestJ] ^= ck;
			oddMask ^= ck;
			flipBits = (uint16_t)(1u << bestJ);
		}

		uint16x8_t vck = vdupq_n_u16(ck);
		uint16x8_t vflip = vdupq_n_u16(flipBits);
		remLo = veorq_u16(remLo, vandq_u16(vtstq_u16(vck, rowBitLo), vflip));
		remHi = veorq_u16(remHi, vandq_u16(vtstq_u16(vck, rowBitHi), vflip));

		colLo = vld1q_u16(col);
		colHi = vld1q_u16(col + 8);
		uint8x16_t oldJ = vld1q_u8(ov[bestJ]);
		uint8x16_t oldM = (bestM < 16) ? vld1q_u8(ov[bestM]) : vdupq_n_u8(0);
		uint8x16_t rowJ = gf16_xor_arm64_update_ov_col(ov, nRows, col, colLo, colHi, bestJ);
		uint8x16_t rowM = vdupq_n_u8(0);
		if(bestM < 16)
			rowM = gf16_xor_arm64_update_ov_col(ov, nRows, col, colLo, colHi, bestM);

		uint8x16_t vOldT1 = vld1q_u8(top1);
		uint8x16_t vDrop = vandq_u8(vceqq_u8(oldJ, vOldT1), vcltq_u8(rowJ, vOldT1));
		uint8x16_t vNewT1 = vmaxq_u8(vOldT1, rowJ);
		if(bestM < 16) {
			uint8x16_t vDropM = vandq_u8(vceqq_u8(oldM, vOldT1), vcltq_u8(rowM, vOldT1));
			vDrop = vorrq_u8(vDrop, vDropM);
			vNewT1 = vmaxq_u8(vNewT1, rowM);
		}
		vDrop = vandq_u8(vDrop, vceqq_u8(vNewT1, vOldT1));
		dirtyTop1 |= gf16_xor_arm64_movemask_u8(vDrop);
		vst1q_u8(top1, vNewT1);
		top1[bestJ] = vmaxvq_u8(rowJ);
		dirtyTop1 &= (uint16_t)~(1u << bestJ);
		if(bestM < 16) {
			top1[bestM] = vmaxvq_u8(rowM);
			dirtyTop1 &= (uint16_t)~(1u << bestM);
		}

		uint16x8_t vEven = vdupq_n_u16((uint16_t)~oddMask);
		uint16x8_t neLo = gf16_xor_arm64_vpopcnt16(vandq_u16(colLo, vEven));
		uint16x8_t neHi = gf16_xor_arm64_vpopcnt16(vandq_u16(colHi, vEven));
		vst1q_u8(nEven, vuzp1q_u8(vreinterpretq_u8_u16(neLo), vreinterpretq_u8_u16(neHi)));
	}

	vst1q_u16(rem, remLo);
	vst1q_u16(rem + 8, remHi);

	if(allowCarryOut && oddMask) {
		uint16_t nextOddMask = nextMasks
			? gf16_xor_arm64_calc_odd_mask_vec(vld1q_u16(nextMasks), vld1q_u16(nextMasks + 8))
			: 0;
		uint16_t pickedBits = 0;
		uint16_t cMaskOut = 0;
		unsigned carryCount = 0;
		for(unsigned c=0; c<2 && oddMask; c++) {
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
			unsigned bestB = 0;
			uint16_t bestSc = 0;
			for(unsigned b=0; b<16; b++) {
				if(pickedBits & (1u << b)) continue;
				if(sc[b] > bestSc) { bestSc = sc[b]; bestB = b; }
			}
			if(bestSc == 0) break;
			pickedBits |= (uint16_t)(1u << bestB);
			uint16_t users = (uint16_t)(col[bestB] & oddMask);
			oddMask &= (uint16_t)~users;
			uint8_t physReg = regMap[bestB];
			carryRegsOut[carryCount] = physReg;
			carryUsersOut[carryCount] = users;
			cMaskOut |= (uint16_t)(1u << (physReg - 16));
			uint16_t clearMask = (uint16_t)~(1u << bestB);
			uint16_t u = users;
			while(u) {
				unsigned i = (unsigned)__builtin_ctz(u);
				rem[i] &= clearMask;
				u &= (uint16_t)(u - 1);
			}
			carryCount++;
		}
		*carryCountOut = carryCount;
		*carriedRegMaskOut = cMaskOut;
	}

	gf16_xor_arm64_emit_bfs_apply(code, rem, regMap, 1);
}


GF16_XOR_ARM64_DEFINE_BASE_FUNCS(sha3)
#ifdef PARPAR_INVERT_SUPPORT
GF16_XOR_ARM64_DEFINE_INVERT_FUNCS(sha3)
#endif

#else /* !GF16_XOR_ARM64_ENABLED */

int gf16_xor_available_sha3 = 0;

GF16_XOR_ARM64_DEFINE_BASE_STUBS(sha3)
#ifdef PARPAR_INVERT_SUPPORT
GF16_XOR_ARM64_DEFINE_INVERT_STUBS(sha3)
#endif

#endif /* GF16_XOR_ARM64_ENABLED */
