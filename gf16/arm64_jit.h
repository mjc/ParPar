#ifndef __GF_XOR_ARM64_JIT__
#define __GF_XOR_ARM64_JIT__

#include "gf16_global.h"
#include "../src/platform.h"

#define ARM64_JIT_RET 0xD65F03C0u
#define ARM64_JIT_NOP 0xD503201Fu

#if defined(__clang__) && defined(__has_attribute)
# if __has_attribute(no_sanitize)
#  define GF16_XOR_ARM64_NO_SAN_FN __attribute__((no_sanitize("function")))
# else
#  define GF16_XOR_ARM64_NO_SAN_FN
# endif
#else
# define GF16_XOR_ARM64_NO_SAN_FN
#endif

typedef void (*gf16_xor_arm64_jit_probe_fn)(void);
typedef void (*gf16_xor_arm64_jit_multi_fn)(void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT srcPtrs, size_t len);
typedef void (*gf16_xor_arm64_jit_single_fn)(void* dst, const void* src, size_t len);

// Narrowly suppress Clang UBSan -fsanitize=function metadata read at fn - 8
// when calling freshly mapped JIT buffers starting at offset 0.
static HEDLEY_ALWAYS_INLINE GF16_XOR_ARM64_NO_SAN_FN void gf16_xor_arm64_call_probe(gf16_xor_arm64_jit_probe_fn fn) {
	fn();
}
static HEDLEY_ALWAYS_INLINE GF16_XOR_ARM64_NO_SAN_FN void gf16_xor_arm64_call_single(
	gf16_xor_arm64_jit_single_fn fn, void* dst, const void* src, size_t len
) {
	fn(dst, src, len);
}
static HEDLEY_ALWAYS_INLINE GF16_XOR_ARM64_NO_SAN_FN void gf16_xor_arm64_call_multi(
	gf16_xor_arm64_jit_multi_fn fn, void *HEDLEY_RESTRICT dst, const void *HEDLEY_RESTRICT srcPtrs, size_t len
) {
	fn(dst, srcPtrs, len);
}

static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_add_imm(unsigned rd, unsigned rn, unsigned imm12) {
	return 0x91000000u | ((imm12 & 0xfffu) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_add_reg64(unsigned rd, unsigned rn, unsigned rm) {
	return 0x8B000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_movz64(unsigned rd, uint16_t imm16, unsigned hw) {
	return 0xD2800000u | ((hw & 3u) << 21) | ((uint32_t)imm16 << 5) | (rd & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_movk64(unsigned rd, uint16_t imm16, unsigned hw) {
	return 0xF2800000u | ((hw & 3u) << 21) | ((uint32_t)imm16 << 5) | (rd & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_sub_imm(unsigned rd, unsigned rn, unsigned imm12) {
	return 0xD1000000u | ((imm12 & 0xfffu) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_subs_imm(unsigned rd, unsigned rn, unsigned imm12) {
	return 0xF1000000u | ((imm12 & 0xfffu) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_ldr64(unsigned rt, unsigned rn, unsigned offsetBytes) {
	return 0xF9400000u | (((offsetBytes >> 3) & 0xfffu) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_stpx(unsigned rt, unsigned rt2, unsigned rn, unsigned offsetBytes) {
	return 0xA9000000u | (((offsetBytes >> 3) & 0x7fu) << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_ldpx(unsigned rt, unsigned rt2, unsigned rn, unsigned offsetBytes) {
	return 0xA9400000u | (((offsetBytes >> 3) & 0x7fu) << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_stpd(unsigned dt, unsigned dt2, unsigned rn, unsigned offsetBytes) {
	return 0x6D000000u | (((offsetBytes >> 3) & 0x7fu) << 15) | ((dt2 & 31u) << 10) | ((rn & 31u) << 5) | (dt & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_ldpd(unsigned dt, unsigned dt2, unsigned rn, unsigned offsetBytes) {
	return 0x6D400000u | (((offsetBytes >> 3) & 0x7fu) << 15) | ((dt2 & 31u) << 10) | ((rn & 31u) << 5) | (dt & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_ldpq(unsigned vt, unsigned vt2, unsigned rn, unsigned offsetBytes) {
	return 0xAD400000u | (((offsetBytes >> 4) & 0x7fu) << 15) | ((vt2 & 31u) << 10) | ((rn & 31u) << 5) | (vt & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_stpq(unsigned vt, unsigned vt2, unsigned rn, unsigned offsetBytes) {
	return 0xAD000000u | (((offsetBytes >> 4) & 0x7fu) << 15) | ((vt2 & 31u) << 10) | ((rn & 31u) << 5) | (vt & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_eor16b(unsigned vd, unsigned vn, unsigned vm) {
	return 0x6E201C00u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u);
}
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_eor3_16b(unsigned vd, unsigned vn, unsigned vm, unsigned va) {
	return 0xCE000000u | ((va & 31u) << 10) | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u);
}
#ifdef PARPAR_INVERT_SUPPORT
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_mov16b(unsigned vd, unsigned vn) {
	return 0x4EA01C00u | ((vn & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u);
}
#endif
static HEDLEY_ALWAYS_INLINE uint32_t gf16_xor_arm64_emit_b_cond(int32_t wordOffset, unsigned cond) {
	return 0x54000000u | ((((uint32_t)wordOffset) & 0x7ffffu) << 5) | (cond & 0xfu);
}

// AAPCS64 requires preserving only the lower 64 bits (d8..d15) of v8..v15.
static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_emit_save_preserved(uint32_t** code, int saveX19X20) {
	unsigned stackBytes = saveX19X20 ? 80 : 64;
	write32((*code)++, gf16_xor_arm64_emit_sub_imm(31, 31, stackBytes));
	for(unsigned lane=8; lane<16; lane += 2)
		write32((*code)++, gf16_xor_arm64_emit_stpd(lane, lane+1, 31, (lane - 8) * 8));
	if(saveX19X20)
		write32((*code)++, gf16_xor_arm64_emit_stpx(19, 20, 31, 64));
}

static HEDLEY_ALWAYS_INLINE void gf16_xor_arm64_emit_restore_preserved(uint32_t** code, int saveX19X20) {
	unsigned stackBytes = saveX19X20 ? 80 : 64;
	if(saveX19X20)
		write32((*code)++, gf16_xor_arm64_emit_ldpx(19, 20, 31, 64));
	for(unsigned lane=8; lane<16; lane += 2)
		write32((*code)++, gf16_xor_arm64_emit_ldpd(lane, lane+1, 31, (lane - 8) * 8));
	write32((*code)++, gf16_xor_arm64_emit_add_imm(31, 31, stackBytes));
}

// General non-contiguous source pointer registers (skips Darwin-reserved x18;
// x19/x20 are saved/restored only when srcCount > 14).
static HEDLEY_ALWAYS_INLINE unsigned gf16_xor_arm64_multi_src_reg(unsigned srcIndex) {
	static const uint8_t regs[16] = {
		9, 10, 11, 12, 13, 14, 15,
		3, 4, 5, 6, 7,
		16, 17,
		19, 20
	};
	ASSUME(srcIndex < 16);
	return regs[srcIndex];
}

#endif /* __GF_XOR_ARM64_JIT__ */
