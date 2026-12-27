#if defined(_MSC_VER) && !defined(NDEBUG)
#define _CRTDBG_MAP_ALLOC
#include <stdlib.h>
#include <crtdbg.h>
#endif

#define NOMINMAX

#include "controller.h"
#include "controller_cpu.h"
#include "controller_ocl.h"
#include "gfmat_coeff.h"
#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <functional>
#include <memory>
#include "test.h"

const int MAX_TEST_REGIONS = 20;
const int MAX_TEST_OUTPUTS = 20;
const unsigned REGION_SIZE = 20000;



// globals
uint16_t* src[MAX_TEST_REGIONS];
uint16_t* dst[MAX_TEST_OUTPUTS];
uint16_t* ref[MAX_TEST_OUTPUTS];
uint16_t inputIndicies[MAX_TEST_REGIONS];
uint16_t outputIndicies[MAX_TEST_OUTPUTS*2];
#ifdef USE_LIBUV
uv_loop_t *loop;
#endif


struct testProps {
	size_t sliceSize, lastSliceSize;
	unsigned numInputs, numOutputs;
	Galois16Methods cpuMethod;
	int cpuThreads;
	Galois16OCLMethods oclMethod;
	bool useCpu, useOcl;
	
	void print(const char* label) const {
		std::cout << label << "(" << numInputs << "x" << numOutputs << ", sliceSize " << sliceSize << ", lastSliceSize " << lastSliceSize;
		if(useCpu && !useOcl)
			std::cout << ", method " << PAR2ProcCPU::info(cpuMethod).name << ", threads " << cpuThreads;
		if(!useCpu && useOcl)
			std::cout << ", method " << PAR2ProcOCL::methodToText(oclMethod);
		std::cout << ")";
	}
};

static void run_test(struct testProps test IF_LIBUV(, std::function<void()> cb)) {
	auto* par2 = new PAR2Proc();
	PAR2ProcCPU* par2cpu = nullptr;
	PAR2ProcOCL* par2ocl = nullptr;
	
	if(test.useCpu && test.useOcl && test.sliceSize < 3)
		test.useOcl = false;  // not enable space to split
	if(test.useCpu) par2cpu = new PAR2ProcCPU(IF_LIBUV(loop));
	if(test.useOcl) par2ocl = new PAR2ProcOCL(IF_LIBUV(loop));
	// note the above needs to be allocated before this lambda, so that it captures the allocated values as opposed to nullptr
	
	auto endCb = [=]() {
		std::shared_ptr<unsigned> doneCount(new unsigned(0));
		for(unsigned outputNum=0; outputNum<test.numOutputs; outputNum++) {
			void* buffer = dst[outputNum];
			auto outputCb = [=](bool cksumSuccess) {
				if(memcmp(buffer, ref[outputNum], test.sliceSize)) {
					test.print("MatMul ");
					std::cout << ", output " << outputNum << " failure" << std::endl;
					unsigned loc = display_mem_diff(ref[outputNum], (const uint16_t*)buffer, test.sliceSize/2);
					
					std::cout << std::endl;
					std::cout << "Input Idx:" << std::endl;
					print_mem_region(inputIndicies, 0, test.numInputs);
					for(unsigned region=0; region<test.numInputs; region++) {
						size_t regionSize = region == test.numInputs-1 ? test.lastSliceSize : test.sliceSize;
						if(regionSize & 1) {
							// odd num of bytes - zero last byte
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
							src[region][regionSize/2] >>= 8;
#else
							src[region][regionSize/2] &= 0xff;
#endif
							regionSize++;
						}
						regionSize /= 2;
						int printFrom = loc;
						if(loc > regionSize) printFrom = 0;
						size_t printTo = std::min((int)regionSize, printFrom+32);
						std::cout << "Input " << region << ":" << std::endl;
						print_mem_region(src[region], printFrom, printTo);
						
						
						uint16_t coeff = gfmat_coeff(inputIndicies[region], outputIndicies[outputNum]);
						std::cout << "Input " << region << " (*" << coeff << "):" << std::endl;
						// since we're exiting, just edit in-place
						for(unsigned iidx=printFrom; iidx<printTo; iidx++) {
							src[region][iidx] = gf16_mul_le(src[region][iidx], coeff);
						}
						print_mem_region(src[region], printFrom, printTo);
					}
					
					exit(1);
				}
				if(!cksumSuccess) {
					test.print("MatMul ");
					std::cout << ", output " << outputNum << " checksum verification failed" << std::endl;
					exit(1);
				}
				
				if(++(*doneCount) == test.numOutputs) {
					//delete par2; // for some reason, this can cause MSVC to free captured params, so defer deletion
					auto deinitCb = [=]() {
						delete par2;
						// TODO: closing off async_t for unused asyncs causes libuv to go crazy?
						delete par2cpu;
						delete par2ocl;
						IF_LIBUV(cb());
					};
#ifdef USE_LIBUV
					par2->deinit(deinitCb);
#else
					par2->deinit();
					deinitCb();
#endif
				}
			};
#ifdef USE_LIBUV
			par2->getOutput(outputNum, buffer, outputCb);
#else
			outputCb(par2->getOutput(outputNum, buffer).get());
#endif
		}
	};
	
	std::shared_ptr<unsigned> input(new unsigned(0));
	auto addInputCb = [=](unsigned) {
		if(*input >= test.numInputs) return;
		// TODO: make last chunk smaller
		while(1) {
			IF_NOT_LIBUV(par2->waitForAdd());
			auto added = par2->addInput(src[*input], *input == test.numInputs-1 ? test.lastSliceSize : test.sliceSize, inputIndicies[*input], false IF_LIBUV(, nullptr));
#ifdef USE_LIBUV
			if(!added) break;
#else
			(void)added;
#endif
			if(++(*input) == test.numInputs) {
#ifdef USE_LIBUV
				par2->endInput(endCb);
#else
				par2->endInput().wait();
				endCb();
#endif
				break;
			}
		}
	};
	
	std::vector<struct PAR2ProcBackendAlloc> par2backends;
	if(test.useCpu && test.useOcl) {
		// split between the two evenly
		// TODO: test different splits
		size_t half = test.sliceSize >> 1;
		half += half&1;
		par2backends.push_back({par2ocl, 0, half});
		par2backends.push_back({par2cpu, half, test.sliceSize-half});
	} else if(test.useCpu) {
		par2backends.push_back({par2cpu, 0, test.sliceSize});
	} else {
		par2backends.push_back({par2ocl, 0, test.sliceSize});
	}
	
	par2->init(test.sliceSize, par2backends IF_LIBUV(, addInputCb));
	if(par2cpu) par2cpu->init(test.cpuMethod);
	if(test.cpuThreads) par2cpu->setNumThreads(test.cpuThreads);
	if(par2ocl) par2ocl->init(test.oclMethod);
	if(!par2->setRecoverySlices(test.numOutputs, outputIndicies)) {
		std::cout << "Init failed" << std::endl;
		exit(1);
	}
	
	// generate reference
	for(unsigned output=0; output<test.numOutputs; output++) {
		memset(ref[output], 0, REGION_SIZE);
		for(unsigned region=0; region<test.numInputs; region++) {
			size_t regionSize = region == test.numInputs-1 ? test.lastSliceSize : test.sliceSize;
			uint16_t coeff = gfmat_coeff(inputIndicies[region], outputIndicies[output]);
			for(size_t i=0; i<regionSize/sizeof(uint16_t); i++)
				ref[output][i] ^= gf16_mul_le(src[region][i], coeff);
			if(regionSize & 1) {
				size_t idx = regionSize/sizeof(uint16_t);
				uint16_t lastword = src[region][idx];
				memset(((uint8_t*)&lastword) + 1, 0, 1);
				ref[output][idx] ^= gf16_mul_le(lastword, coeff);
			}
		}
	}
	
	addInputCb(0);
	
	// TODO: test re-using PAR2 for multiple passes
}

static void verify_domain_plan(const char* label, const std::vector<PAR2ProcCPUDomainSlice>& plan, size_t expectedDomains, size_t sliceOffset, size_t sliceSize, int totalThreads, size_t minPerDomain) {
	if(plan.size() != expectedDomains) {
		std::cerr << "CCD plan test (" << label << "): expected " << expectedDomains << " slices, got " << plan.size() << std::endl;
		exit(1);
	}
	size_t pos = sliceOffset;
	int sumT = 0;
	for(const auto& d : plan) {
		if(d.offset != pos || d.size < 2 || (d.size & 1) || d.threads < 1 || (minPerDomain > 0 && d.size < minPerDomain)) {
			std::cerr << "CCD plan test (" << label << "): invalid slice allocation" << std::endl;
			exit(1);
		}
		pos += d.size;
		sumT += d.threads;
	}
	if(pos != sliceOffset + sliceSize || sumT != totalThreads) {
		std::cerr << "CCD plan test (" << label << "): slice/thread sum mismatch" << std::endl;
		exit(1);
	}
}

static void test_multi_ccd_backends() {
	// 1. Pure synthetic planner tests (host-independent)
	auto makeDomains = [](const std::vector<size_t>& counts) {
		std::vector<CpuCacheDomain> doms(counts.size());
		int nextCpu = 0;
		for(size_t i = 0; i < counts.size(); i++) {
			for(size_t c = 0; c < counts[i]; c++)
				doms[i].cpus.push_back(nextCpu++);
			doms[i].l3Size = 32 * 1024 * 1024;
			doms[i].l2Size = 512 * 1024;
		}
		return doms;
	};
	verify_domain_plan("2x16", PAR2ProcCPU::planDomainSlicesForDomains(makeDomains({16, 16}), 0, 2 * 1024 * 1024, 16, 65536), 2, 0, 2 * 1024 * 1024, 16, 65536);
	// Equal-sized slice partitions can have different staging budgets.
	{
		auto domains = makeDomains({16, 16});
		domains[1].l3Size = 96 * 1024 * 1024;
		auto plan = PAR2ProcCPU::planDomainSlicesForDomains(domains, 0, 4 * 1024 * 1024, 16, 65536);
		verify_domain_plan("mixed L3", plan, 2, 0, 4 * 1024 * 1024, 16, 65536);
		if(PAR2ProcCPU::calcAutoInputBatchSize(12, 1, plan[0].size, 8, 2, plan[0].l3Size) != 3 ||
		   PAR2ProcCPU::calcAutoInputBatchSize(12, 1, plan[1].size, 8, 2, plan[1].l3Size) != 9) {
			std::cerr << "CCD plan test: incorrect per-domain batch size" << std::endl;
			exit(1);
		}
	}
	verify_domain_plan("3x8 offset", PAR2ProcCPU::planDomainSlicesForDomains(makeDomains({8, 8, 8}), 4096, 3 * 1024 * 1024 + 2, 12, 65536), 3, 4096, 3 * 1024 * 1024 + 2, 12, 65536);
	verify_domain_plan("6x8", PAR2ProcCPU::planDomainSlicesForDomains(makeDomains({8, 8, 8, 8, 8, 8}), 0, 6 * 1024 * 1024, 24, 65536), 6, 0, 6 * 1024 * 1024, 24, 65536);
	verify_domain_plan("32x4", PAR2ProcCPU::planDomainSlicesForDomains(makeDomains(std::vector<size_t>(32, 4)), 0, 32 * 131072, 64, 65536), 32, 0, 32 * 131072, 64, 65536);
	// 32-bit overflow regression check (256 MiB * 16 would overflow 32-bit size_t)
	verify_domain_plan("256M overflow", PAR2ProcCPU::planDomainSlicesForDomains(makeDomains({16, 16}), 0, 256ULL * 1024 * 1024, 32, 65536), 2, 0, 256ULL * 1024 * 1024, 32, 65536);
	// Asymmetric weights violating per-domain minimum must fall back to empty plan
	if(!PAR2ProcCPU::planDomainSlicesForDomains(makeDomains({1, 16}), 0, 128 * 1024, 8, 65536).empty()) {
		std::cerr << "CCD plan test: expected fallback when asymmetric domain violates minSlicePerDomain" << std::endl;
		exit(1);
	}
	// Single thread or tiny slice must fall back to empty plan
	if(!PAR2ProcCPU::planDomainSlicesForDomains(makeDomains({8, 8}), 0, 2 * 1024 * 1024, 1, 65536).empty() ||
	   !PAR2ProcCPU::planDomainSlicesForDomains(makeDomains({8, 8}), 0, 4096, 16, 65536).empty()) {
		std::cerr << "CCD plan test: expected fallback for 1 thread or tiny slice" << std::endl;
		exit(1);
	}

#if (defined(__linux) || defined(__linux__)) && defined(CPU_ZERO) && defined(CPU_ISSET) && defined(CPU_SETSIZE) && defined(CPU_CLR) && defined(CPU_SET)
	// A restricted affinity mask can be a sparse subset of one shared cache.
	cpu_set_t allowed;
	CPU_ZERO(&allowed);
	CPU_SET(1, &allowed);
	CPU_SET(9, &allowed);
	using gf16_cpu_topology_detail::covers_affinity;
	if(!covers_affinity("0-3,8-11", allowed) || !covers_affinity("1,9", allowed) ||
	   covers_affinity("0-7", allowed) || covers_affinity("1,1", allowed) ||
	   covers_affinity("1,9,broken", allowed) || covers_affinity("", allowed)) {
		std::cerr << "CCD plan test: incorrect cache coverage for sparse affinity" << std::endl;
		exit(1);
	}
#endif

	// 2. Host-scaled live domain check (safe for any number of host domains)
	auto domains = detect_cpu_cache_domains();
	if(domains.size() > 1) {
		size_t hostSlice = domains.size() * 256 * 1024;
		int hostThreads = (int)(domains.size() * 2);
		auto plan = PAR2ProcCPU::planDomainSlices(0, hostSlice, hostThreads, 65536);
		auto expected = PAR2ProcCPU::planDomainSlicesForDomains(domains, 0, hostSlice, hostThreads, 65536);
		if(plan.size() != expected.size()) {
			std::cerr << "CCD plan test: live domain count differs from full probe" << std::endl;
			exit(1);
		}
		if(!plan.empty())
			verify_domain_plan("live host", plan, domains.size(), 0, hostSlice, hostThreads, 65536);
		if(!PAR2ProcCPU::planDomainSlices(0, 4096, hostThreads, 65536).empty() ||
		   !PAR2ProcCPU::planDomainSlices(0, hostSlice, 1, 65536).empty()) {
			std::cerr << "CCD plan test: expected fallback on live host for small slice or 1 thread" << std::endl;
			exit(1);
		}
	}

	// 3. End-to-end 2-backend pinned PAR2Proc test:
	//    - 27 inputs (> 2 batches, exercises backpressure + partial final batch)
	//    - inputs ending before split, exactly at split, and odd-length across split
	//    - shrink-to-zero and regrow via setCurrentSliceSize (verifies chunkLen preserved)
	//    - setNumThreads resize between passes (verifies stable thread addresses)
	const size_t sliceSize = 131072; // 128 KiB
	const size_t half = sliceSize / 2;
	const unsigned numIn = 27, numOut = 5;
	auto inputLenFor = [&](unsigned r) -> size_t {
		if(r == numIn - 3) return half - 101;      // ends before split (skips backend 1)
		if(r == numIn - 2) return half;            // ends exactly at split (skips backend 1)
		if(r == numIn - 1) return sliceSize - 17;  // odd final slice crossing both backends
		return sliceSize;
	};
	std::vector<std::vector<uint16_t>> inBufs(numIn, std::vector<uint16_t>(sliceSize / 2));
	std::vector<std::vector<uint16_t>> outBufs(numOut, std::vector<uint16_t>(sliceSize / 2, 0));
	std::vector<std::vector<uint16_t>> refOuts(numOut, std::vector<uint16_t>(sliceSize / 2, 0));
	for(unsigned r = 0; r < numIn; r++) {
		for(size_t i = 0; i < sliceSize / 2; i++)
			inBufs[r][i] = (uint16_t)((r * 257 + i * 31 + 11) & 0xffff);
	}
	uint16_t outs[numOut] = {0, 1, 3, 17, 42};
	for(unsigned o = 0; o < numOut; o++) {
		for(unsigned r = 0; r < numIn; r++) {
			size_t len = inputLenFor(r);
			uint16_t coeff = gfmat_coeff(r, outs[o]);
			for(size_t i = 0; i < len / 2; i++)
				refOuts[o][i] ^= gf16_mul_le(inBufs[r][i], coeff);
			if(len & 1) {
				uint16_t lastword = inBufs[r][len / 2];
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
				lastword >>= 8;
				lastword <<= 8;
#else
				lastword &= 0xff;
#endif
				refOuts[o][len / 2] ^= gf16_mul_le(lastword, coeff);
			}
		}
	}

	std::vector<std::vector<int>> pinSets(2);
	if(domains.size() >= 2) {
		pinSets[0] = domains[0].cpus;
		pinSets[1] = domains[1].cpus;
	} else if(domains.size() == 1 && domains[0].cpus.size() >= 2) {
		size_t mid = domains[0].cpus.size() / 2;
		pinSets[0].assign(domains[0].cpus.begin(), domains[0].cpus.begin() + mid);
		pinSets[1].assign(domains[0].cpus.begin() + mid, domains[0].cpus.end());
	}

	PAR2Proc proc;
	PAR2ProcCPU cpu0(IF_LIBUV(loop,) 2);
	PAR2ProcCPU cpu1(IF_LIBUV(loop,) 2);
	cpu0.setNumThreads(2);
	cpu1.setNumThreads(2);
	if(!pinSets[0].empty() && !cpu0.setCpuAffinity(pinSets[0])) {
		std::cerr << "Multi-CCD test: setCpuAffinity(0) failed before start" << std::endl;
		exit(1);
	}
	if(!pinSets[1].empty() && !cpu1.setCpuAffinity(pinSets[1])) {
		std::cerr << "Multi-CCD test: setCpuAffinity(1) failed before start" << std::endl;
		exit(1);
	}

	std::vector<struct PAR2ProcBackendAlloc> backends{{&cpu0, 0, half}, {&cpu1, half, sliceSize - half}};
	bool initialized = false;
	auto runPass = [&](bool doDeinit) {
		for(unsigned o = 0; o < numOut; o++)
			memset(outBufs[o].data(), 0, sliceSize);
#ifdef USE_LIBUV
		unsigned curIn = 0;
		bool done = false;
		auto feed = [&](unsigned) {
			while(curIn < numIn) {
				size_t len = inputLenFor(curIn);
				if(!proc.addInput(inBufs[curIn].data(), len, (uint16_t)curIn, false, nullptr))
					break;
				curIn++;
			}
			if(curIn == numIn) {
				curIn++;
				proc.endInput([&]() {
					auto rem = std::make_shared<unsigned>(numOut);
					for(unsigned o = 0; o < numOut; o++) {
						proc.getOutput(o, outBufs[o].data(), [&, o, rem](bool ok) {
							if(!ok) {
								std::cerr << "Multi-CCD test: checksum failed for output " << o << std::endl;
								exit(1);
							}
							if(--(*rem) == 0) {
								if(doDeinit) {
									proc.deinit([&]() { done = true; });
								} else {
									done = true;
									uv_stop(loop);
								}
							}
						});
					}
				});
			}
		};
		if(!initialized) {
			proc.init(sliceSize, backends, feed);
			if(!cpu0.init(GF16_AUTO) || !cpu1.init(GF16_AUTO) || !proc.setRecoverySlices(numOut, outs)) {
				std::cerr << "Multi-CCD test: init failed" << std::endl;
				exit(1);
			}
			initialized = true;
		} else {
			proc.discardOutput();
			proc.init(sliceSize, backends, feed);
		}
		feed(0);
		uv_run(loop, UV_RUN_DEFAULT);
		if(!done) {
			std::cerr << "Multi-CCD test: libuv loop ended early" << std::endl;
			exit(1);
		}
#else
		if(!initialized) {
			proc.init(sliceSize, backends);
			if(!cpu0.init(GF16_AUTO) || !cpu1.init(GF16_AUTO) || !proc.setRecoverySlices(numOut, outs)) {
				std::cerr << "Multi-CCD test: init failed" << std::endl;
				exit(1);
			}
			initialized = true;
		} else {
			proc.discardOutput();
		}
		for(unsigned r = 0; r < numIn; r++) {
			size_t len = inputLenFor(r);
			proc.waitForAdd();
			proc.addInput(inBufs[r].data(), len, (uint16_t)r, false);
		}
		proc.endInput().wait();
		for(unsigned o = 0; o < numOut; o++) {
			if(!proc.getOutput(o, outBufs[o].data()).get()) {
				std::cerr << "Multi-CCD test: checksum failed for output " << o << std::endl;
				exit(1);
			}
		}
		if(doDeinit)
			proc.deinit();
#endif
		for(unsigned o = 0; o < numOut; o++) {
			if(memcmp(outBufs[o].data(), refOuts[o].data(), sliceSize) != 0) {
				std::cerr << "Multi-CCD test: output " << o << " mismatch" << std::endl;
				exit(1);
			}
		}
	};

	runPass(false);
	// After threads started, setCpuAffinity must refuse to race
	if(!pinSets[0].empty() && cpu0.setCpuAffinity(pinSets[0])) {
		std::cerr << "Multi-CCD test: expected setCpuAffinity to fail after threads started" << std::endl;
		exit(1);
	}
	// Shrink below first backend (assigns 0 bytes to cpu1), regrow, and verify chunkLen is not degraded
	size_t origChunk1 = cpu1.getChunkLen();
	if(!proc.setCurrentSliceSize(half / 2) || !proc.setCurrentSliceSize(sliceSize)) {
		std::cerr << "Multi-CCD test: shrink/regrow failed" << std::endl;
		exit(1);
	}
	if(cpu1.getChunkLen() != origChunk1) {
		std::cerr << "Multi-CCD test: chunkLen degraded after shrink/regrow (" << origChunk1 << " -> " << cpu1.getChunkLen() << ")" << std::endl;
		exit(1);
	}
	// Resize thread pools upward between passes (exercises stable MessageThread addresses)
	cpu0.setNumThreads(4);
	cpu1.setNumThreads(4);
	runPass(true);
}

static void assert_eq_u(const char* name, unsigned actual, unsigned expected) {
	if(actual != expected) {
		std::cerr << "L3 batch sizing test (" << name << "): expected " << expected << ", got " << actual << std::endl;
		exit(1);
	}
}

static void test_l3_batch_sizing() {
	const size_t KiB = 1024;
	const size_t MiB = 1024 * 1024;

	// 1. Pure deterministic heuristic tests (host-independent)
	assert_eq_u("l3=0 fallback", PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 1024 * KiB, 8, 2, 0), 12);
	// 16 MiB L3, Affine AVX-512 (ideal=6)
	assert_eq_u("16M 512K o=8",  PAR2ProcCPU::calcAutoInputBatchSize(12, 6,  512 * KiB,  8, 2, 16 * MiB), 6);
	assert_eq_u("16M 1M o=8",    PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 1024 * KiB,  8, 2, 16 * MiB), 3);
	assert_eq_u("16M 2M o=8",    PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 2048 * KiB,  8, 2, 16 * MiB), 12);
	assert_eq_u("16M 1M o=32",   PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 1024 * KiB, 32, 2, 16 * MiB), 12);
	// 32 MiB L3, Xor-Jit AVX2 (ideal=1)
	assert_eq_u("32M 512K o=8",  PAR2ProcCPU::calcAutoInputBatchSize(12, 1,  512 * KiB,  8, 2, 32 * MiB), 12);
	assert_eq_u("32M 1M o=8",    PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 1024 * KiB,  8, 2, 32 * MiB), 6);
	// Two four-input batches plus eight outputs would occupy all 32 MiB.
	assert_eq_u("32M 2M o=8",    PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 2048 * KiB,  8, 2, 32 * MiB), 3);
	assert_eq_u("32M 2M o=6",    PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 2048 * KiB,  6, 2, 32 * MiB), 3);
	assert_eq_u("32M 2M o=9",    PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 2048 * KiB,  9, 2, 32 * MiB), 12);
	assert_eq_u("32M 2M min=4",  PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 2048 * KiB,  8, 2, 32 * MiB, 4), 4);
	assert_eq_u("32M 4M o=8",    PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 4096 * KiB,  8, 2, 32 * MiB), 12);
	assert_eq_u("32M 2M o=32",   PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 2048 * KiB, 32, 2, 32 * MiB), 12);
	// 96 MiB X3D L3
	assert_eq_u("96M 1.5M o=8",  PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 1536 * KiB,  8, 2, 96 * MiB), 12);
	assert_eq_u("96M 2M o=8",    PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 2048 * KiB,  8, 2, 96 * MiB), 9);
	assert_eq_u("96M 4M o=8",    PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 4096 * KiB,  8, 2, 96 * MiB), 4);
	// Staging count variations & maxB < 2 fallback (do not shrink when 2 inputs cannot fit)
	assert_eq_u("16M 1M stg=1",  PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 1024 * KiB,  8, 1, 16 * MiB), 6);
	assert_eq_u("16M 1M stg=3",  PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 1024 * KiB,  8, 3, 16 * MiB), 2);
	assert_eq_u("16M 1M stg=4",  PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 1024 * KiB,  8, 4, 16 * MiB), 12);
	assert_eq_u("16M 8M o=1",    PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 8192 * KiB,  1, 2, 16 * MiB), 12);
	// Explicit minBatch floor respected
	assert_eq_u("minBatch=6",    PAR2ProcCPU::calcAutoInputBatchSize(12, 6, 1024 * KiB,  8, 2, 16 * MiB, 6), 6);
	// Overflow safety
	assert_eq_u("huge outputs",  PAR2ProcCPU::calcAutoInputBatchSize(12, 1, 1024 * KiB, 65535, 2, 32 * MiB), 12);
	assert_eq_u("huge slice",    PAR2ProcCPU::calcAutoInputBatchSize(12, 1, (~(size_t)0) >> 1, 1, 2, 32 * MiB), 12);

	// 2. Bounded controller lifecycle tests (uses synthetic 1 MiB L3 and 64 KiB slice so RAM < 2 MiB on all hosts)
	const size_t sliceSize = 64 * KiB;
	const size_t synthL3 = 1024 * KiB; // 384 KiB of staging fits 3 inputs per area
	{
		PAR2ProcCPU cpu(IF_LIBUV(loop,) 2);
		cpu.setL3CacheSize(synthL3);
		cpu.setSliceSize(sliceSize);
		if(!cpu.init(GF16_AUTO, 0)) {
			std::cerr << "L3 batch sizing test: init failed" << std::endl;
			exit(1);
		}
		unsigned defaultBatch = cpu.getInputBatchSize();
		unsigned expectedShrunk = PAR2ProcCPU::calcAutoInputBatchSize(
			defaultBatch, PAR2ProcCPU::info(GF16_AUTO).idealInputMultiple, sliceSize, 4, 2, synthL3
		);

		std::vector<uint16_t> smallOuts(4, 1);
		if(!cpu.setRecoverySlices(smallOuts.size(), smallOuts.data())) {
			std::cerr << "L3 batch sizing test: setRecoverySlices(small) failed" << std::endl;
			exit(1);
		}
		assert_eq_u("auto shrink", cpu.getInputBatchSize(), expectedShrunk);

		// Explicit minInBatchSize is respected on subsequent shrink
		cpu.setMinInputBatchSize(defaultBatch);
		if(!cpu.setRecoverySlices(smallOuts.size(), smallOuts.data())) {
			std::cerr << "L3 batch sizing test: setRecoverySlices(minBatch) failed" << std::endl;
			exit(1);
		}
		assert_eq_u("explicit min preserved", cpu.getInputBatchSize(), defaultBatch);
		cpu.setMinInputBatchSize(0);

		// Exceeding L3/2 outputs must restore defaultBatch
		std::vector<uint16_t> manyOuts(16, 1); // 16 * 64K = 1024K > 512K
		cpu.freeProcessingMem();
		if(!cpu.setRecoverySlices(manyOuts.size(), manyOuts.data())) {
			std::cerr << "L3 batch sizing test: setRecoverySlices(many) failed" << std::endl;
			exit(1);
		}
		assert_eq_u("restore default on high outputs", cpu.getInputBatchSize(), defaultBatch);

		// setCurrentSliceSize shrink back into L3/2 updates auto batch size
		cpu.freeProcessingMem();
		if(!cpu.setRecoverySlices(smallOuts.size(), smallOuts.data())) {
			std::cerr << "L3 batch sizing test: setRecoverySlices(small 2) failed" << std::endl;
			exit(1);
		}
		assert_eq_u("re-shrink", cpu.getInputBatchSize(), expectedShrunk);
		if(!cpu.setCurrentSliceSize(sliceSize / 8)) { // 8 KiB -> 24 inputs per area
			std::cerr << "L3 batch sizing test: setCurrentSliceSize(shrink) failed" << std::endl;
			exit(1);
		}
		assert_eq_u("setCurrentSliceSize restores default", cpu.getInputBatchSize(), defaultBatch);
		if(!cpu.setCurrentSliceSize(sliceSize)) {
			std::cerr << "L3 batch sizing test: setCurrentSliceSize(regrow) failed" << std::endl;
			exit(1);
		}
		assert_eq_u("setCurrentSliceSize re-shrinks", cpu.getInputBatchSize(), expectedShrunk);

		// setMaxInputBatchSize caps auto default
		PAR2ProcCPU cpuCapped(IF_LIBUV(loop,) 2);
		cpuCapped.setL3CacheSize(0);
		cpuCapped.setMaxInputBatchSize(5);
		cpuCapped.setSliceSize(sliceSize);
		if(!cpuCapped.init(GF16_AUTO, 0)) {
			std::cerr << "L3 batch sizing test: capped init failed" << std::endl;
			exit(1);
		}
		assert_eq_u("maxInputBatchSize cap", cpuCapped.getInputBatchSize(), 5);

		// Explicit inputGrouping must never be overridden
		PAR2ProcCPU cpuExplicit(IF_LIBUV(loop,) 2);
		cpuExplicit.setL3CacheSize(synthL3);
		cpuExplicit.setSliceSize(sliceSize);
		if(!cpuExplicit.init(GF16_AUTO, 12)) {
			std::cerr << "L3 batch sizing test: explicit init failed" << std::endl;
			exit(1);
		}
		if(!cpuExplicit.setRecoverySlices(smallOuts.size(), smallOuts.data())) {
			std::cerr << "L3 batch sizing test: explicit setRecoverySlices failed" << std::endl;
			exit(1);
		}
		assert_eq_u("explicit batch preserved", cpuExplicit.getInputBatchSize(), 12);

		cpu.deinit();
		cpuCapped.deinit();
		cpuExplicit.deinit();
#ifdef USE_LIBUV
		uv_run(loop, UV_RUN_DEFAULT);
#endif
	}

	// 3. End-to-end correctness check with odd input count (7) verifying every output across a partial final batch
	{
		const unsigned numIn = 7, numOut = 4;
		std::vector<std::vector<uint16_t>> inBufs(numIn, std::vector<uint16_t>(sliceSize / 2));
		std::vector<std::vector<uint16_t>> outBufs(numOut, std::vector<uint16_t>(sliceSize / 2, 0));
		std::vector<std::vector<uint16_t>> refOuts(numOut, std::vector<uint16_t>(sliceSize / 2, 0));
		for(unsigned r = 0; r < numIn; r++) {
			for(size_t i = 0; i < sliceSize / 2; i++)
				inBufs[r][i] = (uint16_t)((r * 131 + i * 17 + 7) & 0xffff);
		}
		uint16_t outs[numOut] = {0, 1, 5, 19};
		for(unsigned o = 0; o < numOut; o++) {
			for(unsigned r = 0; r < numIn; r++) {
				uint16_t coeff = gfmat_coeff(r, outs[o]);
				for(size_t i = 0; i < sliceSize / 2; i++)
					refOuts[o][i] ^= gf16_mul_le(inBufs[r][i], coeff);
			}
		}

		PAR2Proc proc;
		PAR2ProcCPU cpu(IF_LIBUV(loop,) 2);
		cpu.setL3CacheSize(synthL3);
		std::vector<struct PAR2ProcBackendAlloc> backends{{&cpu, 0, sliceSize}};
#ifdef USE_LIBUV
		unsigned curIn = 0;
		bool done = false;
		auto feed = [&](unsigned) {
			while(curIn < numIn) {
				if(!proc.addInput(inBufs[curIn].data(), sliceSize, (uint16_t)curIn, false, nullptr))
					break;
				curIn++;
			}
			if(curIn == numIn) {
				curIn++;
				proc.endInput([&]() {
					auto rem = std::make_shared<unsigned>(numOut);
					for(unsigned o = 0; o < numOut; o++) {
						proc.getOutput(o, outBufs[o].data(), [&, o, rem](bool ok) {
							if(!ok) {
								std::cerr << "L3 batch sizing test: checksum failed for output " << o << std::endl;
								exit(1);
							}
							if(--(*rem) == 0) {
								proc.deinit([&]() { done = true; });
							}
						});
					}
				});
			}
		};
		proc.init(sliceSize, backends, feed);
#else
		proc.init(sliceSize, backends);
#endif
		if(!cpu.init(GF16_AUTO, 0) || !proc.setRecoverySlices(numOut, outs)) {
			std::cerr << "L3 batch sizing test: e2e init failed" << std::endl;
			exit(1);
		}
#ifdef USE_LIBUV
		feed(0);
		uv_run(loop, UV_RUN_DEFAULT);
		if(!done) {
			std::cerr << "L3 batch sizing test: libuv loop ended early" << std::endl;
			exit(1);
		}
#else
		for(unsigned r = 0; r < numIn; r++) {
			proc.waitForAdd();
			proc.addInput(inBufs[r].data(), sliceSize, (uint16_t)r, false);
		}
		proc.endInput().wait();
		for(unsigned o = 0; o < numOut; o++) {
			if(!proc.getOutput(o, outBufs[o].data()).get()) {
				std::cerr << "L3 batch sizing test: checksum failed for output " << o << std::endl;
				exit(1);
			}
		}
		proc.deinit();
#endif
		for(unsigned o = 0; o < numOut; o++) {
			if(memcmp(outBufs[o].data(), refOuts[o].data(), sliceSize) != 0) {
				std::cerr << "L3 batch sizing test: output " << o << " mismatch" << std::endl;
				exit(1);
			}
		}
	}
}

static void show_help() {
	std::cout << "test-ctrl [-v] [-f] [-p[c][g]]" << std::endl;
	exit(0);
}

int real_main(int argc, char** argv) {
	bool verbose = false;
	bool useCpu = true, useOcl = false;
	bool skipMethods = false; // faster test: only test default method
	
	for(int i=1; i<argc; i++) {
		if(argv[i][0] != '-') show_help();
		switch(argv[i][1]) {
			case 'v':
				verbose = true;
			break;
			case 'f':
				skipMethods = true;
			break;
			case 'p':
				useCpu = false;
				useOcl = false;
				if(argv[i][2] == 'c') {
					useCpu = true;
					if(argv[i][3] == 'g') useOcl = true;
				} else if(argv[i][2] == 'g') {
					useOcl = true;
					if(argv[i][3] == 'c') useCpu = true;
				} else show_help();
			break;
			default: show_help();
		}
	}
	
	
	const std::vector<size_t> outputSizeTests{1, 15, 16}; // must be less than MAX_TEST_OUTPUTS
	gf16_generate_log_tables();
	gfmat_init();
	
	if(useOcl) {
		if(PAR2ProcOCL::load_runtime()) {
			std::cerr << "OpenCL load failed" << std::endl;
			return 1;
		}
	}
	
	// generate source regions
	srand(0x01020304);
	for(unsigned i=0; i<MAX_TEST_REGIONS; i++) {
		src[i] = (uint16_t*)malloc(REGION_SIZE);
		for(unsigned j=0; j<REGION_SIZE/sizeof(uint16_t); j++)
			src[i][j] = rand() & 0xffff;
	}
	for(unsigned i=0; i<MAX_TEST_OUTPUTS; i++) {
		dst[i] = (uint16_t*)malloc(REGION_SIZE);
		ref[i] = (uint16_t*)malloc(REGION_SIZE);
	}
	
	for(auto& idx : inputIndicies)
		idx = rand() & 0x7fff;
	for(auto& idx : outputIndicies)
		idx = rand() % 0xffff;
	outputIndicies[0] = 0; // to test multi-add functionality
	
#ifdef USE_LIBUV
	loop = new uv_loop_t;
	uv_loop_init(loop);
#endif
	
	// create queue of tests
	std::queue<struct testProps> tests;
	const std::vector<size_t> sliceSizes{2, REGION_SIZE-2, REGION_SIZE};
	for(size_t sliceSize : sliceSizes) {
		
		std::vector<size_t> lastSliceSizes{1, 2};
		if(sliceSize > 2) {
			lastSliceSizes.push_back(sliceSize-1);
			lastSliceSizes.push_back(sliceSize);
		}
		for(const auto& lastSliceSize : lastSliceSizes) {
			if(lastSliceSize < 1) continue;
			
			for(unsigned numOutputs : outputSizeTests) {
				const std::vector<unsigned> inputSizes{1, 15, 16}; // must be less than MAX_TEST_REGIONS
				for(const auto& numRegions : inputSizes) {
					if(numRegions == 1 && lastSliceSize != sliceSize) continue; // pointless test
					if(lastSliceSize != sliceSize && lastSliceSize != 1 && (numRegions > 15 || numOutputs > 2))
						continue; // don't bother testing every lastSliceSize against all input/output region combinations (only test partial and full)
					
					
					if(useCpu && useOcl) {
						tests.push({
							sliceSize, lastSliceSize, numRegions, numOutputs, GF16_AUTO, 0, GF16OCL_AUTO, useCpu, useOcl
						});
					} else if(useCpu) {
						const std::vector<Galois16Methods> methods = skipMethods ? std::vector<Galois16Methods>{GF16_AUTO} : PAR2ProcCPU::availableMethods();
						const std::vector<int> threadTests{1, 2, 23};
						for(auto threads : threadTests) {
							for(const auto& method : methods) {
								tests.push({
									sliceSize, lastSliceSize, numRegions, numOutputs, method, threads, GF16OCL_AUTO, useCpu, useOcl
								});
							}
						}
					} else {
						const std::vector<Galois16OCLMethods> methods = skipMethods ? std::vector<Galois16OCLMethods>{GF16OCL_AUTO} : PAR2ProcOCL::availableMethods();
						for(const auto& method : methods) {
							tests.push({
								sliceSize, lastSliceSize, numRegions, numOutputs, GF16_AUTO, 0, method, useCpu, useOcl
							});
						}
					}
					
				}
			}
		}
	}
	
	std::function<bool()> testRunner;
	testRunner = [=, &tests, &testRunner]() -> bool {
		if(tests.empty()) return false;
#ifndef USE_LIBUV
		(void)testRunner;
#endif
		
		auto test = tests.front();
		tests.pop();
		if(verbose) {
			test.print("Test ");
			std::cout << std::endl;
		}
		run_test(test IF_LIBUV(, testRunner));
		return true;
	};
	
	if(useCpu && !useOcl) {
		test_multi_ccd_backends();
		test_l3_batch_sizing();
	}

#ifdef USE_LIBUV
	testRunner();
	uv_run(loop, UV_RUN_DEFAULT);
	uv_loop_close(loop);
	delete loop;
#else
	while(testRunner());
#endif
	
	
	for(int i=0; i<MAX_TEST_REGIONS; i++) {
		free(src[i]);
	}
	for(int i=0; i<MAX_TEST_OUTPUTS; i++) {
		free(dst[i]);
		free(ref[i]);
	}
	gfmat_free();
	
	if(useOcl) {
		PAR2ProcOCL::unload_runtime();
	}
	
	std::cout << "All tests passed" << std::endl;
	return 0;
}

int main(int argc, char** argv) {
	int ret = real_main(argc, argv);
#if defined(_MSC_VER) && !defined(NDEBUG)
	_CrtDumpMemoryLeaks();
#endif
	return ret;
}
