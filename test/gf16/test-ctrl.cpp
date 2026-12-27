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
}

// Exercise reuse, input-only release, explicit teardown of processing memory,
// and resizing, all with the same controller and a different input each pass.
static void test_cpu_staging() {
	PAR2ProcCPU cpu{IF_LIBUV(loop)};
	PAR2Proc proc;
	const uint16_t exponent = 0;
	auto check = [](bool ok) {
		if(!ok) {
			std::cerr << "CPU staging reuse failed" << std::endl;
			exit(1);
		}
	};
	check(proc.init(4096, {{&cpu, 0, 4096}} IF_LIBUV(, nullptr)));
	cpu.setNumThreads(2);
	check(cpu.init(GF16_AUTO));
	const size_t sizes[] = {4096, 4096, 2048, 4096, 8192};
	unsigned pass = 0;
	for(size_t size : sizes) {
		proc.discardOutput();
		check(proc.setCurrentSliceSize(size));
		check(proc.setRecoverySlices(1, &exponent));
#ifdef USE_LIBUV
		bool done = false;
		check(proc.addInput(src[pass], size, (uint16_t)pass, false, nullptr));
		proc.endInput([&]() { done = true; });
		while(!done) uv_run(loop, UV_RUN_ONCE);
#else
		proc.addInput(src[pass], size, (uint16_t)pass).wait();
		proc.endInput().wait();
#endif
		if(pass == 1) proc.freeInputMem();
#ifdef USE_LIBUV
		done = false;
		proc.getOutput(0, dst[0], [&](bool valid) { check(valid); done = true; });
		while(!done) uv_run(loop, UV_RUN_ONCE);
#else
		check(proc.getOutput(0, dst[0]).get());
#endif
		check(!memcmp(src[pass], dst[0], size));
		if(pass == 2) proc.freeProcessingMem();
		pass++;
	}
	proc.deinit();
	IF_LIBUV(uv_run(loop, UV_RUN_DEFAULT);)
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

static void test_require(bool cond, const char* msg) {
	if(!cond) {
		std::cerr << "Regression test failed: " << msg << std::endl;
		exit(1);
	}
}

static void test_thread_message_queue_popall_into() {
	ThreadMessageQueue<int> q;
	int inlineBuf[8];
	std::vector<int> overflow;

	// Empty queue
	overflow.push_back(999);
	test_require(q.popall_into(inlineBuf, overflow) == 0, "empty popall_into count");
	test_require(overflow.empty(), "empty popall_into clears overflow");

	// Single-item drain
	q.push(42);
	test_require(q.popall_into(inlineBuf, overflow) == 1, "single popall_into count");
	test_require(inlineBuf[0] == 42 && overflow.empty(), "single popall_into value");

	// Exact inline capacity (8 items)
	for(int i = 0; i < 8; i++) q.push(100 + i);
	test_require(q.popall_into(inlineBuf, overflow) == 8, "inline capacity count");
	test_require(overflow.empty(), "inline capacity has no overflow");
	for(int i = 0; i < 8; i++)
		test_require(inlineBuf[i] == 100 + i, "inline capacity FIFO order");

	// Overflow (> inline capacity) and reentrant push after mutex release
	for(int i = 0; i < 20; i++) q.push(i);
	test_require(q.popall_into(inlineBuf, overflow) == 8, "overflow inline count");
	test_require(overflow.size() == 12, "overflow vector count");
	for(size_t i = 0; i < 8; i++) {
		test_require(inlineBuf[i] == (int)i, "overflow inline FIFO order");
		if(i == 0) q.push(999); // simulates reentrant push during callback
	}
	for(size_t i = 0; i < overflow.size(); i++)
		test_require(overflow[i] == (int)(i + 8), "overflow vector FIFO order");
	test_require(q.popall_into(inlineBuf, overflow) == 1, "reentrant push count");
	test_require(inlineBuf[0] == 999 && overflow.empty(), "reentrant push value");
}

#ifdef USE_LIBUV
struct NotifyQueueTester {
	ThreadNotifyQueue<NotifyQueueTester> queue;
	std::vector<int> received;
	bool didReentrant;
	uv_loop_t* localLoop;

	explicit NotifyQueueTester(uv_loop_t* l)
	: queue(l, this, &NotifyQueueTester::onItem), didReentrant(false), localLoop(l) {}

	void onItem(void* item) {
		int val = (int)(uintptr_t)item;
		received.push_back(val);
		if(val == 1000 && !didReentrant) {
			didReentrant = true;
			queue.notify((void*)(uintptr_t)1001);
		}
	}
};

static void test_thread_notify_queue() {
	uv_loop_t localLoop;
	test_require(uv_loop_init(&localLoop) == 0, "notify loop init");
	{
		NotifyQueueTester tester(&localLoop);
		// Single item
		tester.queue.notify((void*)(uintptr_t)7);
		uv_run(&localLoop, UV_RUN_ONCE);
		test_require(tester.received.size() == 1 && tester.received[0] == 7, "notify single item");

		// Exact inline burst (8 items)
		tester.received.clear();
		for(int i = 1; i <= 8; i++) tester.queue.notify((void*)(uintptr_t)i);
		uv_run(&localLoop, UV_RUN_ONCE);
		test_require(tester.received.size() == 8, "notify inline burst count");
		for(int i = 0; i < 8; i++) test_require(tester.received[i] == i + 1, "notify inline burst FIFO");

		// Overflow burst (20 items)
		tester.received.clear();
		for(int i = 1; i <= 20; i++) tester.queue.notify((void*)(uintptr_t)i);
		uv_run(&localLoop, UV_RUN_ONCE);
		test_require(tester.received.size() == 20, "notify overflow burst count");
		for(int i = 0; i < 20; i++) test_require(tester.received[i] == i + 1, "notify overflow burst FIFO");

		// Reentrant notify inside callback
		tester.received.clear();
		tester.queue.notify((void*)(uintptr_t)1000);
		uv_run(&localLoop, UV_RUN_ONCE);
		test_require(tester.didReentrant, "notify reentrant triggered");
		// Drain the follow-up turn scheduled by reentrant notify
		if(tester.received.size() < 2) uv_run(&localLoop, UV_RUN_ONCE);
		test_require(tester.received.size() == 2 && tester.received[0] == 1000 && tester.received[1] == 1001, "notify reentrant FIFO");

		tester.queue.close();
		uv_run(&localLoop, UV_RUN_DEFAULT);
	}
	test_require(uv_loop_close(&localLoop) == 0, "notify loop close");
}

class FakeProcBackend : public IPAR2ProcBackend {
public:
	bool full;
	bool syncCb;
	unsigned addCalls;
	unsigned canAddCalls;
	size_t lastOffsetSize;
	std::vector<uint16_t> seenInputs;
	std::vector<PAR2ProcPlainCb> pendingCbs;

	explicit FakeProcBackend(uv_loop_t* l)
	: IPAR2ProcBackend(l), full(false), syncCb(false), addCalls(0), canAddCalls(0), lastOffsetSize(0) {}

	void setSliceSize(size_t) override {}
	bool setCurrentSliceSize(size_t) override { return true; }
	bool setRecoverySlices(unsigned numSlices, const uint16_t*) override {
		outputExponents.assign(numSlices, 1);
		return true;
	}
	PAR2ProcBackendAddResult canAdd() const override {
		const_cast<FakeProcBackend*>(this)->canAddCalls++;
		return full ? PROC_ADD_FULL : PROC_ADD_OK;
	}
	void addInput(const void*, size_t size, uint16_t inputNum, bool, const PAR2ProcPlainCb& cb) override {
		addCalls++;
		lastOffsetSize = size;
		seenInputs.push_back(inputNum);
		if(syncCb) {
			if(cb) cb();
		} else {
			pendingCbs.push_back(cb);
		}
	}
	void addInput(const void* b, size_t size, const uint16_t* coeffs, bool flush, const PAR2ProcPlainCb& cb) override {
		addInput(b, size, coeffs[0], flush, cb);
	}
	void dummyInput(uint16_t, bool) override {}
	bool fillInput(const void*) override { return true; }
	void flush() override {}
	void getOutput(unsigned, void*, const PAR2ProcOutputCb& cb) override { if(cb) cb(true); }
	void freeProcessingMem() override {}

	void completeAll() {
		std::vector<PAR2ProcPlainCb> cbs;
		cbs.swap(pendingCbs);
		for(auto& cb : cbs) if(cb) cb();
	}
protected:
	void _notifySent(void*) override {}
	void _notifyRecv(void*) override {}
	void _notifyProc(void*) override {}
	void _deinit() override {}
};

static void test_add_preflight_retry() {
	uv_loop_t localLoop;
	test_require(uv_loop_init(&localLoop) == 0, "add preflight loop init");

	uint8_t dummyBuf[256] = {};
	// 1. Two-backend all-success, retry after preflight rejection, and past-end slice
	{
		FakeProcBackend b0(&localLoop), b1(&localLoop);
		PAR2Proc proc;
		test_require(proc.init(128, {{&b0, 0, 64}, {&b1, 64, 64}}), "2-backend init");

		int userCbCalls = 0;
		// All-success path
		test_require(proc.addInput(dummyBuf, 128, 1, false, [&]() { userCbCalls++; }), "all-success addInput");
		test_require(b0.addCalls == 1 && b1.addCalls == 1, "all-success submitted to both");
		b0.completeAll();
		test_require(userCbCalls == 0, "cb waits for both backends");
		b1.completeAll();
		test_require(userCbCalls == 1, "cb fires once after both backends");

		// Reject both submissions while b1 is full
		b1.full = true;
		int oldCbCalls = 0, retryCbCalls = 0;
		test_require(!proc.addInput(dummyBuf, 128, 2, false, [&]() { oldCbCalls++; }), "full backend blocks submission");
		test_require(b0.addCalls == 1 && b1.addCalls == 1, "preflight rejects both backends");
		b0.completeAll();
		test_require(oldCbCalls == 0, "rejected submission does not fire a callback");

		// Retry while b1 still full submits to neither
		test_require(!proc.addInput(dummyBuf, 128, 2, false, [&]() { oldCbCalls++; }), "still-full retry returns false");
		test_require(b0.addCalls == 1 && b1.addCalls == 1, "still-full retry submits nothing");

		// Submit both once b1 is ready
		b1.full = false;
		test_require(proc.addInput(dummyBuf, 128, 2, false, [&]() { retryCbCalls++; }), "retry succeeds");
		test_require(b0.addCalls == 2 && b1.addCalls == 2, "retry submits both once");
		b0.completeAll();
		test_require(retryCbCalls == 0, "retry waits for both");
		b1.completeAll();
		test_require(oldCbCalls == 0 && retryCbCalls == 1, "only the successful retry fires a callback");

		// Follow-up all-success path after retry
		int afterCbCalls = 0;
		test_require(proc.addInput(dummyBuf, 128, 3, false, [&]() { afterCbCalls++; }), "post-retry all-success");
		test_require(b0.addCalls == 3 && b1.addCalls == 3, "post-retry submitted to both");
		b0.completeAll();
		b1.completeAll();
		test_require(afterCbCalls == 1, "post-retry cb fires");

		// Past-end slice: only b0 eligible
		int shortCbCalls = 0;
		test_require(proc.addInput(dummyBuf, 32, 4, false, [&]() { shortCbCalls++; }), "short slice add");
		test_require(b0.addCalls == 4 && b1.addCalls == 3 && b0.lastOffsetSize == 32, "short slice skips b1");
		b0.completeAll();
		test_require(shortCbCalls == 1, "short slice cb fires immediately after b0");

		// Synchronous callback completion inside addInput
		b0.syncCb = true;
		b1.syncCb = true;
		int syncCbCalls = 0;
		test_require(proc.addInput(dummyBuf, 128, 5, false, [&]() { syncCbCalls++; }), "sync cb add");
		test_require(syncCbCalls == 1, "sync cb fired cleanly");

		proc.deinit();
	}

	// 2. Single-backend full -> retry -> success
	{
		FakeProcBackend b0(&localLoop);
		PAR2Proc proc;
		test_require(proc.init(64, {{&b0, 0, 64}}), "1-backend init");
		b0.full = true;
		int cbCalls = 0;
		test_require(!proc.addInput(dummyBuf, 64, 1, false, [&]() { cbCalls++; }), "1-backend full returns false");
		test_require(b0.addCalls == 0, "1-backend full submits nothing");
		b0.full = false;
		test_require(proc.addInput(dummyBuf, 64, 1, false, [&]() { cbCalls++; }), "1-backend retry succeeds");
		test_require(b0.addCalls == 1, "1-backend retry submits once");
		b0.completeAll();
		test_require(cbCalls == 1, "1-backend cb fires");
		proc.deinit();
	}

	// 3. >64 backends fallback path (65 backends)
	{
		std::vector<std::unique_ptr<FakeProcBackend>> owns;
		std::vector<PAR2ProcBackendAlloc> allocs;
		for(size_t i = 0; i < 65; i++) {
			owns.emplace_back(new FakeProcBackend(&localLoop));
			allocs.push_back({owns.back().get(), i * 2, 2});
		}
		PAR2Proc proc;
		test_require(proc.init(130, allocs), "65-backend init");

		owns[64]->full = true;
		int cbCalls = 0;
		test_require(!proc.addInput(dummyBuf, 130, 10, false, [&]() { cbCalls++; }), "65-backend preflight fails");
		for(size_t i = 0; i < 64; i++) test_require(owns[i]->addCalls == 0, "65-backend preflight rejects all");
		test_require(owns[64]->addCalls == 0, "65-backend last skipped when full");

		owns[64]->full = false;
		test_require(proc.addInput(dummyBuf, 130, 10, false, [&]() { cbCalls++; }), "65-backend retry");
		for(size_t i = 0; i < 65; i++) test_require(owns[i]->addCalls == 1, "65-backend retry submits all");
		for(size_t i = 0; i < 65; i++) owns[i]->completeAll();
		test_require(cbCalls == 1, "65-backend cb fires once");

		proc.deinit();
	}

	uv_run(&localLoop, UV_RUN_DEFAULT);
	test_require(uv_loop_close(&localLoop) == 0, "add preflight loop close");
}
#endif

static void compute_ref(size_t sliceSize, size_t lastSliceSize, unsigned numInputs, unsigned numOutputs) {
	for(unsigned output = 0; output < numOutputs; output++) {
		memset(ref[output], 0, REGION_SIZE);
		for(unsigned region = 0; region < numInputs; region++) {
			size_t regionSize = region == numInputs - 1 ? lastSliceSize : sliceSize;
			uint16_t coeff = gfmat_coeff(inputIndicies[region], outputIndicies[output]);
			for(size_t i = 0; i < regionSize / sizeof(uint16_t); i++)
				ref[output][i] ^= gf16_mul_le(src[region][i], coeff);
			if(regionSize & 1) {
				size_t idx = regionSize / sizeof(uint16_t);
				uint16_t lastword = src[region][idx];
				memset(((uint8_t*)&lastword) + 1, 0, 1);
				ref[output][idx] ^= gf16_mul_le(lastword, coeff);
			}
		}
	}
}

static void run_cpu_multipass_test(bool splitTwoBackends) {
	const size_t fullSlice = REGION_SIZE;
	const unsigned numInputs = 16;
	const unsigned numOutputs = 8;
	const int threadSchedule[] = {4, 4, 8, 2, 4, 4};
	const size_t sliceSchedule[] = {fullSlice, fullSlice, fullSlice, fullSlice, fullSlice - 1024, fullSlice};
	const bool dummySchedule[] = {false, false, false, false, false, true};
	const unsigned numPasses = sizeof(threadSchedule) / sizeof(threadSchedule[0]);

	auto* par2 = new PAR2Proc();
	auto* cpu0 = new PAR2ProcCPU(IF_LIBUV(loop));
	PAR2ProcCPU* cpu1 = splitTwoBackends ? new PAR2ProcCPU(IF_LIBUV(loop)) : nullptr;
	std::vector<PAR2ProcBackendAlloc> allocs;
	if(splitTwoBackends) {
		size_t half = fullSlice / 2;
		allocs.push_back({cpu0, 0, half});
		allocs.push_back({cpu1, half, fullSlice - half});
	} else {
		allocs.push_back({cpu0, 0, fullSlice});
	}

#ifdef USE_LIBUV
	unsigned completions[numPasses][numInputs] = {};
#endif
	unsigned pass = 0;
	unsigned input = 0;
	bool done = false;
	bool deinited = false;
	std::function<void()> startPass;
	std::function<void(unsigned)> feed;

	auto finishAll = [&]() {
		done = true;
#ifdef USE_LIBUV
		par2->deinit([&]() { deinited = true; });
#else
		par2->deinit();
		deinited = true;
#endif
	};

	auto finishPass = [&]() {
#ifdef USE_LIBUV
		for(unsigned i = 0; i < numInputs; i++)
			test_require(completions[pass][i] == (dummySchedule[pass] ? 0u : 1u), "one callback per transferred input");
#endif
		if(dummySchedule[pass]) {
			par2->discardOutput();
			if(++pass == numPasses) {
				finishAll();
				return;
			}
			startPass();
			return;
		}

		size_t curSlice = sliceSchedule[pass];
		compute_ref(curSlice, curSlice, numInputs, numOutputs);
		auto doneCount = std::make_shared<unsigned>(0);
		for(unsigned o = 0; o < numOutputs; o++) {
			auto outCb = [&, o, curSlice, doneCount](bool cksumOk) {
				test_require(cksumOk, "multipass checksum valid");
				test_require(memcmp(dst[o], ref[o], curSlice) == 0, "multipass output matches reference");
				if(++(*doneCount) == numOutputs) {
					par2->discardOutput();
					if(++pass == numPasses) {
						finishAll();
						return;
					}
					startPass();
				}
			};
#ifdef USE_LIBUV
			par2->getOutput(o, dst[o], outCb);
#else
			outCb(par2->getOutput(o, dst[o]).get());
#endif
		}
	};

	feed = [&](unsigned) {
		if(pass >= numPasses || input >= numInputs) return;
		size_t curSlice = sliceSchedule[pass];
		while(1) {
			IF_NOT_LIBUV(par2->waitForAdd());
			bool added = dummySchedule[pass]
				? par2->dummyInput(curSlice, inputIndicies[input])
#ifdef USE_LIBUV
				: par2->addInput(src[input], curSlice, inputIndicies[input], false, [&, pass, input]() {
					test_require(++completions[pass][input] == 1, "duplicate input callback");
				});
#else
				: (par2->addInput(src[input], curSlice, inputIndicies[input], false), true);
#endif
#ifdef USE_LIBUV
			if(!added) break;
#else
			(void)added;
#endif
			if(++input == numInputs) {
#ifdef USE_LIBUV
				par2->endInput(finishPass);
#else
				par2->endInput().wait();
				finishPass();
#endif
				break;
			}
		}
	};

	startPass = [&]() {
		size_t curSlice = sliceSchedule[pass];
		if(splitTwoBackends) {
			size_t half = curSlice / 2;
			half &= ~(size_t)1;
			test_require(par2->setCurrentSliceSize(curSlice, {{0, half}, {half, curSlice - half}}), "split setCurrentSliceSize");
		} else {
			test_require(par2->setCurrentSliceSize(curSlice), "single setCurrentSliceSize");
		}
		cpu0->setNumThreads(threadSchedule[pass]);
		if(cpu1) cpu1->setNumThreads(std::max(1, threadSchedule[pass] / 2));
		test_require(par2->setRecoverySlices(numOutputs, outputIndicies), "multipass setRecoverySlices");
		input = 0;
		feed(0);
	};

	test_require(par2->init(fullSlice, allocs IF_LIBUV(, feed)), "multipass init");
	test_require(cpu0->init(GF16_AUTO), "multipass cpu0 init");
	if(cpu1) test_require(cpu1->init(GF16_AUTO), "multipass cpu1 init");

	startPass();
#ifdef USE_LIBUV
	uv_run(loop, UV_RUN_DEFAULT);
#endif
	test_require(done && deinited, "multipass completed and deinited");
	delete par2;
	delete cpu0;
	delete cpu1;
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
	
	if(useCpu) test_cpu_staging();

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
#else
	while(testRunner());
#endif
	
	if(useCpu && !useOcl) {
		test_thread_message_queue_popall_into();
#ifdef USE_LIBUV
		test_thread_notify_queue();
		test_add_preflight_retry();
#endif
		run_cpu_multipass_test(false);
		run_cpu_multipass_test(true);
	}

#ifdef USE_LIBUV
	uv_loop_close(loop);
	delete loop;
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
