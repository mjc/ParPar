#include "controller_cpu.h"
#include "cpu_topology.h"
#include "../src/platform.h"
#include "gfmat_coeff.h"
#include <cassert>

#ifndef MIN
# define MIN(a, b) ((a)<(b) ? (a) : (b))
#endif
#ifndef MAX
# define MAX(a, b) ((a)>(b) ? (a) : (b))
#endif
#define CEIL_DIV(a, b) (((a) + (b)-1) / (b))
#define ROUND_DIV(a, b) (((a) + ((b)>>1)) / (b))

PAR2ProcCPUStaging::~PAR2ProcCPUStaging() {
	if(src) ALIGN_FREE(src);
}

/** initialization **/
PAR2ProcCPU::PAR2ProcCPU(IF_LIBUV(uv_loop_t* _loop,) int stagingAreas)
: IPAR2ProcBackend(IF_LIBUV(_loop)), sliceSize(0), numThreads(0), gf(NULL), targetChunkLen(0), chunkLen(0), staging(stagingAreas), autoInputBatchSize(true), explicitMinInBatchSize(0), maxInputBatchSize(0), defaultInputBatchSize(12), domainL3Size(0), memProcessing(NULL), transferRR(0), nextBatchSeq(0), nextSubmitSeq(0), kernelSubmitting(false) {
	size_t ignoredL2 = 0;
	detect_cpu_cache_sizes(ignoredL2, domainL3Size);
	// default number of threads = number of CPUs available
	setNumThreads(-1);
#ifdef DEBUG_STAT_THREAD_EMPTY
	endSignalled = false;
	statWorkerIdleEvents = 0;
#endif
}

bool PAR2ProcCPU::setCpuAffinity(const std::vector<int>& cpus) {
	for(const auto& t : transferThreads)
		if(t && t->isStarted()) return false;
	for(const auto& w : thWorkers) {
		if(w && w->isStarted())
			return false;
	}
	cpuAffinity = cpus;
	for(auto& t : transferThreads) if(t) t->cpuAffinity = cpus;
	for(auto& w : thWorkers) {
		if(w) w->cpuAffinity = cpus;
	}
	return true;
}

std::vector<PAR2ProcCPUDomainSlice> PAR2ProcCPU::planDomainSlicesForDomains(
	const std::vector<CpuCacheDomain>& domains,
	size_t sliceOffset, size_t sliceSize, int totalThreads, size_t minSlicePerDomain
) {
	std::vector<PAR2ProcCPUDomainSlice> plan;
	if(totalThreads <= 0)
		totalThreads = hardware_concurrency();
	if(domains.size() <= 1 || totalThreads < (int)domains.size())
		return plan;
	if(minSlicePerDomain > 0 && sliceSize / domains.size() < minSlicePerDomain)
		return plan;
	if(sliceSize < domains.size() * 2)
		return plan;

	size_t totalWeight = 0;
	for(const auto& d : domains)
		totalWeight += d.cpus.empty() ? 1 : d.cpus.size();
	if(!totalWeight) return plan;

	plan.resize(domains.size());
	size_t pos = 0;
	int assignedThreads = 0;
	for(size_t i = 0; i < domains.size(); i++) {
		size_t weight = domains[i].cpus.empty() ? 1 : domains[i].cpus.size();
		size_t len;
		int domThreads;
		if(i + 1 == domains.size()) {
			len = sliceSize - pos;
			domThreads = totalThreads - assignedThreads;
		} else {
			size_t remainingDomains = domains.size() - 1 - i;
			size_t maxLen = sliceSize - pos - remainingDomains * 2;
			len = (size_t)(((uint64_t)sliceSize * (uint64_t)weight) / (uint64_t)totalWeight);
			if(len >= 4096) len &= ~(size_t)4095;
			else len &= ~(size_t)1;
			if(len < 2) len = 2;
			if(len > maxLen) len = maxLen & ~(size_t)1;

			int maxThreads = totalThreads - assignedThreads - (int)remainingDomains;
			domThreads = (int)(((uint64_t)totalThreads * (uint64_t)weight + (uint64_t)(totalWeight / 2)) / (uint64_t)totalWeight);
			if(domThreads < 1) domThreads = 1;
			if(domThreads > maxThreads) domThreads = maxThreads;
		}
		if(domThreads < 1) domThreads = 1;
		if(len < 2 || (minSlicePerDomain > 0 && len < minSlicePerDomain))
			return std::vector<PAR2ProcCPUDomainSlice>();
		plan[i].offset = sliceOffset + pos;
		plan[i].size = len;
		plan[i].threads = domThreads;
		plan[i].cpus = domains[i].cpus;
		plan[i].l2Size = domains[i].l2Size;
		plan[i].l3Size = domains[i].l3Size;
		pos += len;
		assignedThreads += domThreads;
	}
	return plan;
}

std::vector<PAR2ProcCPUDomainSlice> PAR2ProcCPU::planDomainSlices(
	size_t sliceOffset, size_t sliceSize, int totalThreads, size_t minSlicePerDomain
) {
	if(totalThreads == 1 || sliceSize < 4)
		return std::vector<PAR2ProcCPUDomainSlice>();
	if(minSlicePerDomain > 0 && sliceSize / 2 < minSlicePerDomain)
		return std::vector<PAR2ProcCPUDomainSlice>();
#if (defined(__linux) || defined(__linux__)) && defined(CPU_ZERO) && defined(CPU_ISSET) && defined(CPU_SETSIZE) && defined(CPU_CLR)
	if(gf16_cpu_topology_detail::single_cache_domain())
		return std::vector<PAR2ProcCPUDomainSlice>();
#endif
	auto domains = detect_cpu_cache_domains();
	return planDomainSlicesForDomains(domains, sliceOffset, sliceSize, totalThreads, minSlicePerDomain);
}

void PAR2ProcCPU::setSliceSize(size_t _sliceSize) {
	sliceSize = _sliceSize;
}

void PAR2ProcCPU::setNumThreads(int threads) {
	if(threads < 0) {
		threads = hardware_concurrency();
	}
	numThreads = threads;
	if(!gf) return;
	
	int oldThreads = (int)thWorkers.size();
	if(threads != oldThreads) {
		for(int i=oldThreads-1; i>=threads; i--)
			thWorkers[i]->end();
		thWorkers.resize(threads);
		for(int i=oldThreads; i<threads; i++) {
			thWorkers[i].reset(new MessageThread(PAR2ProcCPU::compute_worker, this));
			thWorkers[i]->lowPrio = true;
			thWorkers[i]->name = "gf_worker";
			thWorkers[i]->cpuAffinity = cpuAffinity;
		}
	}
	
	int wantedTransfer = threads > 1 ? MIN(4, MAX(1, threads / 2)) : 1;
	int oldTransfer = (int)transferThreads.size();
	if(wantedTransfer != oldTransfer) {
		for(int i=oldTransfer-1; i>=wantedTransfer; i--)
			transferThreads[i]->end();
		transferThreads.resize(wantedTransfer);
		for(int i=oldTransfer; i<wantedTransfer; i++) {
			transferThreads[i].reset(new MessageThread(PAR2ProcCPU::transfer_slice, this));
			transferThreads[i]->name = "gf_transfer";
			transferThreads[i]->cpuAffinity = cpuAffinity;
		}
	}
	
	if(threads != oldThreads && alignedCurrentSliceSize) calcChunkSize();
}

bool PAR2ProcCPU::init(Galois16Methods method, unsigned _inputGrouping, size_t _chunkLen) {
	_deinit();
	bool ret = true;
	
	// TODO: accept & pass on hint info
	gf = new Galois16Mul(method);
	const Galois16MethodInfo& info = gf->info();
	targetChunkLen = _chunkLen ? _chunkLen : info.idealChunkSize;
	chunkLen = targetChunkLen;
	alignment = info.alignment;
	stride = info.stride;
	autoInputBatchSize = (_inputGrouping == 0);
	explicitMinInBatchSize = 0;
	// round 12 to nearest idealInputMultiple
	defaultInputBatchSize = (12 + info.idealInputMultiple/2);
	defaultInputBatchSize -= defaultInputBatchSize % info.idealInputMultiple;
	if(defaultInputBatchSize < info.idealInputMultiple) defaultInputBatchSize = info.idealInputMultiple;
	if(autoInputBatchSize && maxInputBatchSize > 0 && maxInputBatchSize < defaultInputBatchSize)
		defaultInputBatchSize = maxInputBatchSize;
	inputBatchSize = _inputGrouping ? _inputGrouping : defaultInputBatchSize;
	minInBatchSize = inputBatchSize;
	
	alignedSliceSize = gf->alignToStride(sliceSize) + stride; // add extra stride, because checksum requires an extra block
	alignedCurrentSliceSize = 0;
	for(auto& area : staging) {
		// setup indicators to know if buffers are being used
		area.setIsActive(false);
		area.prepDone = 0;
		area.prepTarget = 0;
		area.prepReady = false;
		area.batchSeq = 0;
	}
	nextBatchSeq = 0;
	nextSubmitSeq = 0;
	transferRR = 0;
	kernelSubmitting = false;
	if(!reallocMemInput()) // allocate input staging area
		ret = false;
	processingAdd = false;
	
	setNumThreads(numThreads); // init scratch/workers
	setCurrentSliceSize(sliceSize); // default slice chunk size = declared slice size
	
	currentStagingArea = currentStagingInputs = 0;
	statBatchesStarted = 0;
	
	return ret;
}

bool PAR2ProcCPU::reallocMemInput(unsigned batchSize) {
	unsigned targetBatch = batchSize ? batchSize : inputBatchSize;
	std::vector<void*> newBufs(staging.size(), nullptr);
	for(size_t i = 0; i < staging.size(); i++) {
		ALIGN_ALLOC(newBufs[i], (size_t)targetBatch * alignedSliceSize, alignment);
		if(!newBufs[i]) {
			for(size_t j = 0; j < i; j++)
				ALIGN_FREE(newBufs[j]);
			return false;
		}
	}
	for(size_t i = 0; i < staging.size(); i++) {
		if(staging[i].src) ALIGN_FREE(staging[i].src);
		staging[i].src = newBufs[i];
	}
	return true;
}

void PAR2ProcCPU::calcChunkSize() {
	if(!currentSliceSize) {
		chunkLen = targetChunkLen;
		numChunks = 0;
		return;
	}
	// split the slice evenly across threads
	size_t targetThreadChunk = CEIL_DIV(alignedCurrentSliceSize, numThreads);
	size_t baseChunkLen = targetChunkLen ? targetChunkLen : chunkLen;

	// if the per-thread size is much smaller than our target, scale it up and split by output as well
	if(targetThreadChunk <= baseChunkLen/2) {
		numChunks = ROUND_DIV(alignedCurrentSliceSize, baseChunkLen);
		if(numChunks < 1) numChunks = 1;
	} else {
		numChunks = ROUND_DIV(targetThreadChunk, baseChunkLen);
		if(numChunks < 1) numChunks = 1;
		numChunks *= numThreads;
	}

	chunkLen = gf->alignToStride(CEIL_DIV(alignedCurrentSliceSize, numChunks)); // we'll assume that input chunks are memory aligned here

	// fix up numChunks with actual number (since it may have changed from aligning/rounding)
	numChunks = CEIL_DIV(alignedCurrentSliceSize, chunkLen);
}

bool PAR2ProcCPU::setCurrentSliceSize(size_t newSliceSize) {
	currentSliceSize = newSliceSize;
	alignedCurrentSliceSize = gf->alignToStride(currentSliceSize) + stride; // add extra stride, because checksum requires an extra block
	
	bool ret = true;
	if(currentSliceSize > sliceSize) { // should never happen, but we'll support this case anyway
		// need to upsize allocation
		sliceSize = currentSliceSize;
		alignedSliceSize = alignedCurrentSliceSize;
		bool needOutput = memProcessing && !outputExponents.empty();
		freeProcessingMem();
		ret = reallocMemInput();
		if(needOutput) {
			ALIGN_ALLOC(memProcessing, outputExponents.size() * alignedSliceSize, alignment);
			if(!memProcessing) ret = false;
		}
	}
	calcChunkSize();
	if(ret && !outputExponents.empty() && stagingActiveCount_get() == 0 && currentStagingInputs == 0) {
		unsigned prevBatch = inputBatchSize;
		if(!updateAutoInputBatchSize(outputExponents.size()))
			return false;
		if(inputBatchSize != prevBatch) {
			for(auto& area : staging)
				area.procCoeffs.resize(outputExponents.size() * inputBatchSize);
		}
	}

	return ret;
}

void PAR2ProcCPU::setMinInputBatchSize(unsigned size) {
	explicitMinInBatchSize = size;
	minInBatchSize = size ? MIN(size, inputBatchSize) : inputBatchSize;
}

void PAR2ProcCPU::setMaxInputBatchSize(unsigned size) {
	maxInputBatchSize = size;
	if(autoInputBatchSize && gf && size > 0 && size < defaultInputBatchSize) {
		defaultInputBatchSize = size;
		if(stagingActiveCount_get() == 0 && currentStagingInputs == 0 && inputBatchSize > size) {
			if(!staging[0].src || reallocMemInput(size)) {
				inputBatchSize = size;
				minInBatchSize = explicitMinInBatchSize ? MIN(explicitMinInBatchSize, inputBatchSize) : inputBatchSize;
				if(!outputExponents.empty()) {
					for(auto& area : staging)
						area.procCoeffs.resize(outputExponents.size() * inputBatchSize);
				}
			}
		}
	}
}

void PAR2ProcCPU::setL3CacheSize(size_t l3Bytes) {
	domainL3Size = l3Bytes;
}

unsigned PAR2ProcCPU::calcAutoInputBatchSize(
	unsigned defaultBatch, unsigned idealMultiple, size_t sliceSize,
	unsigned numOutputs, unsigned stagingAreas, size_t l3Size,
	unsigned minBatch
) {
	if(!defaultBatch || !l3Size || !sliceSize || !numOutputs || !stagingAreas)
		return defaultBatch;

	size_t halfL3 = l3Size / 2;
	// Only shrink batch size when output accumulation fits in half of L3.
	// Once memProcessing exceeds L3/2, shrinking inputBatchSize increases DRAM passes.
	if((size_t)numOutputs > halfL3 / sliceSize)
		return defaultBatch;

	// Packing reads source data while workers consume the previous batch.
	// Leave 1/8 of L3 free beyond the output and staging budgets. Using the
	// entire cache for those buffers can make packing slower than full batches.
	const size_t stagingBudget = (l3Size / 8) * 3;
	size_t maxB = (stagingBudget / sliceSize) / stagingAreas;
	// Keep the default if fewer than two inputs fit per staging area.
	if(maxB < 2 || maxB >= defaultBatch)
		return defaultBatch;

	unsigned mult = idealMultiple ? idealMultiple : 1;
	unsigned chosen;
	if(maxB >= mult) {
		chosen = (unsigned)(maxB - (maxB % mult));
	} else if(mult > 1 && maxB >= mult / 2 && mult / 2 >= 2) {
		chosen = mult / 2;
	} else {
		chosen = (unsigned)maxB;
	}

	unsigned floorB = (minBatch > 2) ? minBatch : 2;
	if(chosen < floorB) chosen = floorB;
	if(chosen > defaultBatch) chosen = defaultBatch;
	return chosen;
}

bool PAR2ProcCPU::updateAutoInputBatchSize(unsigned numOutputs) {
	if(!autoInputBatchSize || !gf || !numOutputs || !sliceSize || staging.empty())
		return true;
	if(stagingActiveCount_get() != 0 || currentStagingInputs != 0)
		return true;

	const Galois16MethodInfo& info = gf->info();
	size_t effSlice = currentSliceSize ? currentSliceSize : sliceSize;
	unsigned target = calcAutoInputBatchSize(
		defaultInputBatchSize, info.idealInputMultiple, effSlice,
		numOutputs, (unsigned)staging.size(), domainL3Size,
		explicitMinInBatchSize
	);

	if(target != inputBatchSize) {
		if(staging[0].src && !reallocMemInput(target))
			return false;
		inputBatchSize = target;
		minInBatchSize = explicitMinInBatchSize ? MIN(explicitMinInBatchSize, inputBatchSize) : inputBatchSize;
	}
	return true;
}

bool PAR2ProcCPU::setRecoverySlices(unsigned numSlices, const uint16_t* exponents) {
	// TODO: consider throwing if numSlices > previously set, or some mechanism to resize buffer
	
	outputExponents.clear();
	if(!numSlices) return true;
	
	if(!updateAutoInputBatchSize(numSlices))
		return false;

	outputExponents.resize(numSlices, 1); // default to 1 to bypass output==0 add shortcut (if we're going with custom coeffs)
	if(exponents)
		memcpy(outputExponents.data(), exponents, numSlices * sizeof(uint16_t));
	
	for(auto& area : staging)
		area.procCoeffs.resize(numSlices * inputBatchSize);
	
	if(!memProcessing) {
		// allocate processing area
		// TODO: see if we can get an aligned calloc and set processingAdd = true
		// (investigate mmap or just use calloc and align ourself)
		// (will need to be careful with discard_output)
		ALIGN_ALLOC(memProcessing, numSlices * alignedSliceSize, alignment);
	}
	return memProcessing != nullptr;
}

void PAR2ProcCPU::freeProcessingMem() {
	freeInputMem();
	if(memProcessing) {
		ALIGN_FREE(memProcessing);
		memProcessing = NULL;
	}
}
void PAR2ProcCPU::_deinit() {
	for(auto& t : transferThreads)
		t->end();
	for(auto& t : transferThreads)
		t->join();
	for(auto& worker : thWorkers)
		worker->end();
	// wait for workers to clean up before free'ing more memory
	for(auto& worker : thWorkers)
		worker->join();
	
	for(auto& area : staging) {
		area.procCoeffs.clear();
		area.computeReqs.clear();
	}
	
	freeProcessingMem();
	
	delete gf;
	gf = NULL;
}

PAR2ProcCPU::~PAR2ProcCPU() {
	deinit();
}

/** prepare **/
struct PAR2ProcCPU::transfer_data {
	bool finish; // false = prepare, true = finish
	
	void* dst;
	const void* src;
	size_t size;
	unsigned index;
	size_t chunkLen;
	unsigned numBufs;
	
	// prepare specific
	size_t dstLen;
	unsigned inBufId;
	NOTIFY_DECL(cbPrep, promPrep);
	
	// finish specific
	NOTIFY_BOOL_DECL(cbOut, promOut);
	int cksumSuccess;
};

void PAR2ProcCPU::drainReadyBatches() {
	std::unique_lock<std::mutex> lk(submitMu);
	if(kernelSubmitting) return;
	kernelSubmitting = true;
	while(true) {
		int readyIdx = -1;
		unsigned readyCount = 0;
		for(unsigned i = 0; i < staging.size(); i++) {
			auto& area = staging[i];
			if(area.prepReady && area.batchSeq == nextSubmitSeq) {
				readyIdx = (int)i;
				readyCount = area.prepTarget;
				area.prepDone = 0;
				area.prepTarget = 0;
				area.prepReady = false;
				nextSubmitSeq++;
				break;
			}
		}
		if(readyIdx < 0) {
			kernelSubmitting = false;
			return;
		}
		lk.unlock();
		run_kernel((unsigned)readyIdx, readyCount);
		lk.lock();
	}
}

// prepare thread process function
void PAR2ProcCPU::transfer_slice(void* _parent, ThreadMessageQueue<void*>& q) {
	auto parent = static_cast<PAR2ProcCPU*>(_parent);
	struct transfer_data* data;
	while((data = static_cast<struct transfer_data*>(q.pop())) != NULL) {
		if(data->finish) {
			data->cksumSuccess = parent->gf->finish_packed_cksum(data->dst, data->src, data->size, data->numBufs, data->index, data->chunkLen);
			NOTIFY_DONE(data, parent->_queueRecv, data->promOut, data->cksumSuccess);
		} else {
			if(data->src) {
				parent->gf->prepare_packed_cksum(data->dst, data->src, data->size, data->dstLen, data->numBufs, data->index, data->chunkLen);
				bool ready = false;
				{
					std::lock_guard<std::mutex> lk(parent->submitMu);
					auto& area = parent->staging[data->inBufId];
					area.prepDone++;
					if(area.prepTarget && area.prepDone == area.prepTarget) {
						area.prepReady = true;
						ready = true;
					}
				}
				if(ready)
					parent->drainReadyBatches();
			}
			
			// signal main thread that prepare has completed so input buffer can be reused
			NOTIFY_DONE(data, parent->_queueSent, data->promPrep);
		}
		IF_NOT_LIBUV(delete data);
	}
}

#ifdef USE_LIBUV
void PAR2ProcCPU::_notifySent(void* _req) {
	auto data = static_cast<struct transfer_data*>(_req);
	pendingInCallbacks--;
	// A callback may immediately submit another input using this request.
	PAR2ProcPlainCb cb;
	cb.swap(data->cbPrep);
	bool notify = data->src != nullptr;
	freeInputTransfers.emplace_back(data);
	if(notify && cb) cb();
	
	// handle possibility of _notifySent being called after the last _notifyProc
	if(endSignalled && isEmpty() && progressCb) progressCb(0);
}
#endif

PAR2ProcBackendAddResult PAR2ProcCPU::canAdd() const {
	// NOTE: if add fails due to being full, client resubmitting may be vulnerable to race conditions if it adds an event listener after completion event gets fired
	if(staging[currentStagingArea].getIsActive()) return PROC_ADD_FULL;
	return staging[(currentStagingArea == 0 ? staging.size() : currentStagingArea)-1].getIsActive()
		? PROC_ADD_OK_BUSY
		: PROC_ADD_OK;
}
#ifndef USE_LIBUV
void PAR2ProcCPU::waitForAdd() {
	IPAR2ProcBackend::_waitForAdd(staging[currentStagingArea]);
}
#endif

FUTURE_RETURN_T PAR2ProcCPU::addInput(const void* buffer, size_t size, uint16_t inputNum, bool flush  IF_LIBUV(, const PAR2ProcPlainCb& cb)) {
	IF_NOT_LIBUV(return) _addInput(buffer, size, inputNum, flush IF_LIBUV(, cb));
}
FUTURE_RETURN_T PAR2ProcCPU::addInput(const void* buffer, size_t size, const uint16_t* coeffs, bool flush  IF_LIBUV(, const PAR2ProcPlainCb& cb)) {
	IF_NOT_LIBUV(return) _addInput(buffer, size, coeffs, flush IF_LIBUV(, cb));
}

template<typename T>
FUTURE_RETURN_T PAR2ProcCPU::_addInput(const void* buffer, size_t size, T inputNumOrCoeffs, bool flush  IF_LIBUV(, const PAR2ProcPlainCb& cb)) {
	IF_LIBUV(assert(!endSignalled));
	auto& area = staging[currentStagingArea];
	assert(!area.getIsActive());
	if(!staging[0].src) reallocMemInput();
	
	set_coeffs(area, currentStagingInputs, inputNumOrCoeffs);
	transfer_data* data;
#ifdef USE_LIBUV
	if(!freeInputTransfers.empty()) {
		data = freeInputTransfers.back().release();
		freeInputTransfers.pop_back();
	} else
#endif
		data = new transfer_data;
	data->finish = false;
	data->src = buffer;
	data->size = size;
	data->dst = area.src;
	data->dstLen = alignedCurrentSliceSize - stride;
	data->numBufs = inputBatchSize;
	data->index = currentStagingInputs++;
	data->chunkLen = chunkLen;
	IF_LIBUV(data->cbPrep = cb);
	
	unsigned submitInBufs = (flush || currentStagingInputs == inputBatchSize || (
		// allow submitting early if there's no active processing
		stagingActiveCount_get() == 0 && staging.size() > 1 && currentStagingInputs >= minInBatchSize
	)) ? currentStagingInputs : 0;
	data->inBufId = currentStagingArea;
	
	if(submitInBufs) {
		stagingActiveCount_inc();
		area.setIsActive(true); // lock this buffer until processing is complete
		statBatchesStarted++;
		{
			std::lock_guard<std::mutex> lk(submitMu);
			area.prepTarget = submitInBufs;
			area.batchSeq = nextBatchSeq++;
		}
		currentStagingInputs = 0;
		if(++currentStagingArea == staging.size())
			currentStagingArea = 0;
	}
	
	IF_LIBUV(pendingInCallbacks++);
	IF_NOT_LIBUV(auto future = data->promPrep.get_future());
	transferThreads[transferRR++ % transferThreads.size()]->send(data);
	
	IF_NOT_LIBUV(return future);
}

void PAR2ProcCPU::dummyInput(uint16_t inputNum, bool flush) {
	IF_LIBUV(assert(!endSignalled));
	auto& area = staging[currentStagingArea];
	assert(!area.getIsActive());
	if(!staging[0].src) reallocMemInput();
	
	set_coeffs(area, currentStagingInputs, inputNum);
	currentStagingInputs++;
	
	bool submit = (flush || currentStagingInputs == inputBatchSize || (
		stagingActiveCount_get() == 0 && staging.size() > 1 && currentStagingInputs >= minInBatchSize
	));

	unsigned count = currentStagingInputs;
	if(submit) {
		stagingActiveCount_inc();
		area.setIsActive(true); // lock this buffer until processing is complete
		statBatchesStarted++;
		currentStagingInputs = 0;
		if(++currentStagingArea == staging.size())
			currentStagingArea = 0;
	}

	bool ready = false;
	{
		std::lock_guard<std::mutex> lk(submitMu);
		area.prepDone++;
		if(submit) {
			area.prepTarget = count;
			area.batchSeq = nextBatchSeq++;
		}
		if(area.prepTarget && area.prepDone == area.prepTarget) {
			area.prepReady = true;
			ready = true;
		}
	}
	if(ready)
		drainReadyBatches();
}

bool PAR2ProcCPU::fillInput(const void* buffer) {
	IF_LIBUV(assert(!endSignalled));
	if(!staging[0].src) reallocMemInput();
	
	gf->prepare_packed_cksum(staging[currentStagingArea].src, buffer, currentSliceSize, alignedCurrentSliceSize - stride, inputBatchSize, currentStagingInputs, chunkLen);
	if(++currentStagingInputs == inputBatchSize) {
		currentStagingInputs = 0;
		if(++currentStagingArea == staging.size()) {
			currentStagingArea = 0;
			return true; // all filled
		}
	}
	return false;
}

void PAR2ProcCPU::set_coeffs(PAR2ProcCPUStaging& area, unsigned idx, uint16_t inputNum) {
	// TODO: check if exponents have been set?
	uint16_t inputLog = gfmat_input_log(inputNum);
	auto& coeffs = area.procCoeffs;
	for(unsigned out=0; out<outputExponents.size(); out++) {
		coeffs[idx + out*inputBatchSize] = gfmat_coeff_from_log(inputLog, outputExponents[out]);
	}
}
void PAR2ProcCPU::set_coeffs(PAR2ProcCPUStaging& area, unsigned idx, const uint16_t* inputCoeffs) {
	auto& coeffs = area.procCoeffs;
	for(unsigned out=0; out<outputExponents.size(); out++) {
		coeffs[idx + out*inputBatchSize] = inputCoeffs[out];
	}
}

void PAR2ProcCPU::flush() {
	if(!currentStagingInputs) return; // no inputs to flush
	
	unsigned bufId = currentStagingArea;
	unsigned count = currentStagingInputs;
	
	stagingActiveCount_inc();
	staging[bufId].setIsActive(true); // lock this buffer until processing is complete
	statBatchesStarted++;
	currentStagingInputs = 0;
	if(++currentStagingArea == staging.size())
		currentStagingArea = 0;
	
	bool ready = false;
	{
		std::lock_guard<std::mutex> lk(submitMu);
		auto& area = staging[bufId];
		area.prepTarget = count;
		area.batchSeq = nextBatchSeq++;
		if(area.prepDone == area.prepTarget) {
			area.prepReady = true;
			ready = true;
		}
	}
	if(ready)
		drainReadyBatches();
}

/** finish **/
#ifdef USE_LIBUV
void PAR2ProcCPU::_notifyRecv(void* _req) {
	auto data = static_cast<struct transfer_data*>(_req);
	pendingOutCallbacks--;
	// signal output ready
	data->cbOut(data->cksumSuccess);
	delete data;
	
	if(pendingOutCallbacks < 1 && deinitCallback) deinit(deinitCallback);
}
#endif

FUTURE_RETURN_BOOL_T PAR2ProcCPU::getOutput(unsigned index, void* output  IF_LIBUV(, const PAR2ProcOutputCb& cb)) {
	struct transfer_data* data = new struct transfer_data;
	data->finish = true;
	data->src = memProcessing;
	data->size = currentSliceSize;
	data->dst = output;
	data->numBufs = outputExponents.size();
	data->index = index;
	data->chunkLen = chunkLen;
#ifdef USE_LIBUV
	data->cbOut = cb;
	pendingOutCallbacks++;
#else
	auto future = data->promOut.get_future();
#endif
	transferThreads[transferRR++ % transferThreads.size()]->send(data);
	
	IF_NOT_LIBUV(return future);
}


/** main processing **/
typedef PAR2ProcCPUComputeReq compute_req;

void PAR2ProcCPU::compute_worker(void* _parent, ThreadMessageQueue<void*>& q) {
	auto parent = static_cast<PAR2ProcCPU*>(_parent);
	void* mutScratch = parent->gf->mutScratch_alloc();
	compute_req* req;
	while((req = static_cast<compute_req*>(q.pop())) != NULL) {
		
		const Galois16MethodInfo& gfInfo = parent->gf->info();
		// compute how many inputs regions get prefetched in a muladd_multi call
		// TODO: should this be done across all threads?
		unsigned inputsPrefetchedPerInvok = (req->numInputs / gfInfo.idealInputMultiple);
		unsigned inputPrefetchOutOffset = req->numOutputs-1;
		const unsigned MAX_PF_FACTOR = 3;
		{
			const unsigned pfFactor = gfInfo.prefetchDownscale;
			if(inputsPrefetchedPerInvok > (1U<<pfFactor)) { // will inputs ever be prefetched? if all prefetch rounds are spent on outputs, inputs will never prefetch
				inputsPrefetchedPerInvok -= (1U<<pfFactor); // exclude output fetching rounds
				inputsPrefetchedPerInvok <<= MAX_PF_FACTOR - pfFactor; // scale appropriately
				// compute number of input prefetch passes needed
				inputPrefetchOutOffset = CEIL_DIV(req->numInputs << MAX_PF_FACTOR, inputsPrefetchedPerInvok);
				assert(inputPrefetchOutOffset > 0); // at least one pass needed
				if(req->numOutputs >= inputPrefetchOutOffset)
					inputPrefetchOutOffset = req->numOutputs - inputPrefetchOutOffset;
				else
					inputPrefetchOutOffset = 0;
			}
		}
		
		for(size_t round = 0; round < req->numChunks; round++) {
			size_t procSize = MIN(req->len-round*req->chunkSize, req->chunkSize);
			const char* srcPtr = static_cast<const char*>(req->input) + round*req->chunkSize*req->inputGrouping;
			for(unsigned out = 0; out < req->numOutputs; out++) {
				const uint16_t* vals = req->coeffs + out*req->inputGrouping;
				
				char* dstPtr = static_cast<char*>(req->output) + out*procSize + round*req->numOutputs*req->chunkSize;
				if(!req->add) memset(dstPtr, 0, procSize);
				if(round == req->numChunks-1) {
					if(out+1 < req->numOutputs) {
						if(req->outNonZero[out])
							parent->gf->blkmac_packpf(req->inputGrouping, req->numInputs, 1, dstPtr, srcPtr, procSize, vals, mutScratch, NULL, dstPtr+procSize);
						else
							parent->gf->add_multi_packpf(req->inputGrouping, req->numInputs, dstPtr, srcPtr, procSize, NULL, dstPtr+procSize);
					} else
						// TODO: this could also be a 0 output, so consider add_multi optimisation?
						parent->gf->blkmac_packed(req->inputGrouping, req->numInputs, 1, dstPtr, srcPtr, procSize, vals, mutScratch);
				} else {
					const char* pfInput = out >= inputPrefetchOutOffset ? static_cast<const char*>(req->input) + (round+1)*req->chunkSize*req->inputGrouping + ((inputsPrefetchedPerInvok*(out-inputPrefetchOutOffset)*procSize)>>MAX_PF_FACTOR) : NULL;
					// procSize input prefetch may be wrong for final round, but it's the closest we've got; TODO: perhaps consider skipping out of prefetching, if the final round has a different region size
					
					if(req->outNonZero[out])
						parent->gf->blkmac_packpf(req->inputGrouping, req->numInputs, 1, dstPtr, srcPtr, procSize, vals, mutScratch, pfInput, dstPtr+procSize);
					else
						parent->gf->add_multi_packpf(req->inputGrouping, req->numInputs, dstPtr, srcPtr, procSize, pfInput, dstPtr+procSize);
				}
			}
		}
		
		// TODO: allow worker to peek into next queue entry for prefetching?
		
#ifdef DEBUG_STAT_THREAD_EMPTY
		if(q.empty() && !(parent->endSignalled IF_NOT_LIBUV(.load(std::memory_order_relaxed))))
			parent->statWorkerIdleEvents.fetch_add(1, std::memory_order_relaxed);
#endif
		
		// mark that we've done processing this request
		auto* procRefs = req->procRefs;
#ifndef USE_LIBUV
		unsigned procIdx = req->procIdx;
#endif
		if(procRefs->fetch_sub(1, std::memory_order_acq_rel) <= 1) { // ensure all prior memory operations to be complete at this point; even though a cross-thread signal requires stricter ordering, it's only guaranteed on the sending thread
			// signal this input group is done with
#ifdef USE_LIBUV
			parent->_queueProc.notify(req);
#else
			parent->stagingActiveCount_dec();
			parent->_setAreaActive(procIdx, false);
#endif
		}
	}
	if(mutScratch)
		parent->gf->mutScratch_free(mutScratch);
}

void PAR2ProcCPU::run_kernel(unsigned inBuf, unsigned numInputs) {
	if(outputExponents.empty()) return;
	
	auto& area = staging[inBuf];
	
	// currently do static distribution; TODO: consider dynamic scheduling?
	bool oldProcessingAdd = processingAdd;
	processingAdd = true;
	
	// distribute chunks evenly across threads. For remaining chunks, try to distribute the outputs evenly across threads, but don't allow a thread to handle more than one remaining chunk
	size_t fullChunksPerThread = numChunks / numThreads;
	unsigned leftoverChunks = numChunks % numThreads;
	unsigned threadsPerChunk = 0;
	unsigned usedThreads = 0;
	if(leftoverChunks) {
		// send each chunk to this many threads
		threadsPerChunk = MIN(numThreads / leftoverChunks, outputExponents.size());
		assert(threadsPerChunk >= 1);
		// number of threads that we'll send remaining chunks to
		usedThreads = threadsPerChunk * leftoverChunks;
		assert((int)usedThreads <= numThreads);
	}
	size_t totalReqs = (fullChunksPerThread ? (size_t)numThreads : 0) + usedThreads;
	assert(totalReqs >= 1);
	// The previous batch has released this area. Resize before giving workers
	// pointers into computeReqs so those pointers stay valid until completion.
	if(area.computeReqs.size() < totalReqs)
		area.computeReqs.resize(totalReqs);
	size_t reqIdx = 0;

	auto makeReq = [&, this](size_t sliceOffset) -> compute_req* {
		assert(reqIdx < totalReqs);
		compute_req* req = &area.computeReqs[reqIdx++];
		req->numInputs = numInputs;
		req->inputGrouping = inputBatchSize;
		req->chunkSize = chunkLen;
		req->input = static_cast<const char*>(area.src) + sliceOffset*inputBatchSize;
		req->add = oldProcessingAdd;
		req->procRefs = &(area.procRefs);
		req->procIdx = inBuf;
		return req;
	};
	
	area.procRefs.store((int)totalReqs, std::memory_order_relaxed);
	size_t chunk = 0;
	// start off with remaining chunks
	if(leftoverChunks) {
		// number of outputs to send to a thread (this will be rounded appropriately as it's processed)
		float outputsPerThread = (float)outputExponents.size() / threadsPerChunk;
		assert(outputsPerThread >= 1);
		
		unsigned thread = 0;
		for(; chunk < leftoverChunks; chunk++) {
			size_t sliceOffset = chunk*chunkLen;
			size_t reqLen = MIN(alignedCurrentSliceSize-sliceOffset, chunkLen);
			char* outputBase = static_cast<char*>(memProcessing) + sliceOffset*outputExponents.size();
			// split this chunk across threads
			unsigned outputIdx = 0;
			for(unsigned tc = 0; tc < threadsPerChunk; tc++) {
				assert(thread < usedThreads);
				auto req = makeReq(sliceOffset);
				req->numOutputs = (unsigned)(outputsPerThread*(tc+1) + 0.5) - outputIdx;
				assert(req->numOutputs >= 1);
				req->outNonZero = outputExponents.data() + outputIdx;
				req->coeffs = area.procCoeffs.data() + outputIdx * inputBatchSize;
				req->len = reqLen;
				req->numChunks = 1;
				req->output = outputBase + outputIdx*req->len;
				
				outputIdx += req->numOutputs;
				if(tc == threadsPerChunk-1) assert(outputIdx == outputExponents.size());
				thWorkers[thread]->send(req);
				thread++;
			}
		}
	}
	
	// distribute chunks evenly across threads
	if(fullChunksPerThread) {
		for(int thread=0; thread<numThreads; thread++) {
			size_t sliceOffset = chunk*chunkLen;
			auto req = makeReq(sliceOffset);
			req->numOutputs = outputExponents.size();
			req->outNonZero = outputExponents.data();
			req->coeffs = area.procCoeffs.data();
			req->len = MIN(alignedCurrentSliceSize-sliceOffset, chunkLen*fullChunksPerThread);
			req->numChunks = fullChunksPerThread;
			req->output = static_cast<char*>(memProcessing) + sliceOffset*outputExponents.size();
			
			thWorkers[thread]->send(req);
			chunk += fullChunksPerThread;
		}
	}
	assert(chunk == numChunks);
	assert(reqIdx == totalReqs);
}

#ifdef USE_LIBUV
void PAR2ProcCPU::_notifyProc(void* _req) {
	auto req = static_cast<compute_req*>(_req);
	unsigned procIdx = req->procIdx;
	uint16_t numInputs = req->numInputs;
	stagingActiveCount_dec();
	staging[procIdx].setIsActive(false);
	
	// if add was blocked, allow adds to continue - calling application will need to listen to this event to know to continue
	if(progressCb) progressCb(numInputs);
	
	/*
	// TODO: implement for non-libuv if we go ahead with this
	// this is currently pointless while minInBatchSize == inputBatchSize
	if(currentStagingInputs && stagingActiveCount_get() == 0 && staging.size() > 1 && currentStagingInputs >= minInBatchSize) {
		// TODO: consider firing off next batch of inputs
	}
	*/
	// TODO: also consider idea of dynamically scaling areas - this removes the notion of a 'full' state, and allows caller to manage maximum outstanding regions
}
#endif


void PAR2ProcCPU::processing_finished() {
#if defined(USE_LIBUV) || defined(DEBUG_STAT_THREAD_EMPTY)
	endSignalled = false;
#endif
	// Reuse staging on the next pass unless the caller needs it for output.
}

void PAR2ProcCPU::freeInputMem() {
	for(auto& area : staging) {
		if(area.src) ALIGN_FREE(area.src);
		area.src = nullptr;
	}
}

