#ifndef __GF16_CONTROLLER_CPU
#define __GF16_CONTROLLER_CPU

#include "controller.h"
#include "cpu_topology.h"
#include <atomic>
#include <mutex>
#include "threadqueue.h"

#include "gf16mul.h"

struct PAR2ProcCPUDomainSlice {
	size_t offset;
	size_t size;
	int threads;
	std::vector<int> cpus;
	size_t l2Size;
	size_t l3Size;
};


struct PAR2ProcCPUComputeReq : PAR2ProcBackendBaseComputeReq {
	unsigned inputGrouping;
	uint16_t numOutputs;
	const uint16_t *outNonZero;
	const uint16_t* coeffs;
	size_t len, chunkSize, numChunks;
	const void* input;
	void* output;
	bool add;

	std::atomic<int>* procRefs;
};

class PAR2ProcCPUStaging : public IPAR2ProcStaging {
public:
	void* src;
	std::atomic<int> procRefs;
	unsigned prepDone;
	unsigned prepTarget;
	bool prepReady;
	uint64_t batchSeq;
	std::vector<PAR2ProcCPUComputeReq> computeReqs;
	
	PAR2ProcCPUStaging() : IPAR2ProcStaging(), src(nullptr), prepDone(0), prepTarget(0), prepReady(false), batchSeq(0) {}
	~PAR2ProcCPUStaging();
};

class PAR2ProcCPU : public IPAR2ProcBackend {
private:
	size_t sliceSize; // actual whole slice size
	size_t alignedSliceSize; // allocated memory for slice (>=sliceSize)
	size_t currentSliceSize; // current slice chunk size (<=sliceSize)
	size_t alignedCurrentSliceSize; // memory used for current slice chunk (<=alignedSliceSize)
	
	int numThreads;
	std::vector<int> cpuAffinity;
	std::vector<std::unique_ptr<MessageThread>> thWorkers; // main processing worker threads
	
	Galois16Mul* gf;
	size_t targetChunkLen; // requested or ideal loop tiling size
	size_t chunkLen; // effective loop tiling size for currentSliceSize
	size_t numChunks;
	unsigned alignment;
	unsigned stride;
	
	// staging area from which processing is performed
	std::vector<PAR2ProcCPUStaging> staging;
	bool autoInputBatchSize;
	unsigned explicitMinInBatchSize;
	unsigned maxInputBatchSize;
	unsigned defaultInputBatchSize;
	size_t domainL3Size;
	bool reallocMemInput(unsigned batchSize = 0);
	bool updateAutoInputBatchSize(unsigned numOutputs);
	void* memProcessing; // TODO: break this into chunks, to avoid massive single allocation
	
	void calcChunkSize();
	
	std::vector<std::unique_ptr<MessageThread>> transferThreads;
	unsigned transferRR;
	std::mutex submitMu;
	uint64_t nextBatchSeq;
	uint64_t nextSubmitSeq;
	bool kernelSubmitting;
	void drainReadyBatches();
	
	void set_coeffs(PAR2ProcCPUStaging& area, unsigned idx, uint16_t inputNum);
	void set_coeffs(PAR2ProcCPUStaging& area, unsigned idx, const uint16_t* inputCoeffs);
	void run_kernel(unsigned inBuf, unsigned numInputs);
	
	template<typename T> FUTURE_RETURN_T _addInput(const void* buffer, size_t size, T inputNumOrCoeffs, bool flush  IF_LIBUV(, const PAR2ProcPlainCb& cb));
	
	struct transfer_data;
#ifdef USE_LIBUV
	// Only the loop thread touches this cache. Each queued transfer owns its
	// request until _notifySent receives it, even if the staging area is reused.
	std::vector<std::unique_ptr<transfer_data>> freeInputTransfers;
	void _notifySent(void* _req) override;
	void _notifyRecv(void* _req) override;
	void _notifyProc(void* _req) override;
#endif
	
	static void transfer_slice(void* p, ThreadMessageQueue<void*>& q);
	static void compute_worker(void* p, ThreadMessageQueue<void*>& q);
	
#ifdef DEBUG_STAT_THREAD_EMPTY
	std::atomic<bool> endSignalled;
	std::atomic<unsigned> statWorkerIdleEvents;
#endif
	
	// disable copy constructor
	PAR2ProcCPU(const PAR2ProcCPU&);
	PAR2ProcCPU& operator=(const PAR2ProcCPU&);
	
public:
	explicit PAR2ProcCPU(IF_LIBUV(uv_loop_t* _loop,) int stagingAreas=2);
	void setSliceSize(size_t _sliceSize) override;
	void _deinit() override;
	~PAR2ProcCPU();
	
	bool init(Galois16Methods method = GF16_AUTO, unsigned inputGrouping = 0, size_t chunkLen = 0);
	bool setCurrentSliceSize(size_t newSliceSize) override;
	
	bool setRecoverySlices(unsigned numSlices, const uint16_t* exponents = NULL) override;
	void setMinInputBatchSize(unsigned size) override;
	void setMaxInputBatchSize(unsigned size);
	void setL3CacheSize(size_t l3Bytes);
	inline size_t getL3CacheSize() const {
		return domainL3Size;
	}
	static unsigned calcAutoInputBatchSize(
		unsigned defaultBatch, unsigned idealMultiple, size_t sliceSize,
		unsigned numOutputs, unsigned stagingAreas, size_t l3Size,
		unsigned minBatch = 0
	);
	void freeProcessingMem() override;
	void freeInputMem() override;
	
	inline void _setAreaActive(int area, bool active) {
		staging[area].setIsActive(active);
	}
	
	void setNumThreads(int threads);
	// Must be called before worker/transfer threads start; returns false if already started.
	bool setCpuAffinity(const std::vector<int>& cpus);
	inline const std::vector<int>& getCpuAffinity() const {
		return cpuAffinity;
	}
	static std::vector<PAR2ProcCPUDomainSlice> planDomainSlicesForDomains(
		const std::vector<CpuCacheDomain>& domains,
		size_t sliceOffset, size_t sliceSize, int totalThreads = -1, size_t minSlicePerDomain = 65536
	);
	static std::vector<PAR2ProcCPUDomainSlice> planDomainSlices(
		size_t sliceOffset, size_t sliceSize, int totalThreads = -1, size_t minSlicePerDomain = 65536
	);
	inline int getNumThreads() const {
		return numThreads;
	}
	inline const char* getMethodName() const {
		return gf->info().name;
	}
	inline size_t getChunkLen() const {
		return chunkLen;
	}
	inline unsigned getStagingAreas() const {
		return staging.size();
	}
	inline unsigned getAlignment() const {
		return alignment;
	}
	inline unsigned getStride() const {
		return stride;
	}
	inline size_t getAllocSliceSize() const {
		return alignedSliceSize;
	}
	
	PAR2ProcBackendAddResult canAdd() const override;
	FUTURE_RETURN_T addInput(const void* buffer, size_t size, uint16_t inputNum, bool flush  IF_LIBUV(, const PAR2ProcPlainCb& cb)) override;
	FUTURE_RETURN_T addInput(const void* buffer, size_t size, const uint16_t* coeffs, bool flush  IF_LIBUV(, const PAR2ProcPlainCb& cb)) override;
	void dummyInput(uint16_t inputNum, bool flush = false) override;
	bool fillInput(const void* buffer) override;
	void flush() override;
	FUTURE_RETURN_BOOL_T getOutput(unsigned index, void* output  IF_LIBUV(, const PAR2ProcOutputCb& cb)) override;
	
	void processing_finished() override;
#ifndef USE_LIBUV
	void waitForAdd() override;
	PAR2SharedFutureList endInput() override {
# ifdef DEBUG_STAT_THREAD_EMPTY
		endSignalled = true;
# endif
		return IPAR2ProcBackend::_endInput(staging);
	}
#endif
	
	static inline Galois16Methods default_method() {
		return Galois16Mul::default_method();
	}
	static inline Galois16MethodInfo info(Galois16Methods method) {
		return Galois16Mul::info(method);
	}
	
	static inline std::vector<Galois16Methods> availableMethods() {
		return Galois16Mul::availableMethods(true);
	}
	
#ifdef DEBUG_STAT_THREAD_EMPTY
	inline unsigned getWorkerIdleCount() const {
		return statWorkerIdleEvents.load(std::memory_order_relaxed);
	}
#endif
};

#endif // defined(__GF16_CONTROLLER_CPU)
