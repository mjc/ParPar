#ifndef __GF16_CPU_TOPOLOGY_H__
#define __GF16_CPU_TOPOLOGY_H__

#include <stddef.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>
#include <vector>
#include <algorithm>
#include <iterator>
#include <utility>

#if defined(_WINDOWS) || defined(__WINDOWS__) || defined(_WIN32) || defined(_WIN64)
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# include <windows.h>
#elif defined(__linux) || defined(__linux__)
# include <stdio.h>
# include <stdlib.h>
# include <string.h>
# include <dirent.h>
# include <fcntl.h>
# include <unistd.h>
# include <sched.h>
#elif defined(__APPLE__) && defined(__MACH__)
# include <sys/types.h>
# include <sys/sysctl.h>
#endif

struct CpuCacheDomain {
	std::vector<int> cpus;
	size_t l2Size;
	size_t l3Size;
#if defined(_WINDOWS) || defined(__WINDOWS__) || defined(_WIN32) || defined(_WIN64)
	uint16_t group;
	uint64_t groupMask;
#endif
	CpuCacheDomain() : l2Size(0), l3Size(0)
#if defined(_WINDOWS) || defined(__WINDOWS__) || defined(_WIN32) || defined(_WIN64)
		, group(0), groupMask(0)
#endif
	{}
};

namespace gf16_cpu_topology_detail {

#if defined(__linux) || defined(__linux__)
static inline bool read_sysfs_line(const char* path, char* buf, size_t bufLen) {
	if(bufLen < 2) return false;
	int fd = open(path, O_RDONLY);
	if(fd < 0) return false;
	size_t total = 0;
	while(total < bufLen - 1) {
		ssize_t n = read(fd, buf + total, bufLen - 1 - total);
		if(n < 0) {
			if(errno == EINTR) continue;
			close(fd);
			return false;
		}
		if(n == 0) break;
		total += (size_t)n;
	}
	bool truncated = false;
	if(total == bufLen - 1 && memchr(buf, '\n', total) == NULL) {
		char extra;
		ssize_t n = read(fd, &extra, 1);
		if(n > 0 && extra != '\n' && extra != '\r')
			truncated = true;
	}
	close(fd);
	if(total == 0 || truncated) return false;
	buf[total] = '\0';
	char* nl = strchr(buf, '\n');
	if(nl) *nl = '\0';
	size_t len = strlen(buf);
	while(len > 0 && (buf[len-1] == '\r' || buf[len-1] == ' ' || buf[len-1] == '\t'))
		buf[--len] = '\0';
	return len > 0;
}

static inline size_t parse_cache_size_str(const char* s) {
	errno = 0;
	char* end = NULL;
	unsigned long long val = strtoull(s, &end, 10);
	if(errno == ERANGE || end == s || val == 0) return 0;
	unsigned long long mult = 1ULL;
	if(*end == 'K' || *end == 'k') mult = 1024ULL;
	else if(*end == 'M' || *end == 'm') mult = 1024ULL * 1024ULL;
	else if(*end == 'G' || *end == 'g') mult = 1024ULL * 1024ULL * 1024ULL;
	else if(*end != '\0') return 0;
	if(val > ((unsigned long long)(~(size_t)0)) / mult) return 0;
	return (size_t)(val * mult);
}

template<typename F>
static inline bool for_each_cpu_range(const char* s, F visit) {
	const char* p = s;
	while(*p) {
		while(*p == ' ' || *p == ',' || *p == '\t') p++;
		if(!*p) break;
		errno = 0;
		char* end = NULL;
		long a = strtol(p, &end, 10);
		if(errno == ERANGE || end == p || a < 0 || a > INT_MAX - 1) return false;
		p = end;
		long b = a;
		if(*p == '-') {
			p++;
			errno = 0;
			b = strtol(p, &end, 10);
			if(errno == ERANGE || end == p || b < a || b > INT_MAX - 1) return false;
			p = end;
		}
		if(*p != '\0' && *p != ',' && *p != ' ' && *p != '\t') return false;
		if((unsigned long)(b - a) > 65536UL) return false;
		visit((int)a, (int)b);
	}
	return true;
}

static inline bool parse_cpu_list(const char* s, std::vector<int>& cpus) {
	cpus.clear();
	if(!for_each_cpu_range(s, [&](int a, int b) {
		for(int c = a; c <= b; c++)
			cpus.push_back(c);
	}) || cpus.empty()) return false;
	std::sort(cpus.begin(), cpus.end());
	cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
	return true;
}

static inline size_t count_cpu_list(const char* s) {
	size_t count = 0;
	bool valid = for_each_cpu_range(s, [&](int a, int b) {
		count += (size_t)(b - a) + 1;
	});
	return valid ? count : 0;
}

typedef char CpuListString[4096];

static inline bool read_cpu_cache_info(int cpuId, size_t& l2Size, size_t& llcSize, CpuListString* llcSharedCpus) {
	l2Size = 0;
	llcSize = 0;
	if(llcSharedCpus) (*llcSharedCpus)[0] = 0;
	int bestLevel = 0;
	int sharedIndex = -1;
	char path[160];
	char buf[4096];
	for(int idx = 0; idx < 16; idx++) {
		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/level", cpuId, idx);
		if(!read_sysfs_line(path, buf, sizeof(buf))) {
			if(idx == 0) return false;
			break;
		}
		int level = atoi(buf);
		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/type", cpuId, idx);
		if(!read_sysfs_line(path, buf, sizeof(buf))) continue;
		if(strcmp(buf, "Instruction") == 0) continue;

		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/size", cpuId, idx);
		if(!read_sysfs_line(path, buf, sizeof(buf))) continue;
		size_t sz = parse_cache_size_str(buf);
		if(!sz) continue;

		if(level == 2) {
			snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list", cpuId, idx);
			size_t nShared = read_sysfs_line(path, buf, sizeof(buf)) ? count_cpu_list(buf) : 0;
			if(nShared > 0 && nShared <= 2) {
				l2Size = sz;
			} else if(!bestLevel && nShared > 2 && sz >= 4 * 1024 * 1024) {
				// Shared L2 is a fallback only when there is no higher cache.
				llcSize = sz;
				sharedIndex = idx;
			}
		}
		if(level >= 3 && level >= bestLevel) {
			bestLevel = level;
			llcSize = sz;
			sharedIndex = idx;
		}
	}
	if(llcSharedCpus && sharedIndex >= 0) {
		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list", cpuId, sharedIndex);
		if(!read_sysfs_line(path, *llcSharedCpus, sizeof(*llcSharedCpus)))
			(*llcSharedCpus)[0] = 0;
	}
	return (l2Size > 0 || llcSize > 0);
}

# if defined(CPU_ZERO) && defined(CPU_ISSET) && defined(CPU_SETSIZE) && defined(CPU_CLR)
static inline bool covers_affinity(const char* shared, cpu_set_t remaining) {
	if(!for_each_cpu_range(shared, [&](int a, int b) {
		for(int c = a; c <= b && c < CPU_SETSIZE; c++)
			CPU_CLR(c, &remaining);
	})) return false;
	for(int c = 0; c < CPU_SETSIZE; c++)
		if(CPU_ISSET(c, &remaining)) return false;
	return true;
}

// Keep the common single-cache path allocation-free. Temporary allocations
// during discovery can change whether malloc trims the freed staging buffers
// between passes, forcing the next pass to fault the same pages back in.
static inline bool single_cache_domain() {
	cpu_set_t allowed;
	CPU_ZERO(&allowed);
	if(sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
		return false; // Full probe handles larger masks.
	for(int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
		if(!CPU_ISSET(cpu, &allowed)) continue;
		size_t l2, l3;
		CpuListString shared;
		return read_cpu_cache_info(cpu, l2, l3, &shared) && l3 &&
			covers_affinity(shared, allowed);
	}
	return false;
}
# endif

# if defined(CPU_ZERO) && defined(CPU_ISSET)
struct LinuxAffinityMask {
#  ifdef CPU_ALLOC
	cpu_set_t* set;
	size_t bytes;
	int numCpus;
	LinuxAffinityMask() : set(NULL), bytes(0), numCpus(0) {}
	~LinuxAffinityMask() { if(set) CPU_FREE(set); }
	bool queryCurrent() {
		for(int n = 1024; n <= 65536; n *= 2) {
			cpu_set_t* s = CPU_ALLOC(n);
			if(!s) return false;
			size_t sz = CPU_ALLOC_SIZE(n);
			CPU_ZERO_S(sz, s);
			if(sched_getaffinity(0, sz, s) == 0) {
				if(set) CPU_FREE(set);
				set = s;
				bytes = sz;
				numCpus = n;
				return true;
			}
			int err = errno;
			CPU_FREE(s);
			if(err != EINVAL) return false;
		}
		return false;
	}
	bool contains(int cpu) const {
		return set && cpu >= 0 && cpu < numCpus && CPU_ISSET_S(cpu, bytes, set) != 0;
	}
	int firstCpu() const {
		if(!set) return 0;
		for(int c = 0; c < numCpus; c++) {
			if(CPU_ISSET_S(c, bytes, set)) return c;
		}
		return 0;
	}
#  else
	cpu_set_t set;
	bool valid;
	LinuxAffinityMask() : valid(false) { CPU_ZERO(&set); }
	bool queryCurrent() {
		CPU_ZERO(&set);
		valid = (sched_getaffinity(0, sizeof(set), &set) == 0);
		return valid;
	}
	bool contains(int cpu) const {
		return valid && cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &set) != 0;
	}
	int firstCpu() const {
		if(!valid) return 0;
		for(int c = 0; c < CPU_SETSIZE; c++) {
			if(CPU_ISSET(c, &set)) return c;
		}
		return 0;
	}
#  endif
private:
	LinuxAffinityMask(const LinuxAffinityMask&);
	LinuxAffinityMask& operator=(const LinuxAffinityMask&);
};
# endif

static inline int first_allowed_cpu() {
# if defined(CPU_ZERO) && defined(CPU_ISSET)
	LinuxAffinityMask mask;
	if(mask.queryCurrent())
		return mask.firstCpu();
# endif
	return 0;
}
#endif

} // namespace gf16_cpu_topology_detail

static inline std::vector<CpuCacheDomain> detect_cpu_cache_domains() {
	std::vector<CpuCacheDomain> domains;
#if defined(__linux) || defined(__linux__)
# if defined(CPU_ZERO) && defined(CPU_ISSET)
	gf16_cpu_topology_detail::LinuxAffinityMask procMask;
	// If process affinity cannot be queried reliably, do not partition across CPUs
	// (avoids widening caller taskset/cpuset restrictions).
	if(!procMask.queryCurrent())
		return domains;

	std::vector<int> onlineCpus;
	DIR* dir = opendir("/sys/devices/system/cpu");
	if(dir) {
		struct dirent* ent;
		while((ent = readdir(dir)) != NULL) {
			if(strncmp(ent->d_name, "cpu", 3) != 0) continue;
			const char* p = ent->d_name + 3;
			if(*p < '0' || *p > '9') continue;
			errno = 0;
			char* end = NULL;
			long id = strtol(p, &end, 10);
			if(errno == ERANGE || *end != '\0' || id < 0 || id > INT_MAX - 1) continue;
			if(procMask.contains((int)id))
				onlineCpus.push_back((int)id);
		}
		closedir(dir);
	}
	std::sort(onlineCpus.begin(), onlineCpus.end());

	for(int cpu : onlineCpus) {
		size_t l2 = 0, l3 = 0;
		gf16_cpu_topology_detail::CpuListString list;
		if(!gf16_cpu_topology_detail::read_cpu_cache_info(cpu, l2, l3, &list))
			continue;
		// Require complete sharing data; never invent artificial singleton domains.
		std::vector<int> shared;
		if(!l3 || !gf16_cpu_topology_detail::parse_cpu_list(list, shared))
			return std::vector<CpuCacheDomain>();

		std::vector<int> filtered;
		for(int c : shared) {
			if(procMask.contains(c)) filtered.push_back(c);
		}
		if(filtered.empty()) continue;

		bool exists = false;
		for(auto& d : domains) {
			if(d.cpus == filtered) {
				if(!d.l2Size && l2) d.l2Size = l2;
				if(l3 > d.l3Size) d.l3Size = l3;
				exists = true;
				break;
			}
		}
		if(!exists) {
			CpuCacheDomain dom;
			dom.cpus = std::move(filtered);
			dom.l2Size = l2;
			dom.l3Size = l3;
			domains.push_back(std::move(dom));
		}
	}
	std::sort(domains.begin(), domains.end(), [](const CpuCacheDomain& a, const CpuCacheDomain& b) {
		if(a.cpus.empty() || b.cpus.empty()) return a.cpus.size() < b.cpus.size();
		return a.cpus.front() < b.cpus.front();
	});

	// Reject inconsistent/overlapping domain sets
	for(size_t i = 0; i < domains.size(); i++) {
		for(size_t j = i + 1; j < domains.size(); j++) {
			std::vector<int> inter;
			std::set_intersection(
				domains[i].cpus.begin(), domains[i].cpus.end(),
				domains[j].cpus.begin(), domains[j].cpus.end(),
				std::back_inserter(inter)
			);
			if(!inter.empty())
				return std::vector<CpuCacheDomain>();
		}
	}
# endif
#elif defined(_WINDOWS) || defined(__WINDOWS__) || defined(_WIN32) || defined(_WIN64)
	bool hasProcMask = false;
	DWORD_PTR procMask = 0, sysMask = 0;
	if(GetActiveProcessorGroupCount() == 1 && GetProcessAffinityMask(GetCurrentProcess(), &procMask, &sysMask))
		hasProcMask = true;

	DWORD len = 0;
	GetLogicalProcessorInformationEx(RelationCache, NULL, &len);
	if(len > 0) {
		// Align storage to uint64_t / SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX
		std::vector<uint64_t> buf((len + sizeof(uint64_t) - 1) / sizeof(uint64_t));
		if(GetLogicalProcessorInformationEx(RelationCache, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
			size_t detectedL2 = 0;
			size_t offset = 0;
			const size_t minCacheRecSize = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache) + sizeof(CACHE_RELATIONSHIP);
			const int maskBits = (int)(sizeof(KAFFINITY) * 8);
			const uint8_t* base = reinterpret_cast<const uint8_t*>(buf.data());
			while(offset + sizeof(DWORD) * 2 <= len) {
				auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(base + offset);
				if(info->Size == 0 || info->Size > len - offset) break;
				if(info->Relationship == RelationCache && info->Size >= minCacheRecSize && info->Cache.Type != CacheInstruction) {
					if(info->Cache.Level == 2 && info->Cache.CacheSize > 0) {
						detectedL2 = (size_t)info->Cache.CacheSize;
					} else if(info->Cache.Level == 3 && info->Cache.CacheSize > 0) {
						WORD groupCount = info->Cache.GroupCount ? info->Cache.GroupCount : 1;
						for(WORD g = 0; g < groupCount; g++) {
							GROUP_AFFINITY ga = (groupCount == 1) ? info->Cache.GroupMask : info->Cache.GroupMasks[g];
							KAFFINITY mask = ga.Mask;
							if(hasProcMask && ga.Group == 0)
								mask &= (KAFFINITY)procMask;
							if(!mask) continue;
							CpuCacheDomain dom;
							dom.l3Size = (size_t)info->Cache.CacheSize;
							dom.group = ga.Group;
							dom.groupMask = (uint64_t)mask;
							for(int bit = 0; bit < maskBits; bit++) {
								if(mask & ((KAFFINITY)1 << bit))
									dom.cpus.push_back((int)ga.Group * 64 + bit);
							}
							if(!dom.cpus.empty())
								domains.push_back(std::move(dom));
						}
					}
				}
				offset += info->Size;
			}
			for(auto& d : domains) {
				if(!d.l2Size) d.l2Size = detectedL2;
			}
		}
	}
#elif defined(__APPLE__) && defined(__MACH__)
	uint64_t l3 = 0, l2 = 0, perfL2 = 0;
	size_t sz = sizeof(l3);
	if(sysctlbyname("hw.l3cachesize", &l3, &sz, NULL, 0) != 0) l3 = 0;
	sz = sizeof(perfL2);
	if(sysctlbyname("hw.perflevel0.l2cachesize", &perfL2, &sz, NULL, 0) != 0) perfL2 = 0;
	sz = sizeof(l2);
	if(sysctlbyname("hw.l2cachesize", &l2, &sz, NULL, 0) != 0) l2 = 0;

	CpuCacheDomain dom;
	if(l3 > 0) {
		dom.l3Size = (size_t)l3;
		dom.l2Size = (size_t)(perfL2 ? perfL2 : l2);
	} else {
		// Apple Silicon has no L3; P-core cluster shares a large L2 (e.g. 12-16 MiB)
		uint64_t sharedL2 = perfL2 ? perfL2 : l2;
		if(sharedL2 >= 4ULL * 1024ULL * 1024ULL) {
			dom.l3Size = (size_t)sharedL2;
			dom.l2Size = 0;
		}
	}
	if(dom.l3Size > 0 || dom.l2Size > 0)
		domains.push_back(std::move(dom));
#endif
	return domains;
}

static inline void detect_cpu_cache_sizes(size_t& l2Size, size_t& l3Size, int cpuId = -1) {
	l2Size = 0;
	l3Size = 0;
#if defined(__linux) || defined(__linux__)
	if(cpuId < 0) {
		struct DefaultCacheSizes {
			size_t l2, l3;
			DefaultCacheSizes() : l2(0), l3(0) {
				int cpu = gf16_cpu_topology_detail::first_allowed_cpu();
				if(!gf16_cpu_topology_detail::read_cpu_cache_info(cpu, l2, l3, NULL) || (!l2 && !l3)) {
# ifdef _SC_LEVEL3_CACHE_SIZE
					long s3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
					if(s3 > 0) l3 = (size_t)s3;
# endif
# ifdef _SC_LEVEL2_CACHE_SIZE
					long s2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
					if(s2 > 0) l2 = (size_t)s2;
# endif
				}
			}
		};
		static const DefaultCacheSizes cached;
		l2Size = cached.l2;
		l3Size = cached.l3;
		return;
	}
	if(gf16_cpu_topology_detail::read_cpu_cache_info(cpuId, l2Size, l3Size, NULL) && (l2Size || l3Size))
		return;
#endif
	auto domains = detect_cpu_cache_domains();
	if(!domains.empty()) {
		if(cpuId >= 0) {
			for(const auto& d : domains) {
				if(std::find(d.cpus.begin(), d.cpus.end(), cpuId) != d.cpus.end()) {
					l2Size = d.l2Size;
					l3Size = d.l3Size;
					return;
				}
			}
		}
		l2Size = domains[0].l2Size;
		l3Size = domains[0].l3Size;
		return;
	}
#if defined(__linux) || defined(__linux__)
# ifdef _SC_LEVEL3_CACHE_SIZE
	long s3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
	if(s3 > 0) l3Size = (size_t)s3;
# endif
# ifdef _SC_LEVEL2_CACHE_SIZE
	long s2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
	if(s2 > 0) l2Size = (size_t)s2;
# endif
#endif
}

#endif // defined(__GF16_CPU_TOPOLOGY_H__)
