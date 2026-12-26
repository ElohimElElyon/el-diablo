#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#elif NV130
            __threadfence_system();
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

static __device__ __forceinline__ float ggml_cuda_ar_clamp_f16(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

struct ggml_cuda_ar_q8_0_blk {
    half   d;
    int8_t qs[32];
};

static __global__ void ggml_cuda_ar_quant_f32_to_q8_0(
        const float              * __restrict__ src,
        ggml_cuda_ar_q8_0_blk    * __restrict__ dst,
        int n_blk) {
    int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    const int stride = (gridDim.x * blockDim.x) >> 5;
    for (; blk < n_blk; blk += stride) {
        const float v = src[blk * 32 + lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float d = amax * (1.0f / 127.0f);
        dst[blk].qs[lane] = (amax > 0.0f) ? (int8_t) __float2int_rn(v / d) : 0;
        if (lane == 0) {
            dst[blk].d = __float2half(d);
        }
    }
}

static __global__ void ggml_cuda_ar_add_q8_0_to_f32(
        float                          * __restrict__ dst,
        const ggml_cuda_ar_q8_0_blk    * __restrict__ src,
        int n_blk) {
    int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    const int stride = (gridDim.x * blockDim.x) >> 5;
    for (; blk < n_blk; blk += stride) {
        const float d = __half2float(src[blk].d);
        dst[blk * 32 + lane] += (float) src[blk].qs[lane] * d;
    }
}

static __global__ void ggml_cuda_ar_lamport_clear_u2(
        uint2 * __restrict__ buf,
        int count4) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    const uint2 sentinel = make_uint2(0x80008000u, 0x80008000u);
    for (int i = tid; i < count4; i += nt) {
        buf[i] = sentinel;
    }
}

static __global__ void ggml_cuda_ar_p2p_push_f32_to_f16(
        const float * __restrict__ src,
        half        * __restrict__ peer_dst,
        int count) {
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt     = gridDim.x * blockDim.x;
    const int count4 = count >> 2;
    const float4 * src4 = reinterpret_cast<const float4 *>(src);
    uint2        * dst4 = reinterpret_cast<uint2 *>(peer_dst);
    for (int i = tid; i < count4; i += nt) {
        const float4 v = src4[i];
        dst4[i] = nv130_ar_pack_f16_u2(v.x, v.y, v.z, v.w);
    }
    const int tail = count4 << 2;
    for (int i = tail + tid; i < count; i += nt) {
        half h = __float2half_rn(ggml_cuda_ar_clamp_f16(src[i]));
        uint16_t bits;
        memcpy(&bits, &h, sizeof(uint16_t));
        if (bits == 0x8000u) bits = 0x0000u;
        memcpy(&h, &bits, sizeof(uint16_t));
        peer_dst[i] = h;
    }
}

static __global__ void ggml_cuda_ar_p2p_add_f16_to_f32(
        float      * __restrict__ dst,
        const half * __restrict__ local_peer_buf,
        int count,
        half       * __restrict__ clr_peer_buf = nullptr,
        bool lamport = false) {
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt     = gridDim.x * blockDim.x;
    const int count4 = count >> 2;
    float4      * dst4  = reinterpret_cast<float4 *>(dst);
    const uint2 * peer4 = reinterpret_cast<const uint2 *>(local_peer_buf);
    uint2       * clr4  = clr_peer_buf ? reinterpret_cast<uint2 *>(clr_peer_buf) : nullptr;
    for (int i = tid; i < count4; i += nt) {
        const uint2  u  = lamport ? nv130_ar_lamport_load_u2(&peer4[i]) : peer4[i];
        if (clr4 != nullptr) {
            clr4[i] = make_uint2(0x80008000u, 0x80008000u);
        }
        const half2  p0 = *reinterpret_cast<const half2 *>(&u.x);
        const half2  p1 = *reinterpret_cast<const half2 *>(&u.y);
        const float4 d  = dst4[i];
        const half2  d0 = __float22half2_rn(make_float2(ggml_cuda_ar_clamp_f16(d.x), ggml_cuda_ar_clamp_f16(d.y)));
        const half2  d1 = __float22half2_rn(make_float2(ggml_cuda_ar_clamp_f16(d.z), ggml_cuda_ar_clamp_f16(d.w)));
        const float2 f0 = __half22float2(d0);
        const float2 f1 = __half22float2(d1);
        const float2 q0 = __half22float2(p0);
        const float2 q1 = __half22float2(p1);
        dst4[i] = make_float4(f0.x + q0.x, f0.y + q0.y, f1.x + q1.x, f1.y + q1.y);
    }
    const int tail = count4 << 2;
    for (int i = tail + tid; i < count; i += nt) {
        const float d_low = __half2float(__float2half_rn(ggml_cuda_ar_clamp_f16(dst[i])));
        dst[i] = d_low + __half2float(local_peer_buf[i]);
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
static constexpr int     GGML_CUDA_AR_POOL_SIZE          = 2;
static constexpr int     GGML_CUDA_AR_LAMPORT_SLOTS      = 3;
static constexpr int64_t GGML_CUDA_AR_LAMPORT_MAX_ELEMS  = 65536; // 128 KiB/slot * 3 = 384 KiB/GPU

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;
    bool     use_fp16_wire;
    bool     p2p_ok;
    bool     lamport_ok;
    uint64_t lamport_seq;
    int64_t  lamport_dirty[GGML_CUDA_AR_LAMPORT_SLOTS];
    half   * lamport_buf[GGML_CUDA_MAX_DEVICES];
    int      ar_mode;        // 1 = 2-kernel direct P2P FP16, 2 = upstream chunked/copy
    bool     last_used_copy_engine;
    bool     last_used_small_p2p;
    bool     slot_ker_valid[GGML_CUDA_AR_POOL_SIZE];

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;
};

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (pool_lapped && p->slot_ker_valid[slot]) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count };
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD); NV130 (sm_60) uses __threadfence_system().
    bool all_nv130 = true;
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (!nv_is_130(cc)) {
            all_nv130 = false;
        }
        if (cc < GGML_CUDA_CC_VOLTA && !(nv_opt_ar() && nv_is_130(cc))) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    p->use_fp16_wire    = nv_opt_ar() && all_nv130;
    p->p2p_ok           = false;
    p->ar_mode          = 1;
    p->last_used_copy_engine = false;
    if (p->use_fp16_wire) {
        const char * wire_env = getenv("GGML_CUDA_AR_WIRE");
        if (wire_env && strcmp(wire_env, "bf16") == 0) {
            p->use_fp16_wire = false;
        }
        const char * mode_env = getenv("GGML_CUDA_AR_MODE");
        if (mode_env && strcmp(mode_env, "membar") == 0) {
            p->ar_mode = 2;
        }
        int can01 = 0, can10 = 0;
        if (cudaDeviceCanAccessPeer(&can01, devices[0], devices[1]) == cudaSuccess &&
                cudaDeviceCanAccessPeer(&can10, devices[1], devices[0]) == cudaSuccess &&
                can01 && can10) {
            bool en_ok = true;
            for (int d = 0; d < 2; ++d) {
                ggml_cuda_set_device(devices[d]);
                cudaError_t err = cudaDeviceEnablePeerAccess(devices[1 - d], 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    en_ok = false;
                } else if (err == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                }
            }
            p->p2p_ok = en_ok;
        }
    }
    p->lamport_ok = p->p2p_ok && p->use_fp16_wire && p->ar_mode == 1 && nv_env_enabled("NV_OPT_AR_LAMPORT");
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Copy-engine / P2P scratch (`dev_tmp` and optional `host_large`) are
    // allocated lazily on first actual AR call so weight-only meta backends
    // consume 0 MiB of VRAM and tight-VRAM contexts scale `copy_bytes` down.
    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging (lazy <= %zu MB scratch)\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20);

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        if (p->lamport_buf[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->lamport_buf[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    if (p->last_used_small_p2p) {
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        }
        p->dev_tmp_kernel_done_valid = true;
        p->last_used_small_p2p       = false;
    }
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->slot_ker_valid[slot]       = true;
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid  = true;
    p->last_used_copy_engine      = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

static bool ggml_cuda_ar_ensure_scratch(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        bool                    need_host_large) {
    if (p->dev_tmp[0] != nullptr && (!need_host_large || p->host_large[0].host != nullptr)) {
        return true;
    }
    for (int i = 0; i < p->n_devices; ++i) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cuda_ctx->stream(), &st) != cudaSuccess || st != cudaStreamCaptureStatusNone) {
            return false;
        }
    }
    if (p->dev_tmp[0] == nullptr) {
        size_t min_free = SIZE_MAX;
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < min_free) {
                min_free = free_b;
            }
        }
        if (min_free < (256ULL << 20)) {
            p->copy_bytes = 4 * 1024 * 1024;
        } else if (min_free < (512ULL << 20)) {
            p->copy_bytes = 16 * 1024 * 1024;
        }
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
                for (int j = 0; j < i; ++j) {
                    ggml_cuda_set_device(p->devices[j]);
                    CUDA_CHECK(cudaFree(p->dev_tmp[j]));
                    p->dev_tmp[j] = nullptr;
                }
                return false;
            }
        }
    }
    if (need_host_large && p->host_large[0].host == nullptr) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
                for (int j = 0; j < i; ++j) {
                    p->host_large[j].free();
                }
                return false;
            }
        }
    }
    return true;
}

static bool ggml_cuda_ar_ensure_lamport(ggml_cuda_ar_pipeline * p) {
    if (!p->lamport_ok) {
        return false;
    }
    if (p->lamport_buf[0] != nullptr) {
        return true;
    }
    const size_t total_elems = (size_t) GGML_CUDA_AR_LAMPORT_SLOTS * GGML_CUDA_AR_LAMPORT_MAX_ELEMS;
    const size_t total_bytes = total_elems * sizeof(half);
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (cudaMalloc(reinterpret_cast<void **>(&p->lamport_buf[i]), total_bytes) != cudaSuccess) {
            for (int j = 0; j < i; ++j) {
                ggml_cuda_set_device(p->devices[j]);
                CUDA_CHECK(cudaFree(p->lamport_buf[j]));
                p->lamport_buf[j] = nullptr;
            }
            p->lamport_ok = false;
            return false;
        }
        const int count4 = (int) (total_elems >> 2);
        const int n_blocks = std::min<int>(256, (count4 + 255) / 256);
        ggml_cuda_ar_lamport_clear_u2<<<n_blocks, 256>>>(reinterpret_cast<uint2 *>(p->lamport_buf[i]), count4);
        CUDA_CHECK(cudaGetLastError());
    }
    // One-time sync ensures both GPUs see initialized 0x8000 sentinels before first P2P write.
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    p->lamport_seq = 0;
    for (int s = 0; s < GGML_CUDA_AR_LAMPORT_SLOTS; ++s) {
        p->lamport_dirty[s] = 0;
    }
    return true;
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    // Flush any unconsumed deferred add and clear pending/push state.
    // Between alternating small-P2P slots (0/1), the intervening slot's ev.app handshake already
    // transitively fences dev_tmp[peer] + prev_slot; only record ev.ker if leaving small-P2P.
    int prev_deferred_slot = -1;
    ggml_backend_cuda_context::ggml_cuda_ar_push_target saved_push[2] = {};
    for (int i = 0; i < n; ++i) {
        auto * c = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        saved_push[i] = c->ar_push;
        c->ar_push = {};
        if (c->ar_pending.slot >= 0) {
            ggml_cuda_ar_flush_pending(*c);
            prev_deferred_slot = c->ar_pending.slot;
            c->ar_pending = {};
        }
    }

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // NV130 (2x P100) direct P2P wire fast paths:
    //   - Small AR (< 256 KB FP16 wire, e.g. TG/MTP): direct 2-kernel P2P STG.64 (~10 us).
    //   - Large AR (>= 256 KB FP16 wire, e.g. pp512/pp2048): 4-chunk 2-stream LocF16 + cudaMemcpyPeerAsync
    //     DMA engine (-27..30% latency vs P2P STG), or optional Q8_0 wire via NV_OPT_AR_Q8=1 (-53% latency).
    if (input_type == GGML_TYPE_F32 && use_bf16 && p->use_fp16_wire && p->p2p_ok &&
            p->ar_mode == 1 && ggml_cuda_ar_ensure_scratch(p, backends, false) &&
            p->copy_bytes >= 4 * sizeof(half)) {
        static const bool opt_ar_dma = []() {
            const char * e = getenv("NV_OPT_AR_DMA");
            return e == nullptr || e[0] != '0';
        }();
        static const bool opt_ar_q8 = []() {
            const char * e = getenv("NV_OPT_AR_Q8");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        const size_t fp16_wire_bytes = (size_t) ne * sizeof(half);
        if (opt_ar_dma && fp16_wire_bytes >= 256 * 1024) {
            const bool use_q8 = opt_ar_q8 && ((ne & 31) == 0);
            const size_t slot_half_bytes = p->copy_bytes / 4; // 8 MiB loc + 8 MiB peer per slot
            const int64_t slot_cap_elems = use_q8
                ? (int64_t) (slot_half_bytes / sizeof(ggml_cuda_ar_q8_0_blk)) * 32
                : (int64_t) (slot_half_bytes / sizeof(half));
            const int n_sub = 4;
            const bool fence_small_p2p = p->last_used_small_p2p;
            if (fence_small_p2p) {
                for (int i = 0; i < n; ++i) {
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    ggml_cuda_set_device(p->devices[i]);
                    CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx->stream()));
                }
                p->dev_tmp_kernel_done_valid = true;
                p->last_used_small_p2p       = false;
            }
            for (int64_t off = 0; off < ne; off += slot_cap_elems) {
                const int chunk_ne = (int) std::min<int64_t>(slot_cap_elems, ne - off);
                const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
                const bool pool_lapped = (p->call_count >= GGML_CUDA_AR_POOL_SIZE) && p->slot_ker_valid[slot];
                p->call_count++;
                const size_t slot_off = (size_t) slot * (p->copy_bytes / 2);
                const bool wait_copy = (off == 0) && (p->last_used_copy_engine || fence_small_p2p) && p->dev_tmp_kernel_done_valid;
                const int align_e = use_q8 ? 32 : 4;
                const int sub_base = ((chunk_ne / n_sub) / align_e) * align_e;

                for (int c = 0; c < n_sub; ++c) {
                    const int sub_off = c * sub_base;
                    const int sub_ne  = (c == n_sub - 1) ? (chunk_ne - sub_off) : sub_base;
                    if (sub_ne <= 0) continue;
                    const size_t sub_boff  = use_q8 ? (size_t) (sub_off / 32) * sizeof(ggml_cuda_ar_q8_0_blk) : (size_t) sub_off * sizeof(half);
                    const size_t sub_bytes = use_q8 ? (size_t) (sub_ne  / 32) * sizeof(ggml_cuda_ar_q8_0_blk) : (size_t) sub_ne  * sizeof(half);
                    const int n_blocks = use_q8
                        ? std::min<int>(128, std::max<int>(1, ((sub_ne / 32) + 7) / 8))
                        : std::min<int>(128, std::max<int>(1, (((sub_ne + 3) / 4) + 255) / 256));
                    for (int i = 0; i < n; ++i) {
                        const int peer = 1 - i;
                        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                        cudaStream_t stream = cuda_ctx->stream();
                        ggml_cuda_set_device(p->devices[i]);
                        if (c == 0 && wait_copy) {
                            CUDA_CHECK(cudaStreamWaitEvent(stream, p->dev_tmp_kernel_done[peer], 0));
                        }
                        char  * loc_ptr  = p->dev_tmp[i]    + slot_off + sub_boff;
                        char  * peer_ptr = p->dev_tmp[peer] + slot_off + slot_half_bytes + sub_boff;
                        float * loc_f32  = static_cast<float *>(tensors[i]->data) + off + sub_off;
                        if (compute_flag[i]) {
                            if (use_q8) {
                                ggml_cuda_ar_quant_f32_to_q8_0<<<n_blocks, 256, 0, stream>>>(
                                    loc_f32, reinterpret_cast<ggml_cuda_ar_q8_0_blk *>(loc_ptr), sub_ne / 32);
                            } else {
                                ggml_cuda_ar_p2p_push_f32_to_f16<<<n_blocks, 256, 0, stream>>>(
                                    loc_f32, reinterpret_cast<half *>(loc_ptr), sub_ne);
                            }
                            CUDA_CHECK(cudaGetLastError());
                        } else {
                            CUDA_CHECK(cudaMemsetAsync(loc_f32, 0, (size_t) sub_ne * sizeof(float), stream));
                            CUDA_CHECK(cudaMemsetAsync(loc_ptr, 0, sub_bytes, stream));
                        }
                        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c * 2], stream));
                        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[i][slot].cpy[c * 2], 0));
                        if (c == 0 && wait_copy) {
                            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[peer], 0));
                        }
                        if (c == 0 && pool_lapped) {
                            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].ker, 0));
                        }
                        CUDA_CHECK(cudaMemcpyPeerAsync(peer_ptr, p->devices[peer], loc_ptr, p->devices[i], sub_bytes, p->streams[i]));
                        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c * 2 + 1], p->streams[i]));
                    }
                }
                p->last_used_copy_engine = false;
                for (int c = 0; c < n_sub; ++c) {
                    const int sub_off = c * sub_base;
                    const int sub_ne  = (c == n_sub - 1) ? (chunk_ne - sub_off) : sub_base;
                    if (sub_ne <= 0) continue;
                    const size_t sub_boff = use_q8 ? (size_t) (sub_off / 32) * sizeof(ggml_cuda_ar_q8_0_blk) : (size_t) sub_off * sizeof(half);
                    const int n_blocks = use_q8
                        ? std::min<int>(128, std::max<int>(1, ((sub_ne / 32) + 7) / 8))
                        : std::min<int>(128, std::max<int>(1, (((sub_ne + 3) / 4) + 255) / 256));
                    for (int i = 0; i < n; ++i) {
                        const int peer = 1 - i;
                        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                        cudaStream_t stream = cuda_ctx->stream();
                        ggml_cuda_set_device(p->devices[i]);
                        CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[peer][slot].cpy[c * 2 + 1], 0));
                        const char * recv_ptr = p->dev_tmp[i] + slot_off + slot_half_bytes + sub_boff;
                        float      * loc_f32  = static_cast<float *>(tensors[i]->data) + off + sub_off;
                        if (use_q8) {
                            ggml_cuda_ar_add_q8_0_to_f32<<<n_blocks, 256, 0, stream>>>(
                                loc_f32, reinterpret_cast<const ggml_cuda_ar_q8_0_blk *>(recv_ptr), sub_ne / 32);
                        } else {
                            ggml_cuda_ar_p2p_add_f16_to_f32<<<n_blocks, 256, 0, stream>>>(
                                loc_f32, reinterpret_cast<const half *>(recv_ptr), sub_ne);
                        }
                        CUDA_CHECK(cudaGetLastError());
                    }
                }
                for (int i = 0; i < n; ++i) {
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    cudaStream_t stream = cuda_ctx->stream();
                    ggml_cuda_set_device(p->devices[i]);
                    CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], stream));
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
                p->slot_ker_valid[slot]      = true;
                p->dev_tmp_kernel_done_valid = true;
            }
            return true;
        }
        const int64_t slot_cap_elems = (int64_t) ((p->copy_bytes / 2) / sizeof(half));
        static const bool opt_ar_defer = nv_env_enabled("NV_OPT_AR_DEFER");
        const bool defer_add = opt_ar_defer && ne <= slot_cap_elems && ne <= 65536;
        if (defer_add && (ne & 3) == 0 && ne <= GGML_CUDA_AR_LAMPORT_MAX_ELEMS && ggml_cuda_ar_ensure_lamport(p)) {
            const int slot      = (int) (p->lamport_seq % GGML_CUDA_AR_LAMPORT_SLOTS);
            const int prev_slot = (int) ((p->lamport_seq + GGML_CUDA_AR_LAMPORT_SLOTS - 1) % GGML_CUDA_AR_LAMPORT_SLOTS);
            const int64_t prev_ne = p->lamport_dirty[prev_slot];
            const int chunk_ne  = (int) ne;
            const int n_blocks  = std::min<int>(256, std::max<int>(1, (int) (((chunk_ne + 3) / 4 + 255) / 256)));
            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();
                ggml_cuda_set_device(p->devices[i]);
                half * peer_buf = p->lamport_buf[peer] + (size_t) slot * GGML_CUDA_AR_LAMPORT_MAX_ELEMS;
                float * loc_f32 = static_cast<float *>(tensors[i]->data);
                const bool epilogue_done = compute_flag[i] &&
                    saved_push[i].slot == slot &&
                    saved_push[i].peer == peer_buf &&
                    saved_push[i].ne == chunk_ne &&
                    saved_push[i].pushed;
                if (compute_flag[i]) {
                    if (!epilogue_done) {
                        ggml_cuda_ar_p2p_push_f32_to_f16<<<n_blocks, 256, 0, stream>>>(
                            loc_f32, peer_buf, chunk_ne);
                        CUDA_CHECK(cudaGetLastError());
                    }
                } else {
                    CUDA_CHECK(cudaMemsetAsync(loc_f32, 0, (size_t) chunk_ne * sizeof(float), stream));
                    // 0x0000 (+0.0) is valid non-sentinel data for Lamport receivers.
                    CUDA_CHECK(cudaMemsetAsync(peer_buf, 0, (size_t) chunk_ne * sizeof(half), stream));
                }
                half * local_prev = (prev_ne > 0)
                    ? (p->lamport_buf[i] + (size_t) prev_slot * GGML_CUDA_AR_LAMPORT_MAX_ELEMS)
                    : nullptr;
                if (prev_ne > chunk_ne) {
                    const int tail4 = (int) ((prev_ne - chunk_ne) >> 2);
                    const int cblk  = std::min<int>(256, std::max<int>(1, (tail4 + 255) / 256));
                    ggml_cuda_ar_lamport_clear_u2<<<cblk, 256, 0, stream>>>(
                        reinterpret_cast<uint2 *>(local_prev + chunk_ne), tail4);
                    CUDA_CHECK(cudaGetLastError());
                }
                const half * local_buf = p->lamport_buf[i] + (size_t) slot * GGML_CUDA_AR_LAMPORT_MAX_ELEMS;
                cuda_ctx->ar_pending = { loc_f32, local_buf, local_prev, chunk_ne, slot, false, true };
            }
            p->lamport_dirty[prev_slot] = 0;
            p->lamport_dirty[slot]      = chunk_ne;
            p->lamport_seq++;
            return true;
        }
        for (int64_t off = 0; off < ne; off += slot_cap_elems) {
            const int chunk_ne = (int) std::min<int64_t>(slot_cap_elems, ne - off);
            const int slot = static_cast<int>((p->call_count++) % GGML_CUDA_AR_POOL_SIZE);
            const bool wait_slot_ker = p->slot_ker_valid[slot];
            const size_t slot_off = (size_t) slot * (p->copy_bytes / 2);
            const int n_blocks = std::min<int>(256, std::max<int>(1, (int) (((chunk_ne + 3) / 4 + 255) / 256)));
            const bool wait_copy = (off == 0) && p->last_used_copy_engine && p->dev_tmp_kernel_done_valid;
            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();
                ggml_cuda_set_device(p->devices[i]);
                if (wait_slot_ker) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[peer][slot].ker, 0));
                }
                if (wait_copy) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, p->dev_tmp_kernel_done[peer], 0));
                }
                half * peer_buf = reinterpret_cast<half *>(p->dev_tmp[peer] + slot_off);
                float * loc_f32 = static_cast<float *>(tensors[i]->data) + off;
                const bool epilogue_done = off == 0 && compute_flag[i] &&
                    saved_push[i].slot == slot &&
                    saved_push[i].peer == peer_buf &&
                    saved_push[i].ne == chunk_ne &&
                    saved_push[i].pushed;
                if (compute_flag[i]) {
                    if (!epilogue_done) {
                        ggml_cuda_ar_p2p_push_f32_to_f16<<<n_blocks, 256, 0, stream>>>(
                            loc_f32, peer_buf, chunk_ne);
                        CUDA_CHECK(cudaGetLastError());
                    }
                } else {
                    CUDA_CHECK(cudaMemsetAsync(loc_f32, 0, (size_t) chunk_ne * sizeof(float), stream));
                    CUDA_CHECK(cudaMemsetAsync(peer_buf, 0, (size_t) chunk_ne * sizeof(half), stream));
                }
                CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].app, stream));
            }
            p->slot_ker_valid[slot]  = false;
            p->last_used_copy_engine = false;
            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                cudaStream_t stream = cuda_ctx->stream();
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[peer][slot].app, 0));
                const half * local_buf = reinterpret_cast<const half *>(p->dev_tmp[i] + slot_off);
                float * loc_f32 = static_cast<float *>(tensors[i]->data) + off;
                if (defer_add) {
                    cuda_ctx->ar_pending = { loc_f32, local_buf, nullptr, chunk_ne, slot, false, false };
                } else {
                    ggml_cuda_ar_p2p_add_f16_to_f32<<<n_blocks, 256, 0, stream>>>(
                        loc_f32, local_buf, chunk_ne);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            p->dev_tmp_kernel_done_valid = false;
            p->last_used_small_p2p       = true;
        }
        return true;
    }

    if (prev_deferred_slot >= 0) {
        for (int i = 0; i < n; ++i) {
            auto * c = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][prev_deferred_slot].ker, c->stream()));
        }
        p->slot_ker_valid[prev_deferred_slot] = true;
    }

    const ggml_type kernel_type = use_bf16 ? (p->use_fp16_wire ? GGML_TYPE_F16 : GGML_TYPE_BF16) : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    bool use_copy_engine =
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold &&
        ggml_cuda_ar_ensure_scratch(p, backends, true);

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        if (p->use_fp16_wire) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
            for (int i = 0; i < n; ++i) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                bf16_tmp[i].pool = &cuda_ctx->pool();
                bf16_tmp[i].alloc(ne);
                ggml_cuda_set_device(p->devices[i]);
                if (compute_flag[i]) {
                    to_fp16(tensors[i]->data, reinterpret_cast<half *>(bf16_tmp[i].get()), ne, cuda_ctx->stream());
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
                }
                copy_src_ptr[i] = bf16_tmp[i].get();
            }
        } else {
            to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
            for (int i = 0; i < n; ++i) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                bf16_tmp[i].pool = &cuda_ctx->pool();
                bf16_tmp[i].alloc(ne);
                ggml_cuda_set_device(p->devices[i]);
                if (compute_flag[i]) {
                    to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
                }
                copy_src_ptr[i] = bf16_tmp[i].get();
            }
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            if (p->use_fp16_wire) {
                GGML_ASSERT(kernel_type == GGML_TYPE_F16);
                half  * src[GGML_CUDA_MAX_DEVICES] = {};
                float * dst[GGML_CUDA_MAX_DEVICES] = {};
                for (int i = 0; i < n; ++i) {
                    src[i] = static_cast<half *>(copy_src_ptr[i]);
                    dst[i] = static_cast<float *>(tensors[i]->data);
                }
                ok = ggml_cuda_ar_allreduce_copy_outer<half, float>(
                    p, backends, src, dst, inner_compute, ne);
            } else {
                GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
                nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
                float       * dst[GGML_CUDA_MAX_DEVICES] = {};
                for (int i = 0; i < n; ++i) {
                    src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                    dst[i] = static_cast<float *>(tensors[i]->data);
                }
                ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                    p, backends, src, dst, inner_compute, ne);
            }
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                    reinterpret_cast<const T_wire *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes), \
                    static_cast<int>(chunk_elems), \
                    ggml_cuda_ar_arrival_ptr(p, slot, i), \
                    ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                    token)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    if (p->use_fp16_wire) {
                        LAUNCH_AR_KERNEL(float, half);
                    } else {
                        LAUNCH_AR_KERNEL(float, nv_bfloat16);
                    }
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());

                if (last_chunk) {
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
            p->slot_ker_valid[slot] = last_chunk;
        }
    }

    return ok;
}

bool ggml_cuda_ar_prepare_push(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor          ** tensors) {
    if (p == nullptr || p->n_devices != 2) {
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        auto * c = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        c->ar_push = {};
    }
    static const bool opt_epilogue_push = nv_opt_global() && nv_opt_ar() && nv_env_enabled("NV_OPT_AR_EPILOGUE_PUSH");
    if (!opt_epilogue_push) {
        return false;
    }
    if (tensors[0] == nullptr || tensors[1] == nullptr) {
        return false;
    }
    if (tensors[0]->type != GGML_TYPE_F32 || tensors[1]->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne = ggml_nelements(tensors[0]);
    const size_t input_nbytes = ggml_nbytes(tensors[0]);
    if (ne <= 0 || (ne & 3) != 0 || ne != ggml_nelements(tensors[1]) ||
            !ggml_is_contiguous(tensors[0]) || !ggml_is_contiguous(tensors[1])) {
        return false;
    }
    const bool use_bf16 = p->bf16_threshold > 0 && input_nbytes >= p->bf16_threshold;
    if (!use_bf16 || !p->use_fp16_wire || !p->p2p_ok || p->ar_mode != 1) {
        return false;
    }
    if (!ggml_cuda_ar_ensure_scratch(p, backends, false) || p->copy_bytes < 4 * sizeof(half)) {
        return false;
    }
    static const bool opt_ar_dma = []() {
        const char * e = getenv("NV_OPT_AR_DMA");
        return e == nullptr || e[0] != '0';
    }();
    const size_t fp16_wire_bytes = (size_t) ne * sizeof(half);
    if (opt_ar_dma && fp16_wire_bytes >= 256 * 1024) {
        return false;
    }
    static const bool opt_ar_defer = nv_env_enabled("NV_OPT_AR_DEFER");
    if (opt_ar_defer && ne <= GGML_CUDA_AR_LAMPORT_MAX_ELEMS && ggml_cuda_ar_ensure_lamport(p)) {
        const int slot = (int) (p->lamport_seq % GGML_CUDA_AR_LAMPORT_SLOTS);
        for (int i = 0; i < 2; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            const int peer = 1 - i;
            auto * c = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            half * peer_buf = p->lamport_buf[peer] + (size_t) slot * GGML_CUDA_AR_LAMPORT_MAX_ELEMS;
            c->ar_push = { tensors[i], peer_buf, ne, slot, false };
        }
        return true;
    }
    const int64_t slot_cap_elems = (int64_t) ((p->copy_bytes / 2) / sizeof(half));
    if (ne > slot_cap_elems) {
        return false;
    }
    const int slot = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    // Only arm when peer slot is already transitively fenced by prior small-P2P ev.app.
    if (p->slot_ker_valid[slot] || (p->last_used_copy_engine && p->dev_tmp_kernel_done_valid)) {
        return false;
    }
    const size_t slot_off = (size_t) slot * (p->copy_bytes / 2);
    for (int i = 0; i < 2; ++i) {
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const int peer = 1 - i;
        auto * c = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        half * peer_buf = reinterpret_cast<half *>(p->dev_tmp[peer] + slot_off);
        c->ar_push = { tensors[i], peer_buf, ne, slot, false };
    }
    return true;
}

void ggml_cuda_ar_flush_pending(ggml_backend_cuda_context & ctx) {
    if (ctx.ar_pending.slot >= 0 && !ctx.ar_pending.consumed) {
        ggml_cuda_set_device(ctx.device);
        const int n_blocks = std::min<int>(256, std::max<int>(1, (int) (((ctx.ar_pending.ne + 3) / 4 + 255) / 256)));
        ggml_cuda_ar_p2p_add_f16_to_f32<<<n_blocks, 256, 0, ctx.stream()>>>(
            ctx.ar_pending.loc, ctx.ar_pending.peer, (int) ctx.ar_pending.ne,
            ctx.ar_pending.clr_peer, ctx.ar_pending.lamport);
        CUDA_CHECK(cudaGetLastError());
        ctx.ar_pending.consumed = true;
    }
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_prepare_push(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
void ggml_cuda_ar_flush_pending(ggml_backend_cuda_context &) {
}

#endif // !defined(GGML_USE_MUSA)
