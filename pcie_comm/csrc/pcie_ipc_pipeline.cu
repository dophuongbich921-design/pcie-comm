// H20 TP4 butterfly and H19 TP8 CE/GDR ring, adapted to process-local handles.
// Payloads live in CUDA IPC slabs; process-shared pinned flags carry readiness.
#include "pcie_comm/comm/pcie_ipc_all_reduce.cuh"
#include "tvm_ffi_utils.h"
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/string.h>
#include <atomic>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef PCIE_COMM_PIPELINE_RDMA
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#endif
#ifdef PCIE_COMM_PIPELINE_RDMA
namespace pipeipc_rdma {
namespace pipeipc = ::pipeipc_rdma;
#else
namespace pipeipc_ce {
namespace pipeipc = ::pipeipc_ce;
#endif
namespace ipc = pcie_comm::comm::pcie_ipc;
using tvm::ffi::Array;
using tvm::ffi::String;
constexpr int SLOT_BYTES = 128, RANK_SLOTS = 64, MAX_STEPS = 28;
constexpr int GRANT = 0, ACK = 1, PLAN = 2, BEGIN = 3, DONE = 4, READY = 8, ARRIVE = 36;

inline void ck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}

inline void require(bool b, const char* message) {
  if (!b)
    throw std::invalid_argument(message);
}

struct Flags {
  char* base;
  int world;

  __host__ __device__ int32_t* at(int rank, int slot) const {
    return reinterpret_cast<int32_t*>(base + (rank * RANK_SLOTS + slot) * SLOT_BYTES);
  }

  __host__ __device__ int32_t* error() const {
    return at(world, 0);
  }
};

__global__ void bump(uint32_t* epoch) {
  ++*epoch;
}

__global__ void publish(int32_t* flag, const uint32_t* epoch) {
  ipc::store_release_i32(flag, static_cast<int32_t>(*epoch));
}

__device__ void fatal_if(Flags f) {
  if (ipc::load_acquire_i32(f.error()))
    asm volatile("trap;");
}

__global__ void wait(int32_t* flag, const uint32_t* epoch, Flags f) {
  int32_t target = static_cast<int32_t>(*epoch);
  while (!ipc::generation_reached(ipc::load_acquire_i32(flag), target)) {
    fatal_if(f);
    __nanosleep(200);
  }
}

__global__ void grant_wait(Flags f, const uint32_t* epoch, int rank) {
  for (int r = 0; r < f.world; ++r)
    if (r != rank) {
      int32_t target = static_cast<int32_t>(*epoch);
      while (!ipc::generation_reached(ipc::load_acquire_i32(f.at(r, GRANT)), target)) {
        fatal_if(f);
        __nanosleep(200);
      }
    }
}

__global__ void begin_plan(Flags f, int rank, int plan, const uint32_t* epoch) {
  ipc::store_release_i32(f.at(rank, PLAN), plan);
  ipc::store_release_i32(f.at(rank, BEGIN), static_cast<int32_t>(*epoch));
}

__global__ void wait_nic(uint32_t* flag, const uint32_t* epoch, Flags f) {
  // The sender performs receive-data RDMA read-back, then a fenced inline flag.
  while (!ipc::generation_reached(ipc::load_acquire_i32(reinterpret_cast<int32_t*>(flag)),
                                  static_cast<int32_t>(*epoch))) {
    fatal_if(f);
    __nanosleep(200);
  }
}

template <typename T>
__global__ void add_segments(char* dst, const char* a, const char* b, size_t bytes, int segments,
                             size_t stride) {
  size_t packs = bytes / 16, total = packs * segments;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * (size_t)blockDim.x) {
    size_t off = (i / packs) * stride + (i % packs) * 16;
    uint4 av;
    if ((reinterpret_cast<uintptr_t>(a) & 15u) == 0)
      av = *reinterpret_cast<const uint4*>(a + off);
    else {
      // Contiguous Torch views may start at a two-byte storage offset.
      auto* lanes = reinterpret_cast<uint16_t*>(&av);
      for (int j = 0; j < 8; ++j)
        lanes[j] = reinterpret_cast<const uint16_t*>(a + off)[j];
    }
    *reinterpret_cast<uint4*>(dst + off) =
        ipc::packed_add_u4<T>(av, *reinterpret_cast<const uint4*>(b + off));
  }
}

template <typename T>
__global__ void reduce_to_output(char* shared_dst, char* output, const char* a, const char* b,
                                 size_t bytes) {
  // Keep an IPC-readable owner quarter for the gather, and materialize the
  // owner's caller-owned output in the same pass. Output views need not be
  // 16-byte aligned, even though the internal IPC slab always is.
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < bytes / 16;
       i += gridDim.x * (size_t)blockDim.x) {
    uint4 v = ipc::packed_add_u4<T>(reinterpret_cast<const uint4*>(a)[i],
                                    reinterpret_cast<const uint4*>(b)[i]);
    reinterpret_cast<uint4*>(shared_dst)[i] = v;
    if ((reinterpret_cast<uintptr_t>(output) & 15u) == 0)
      reinterpret_cast<uint4*>(output)[i] = v;
    else {
      const auto* lanes = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        reinterpret_cast<uint16_t*>(output + i * 16)[j] = lanes[j];
    }
  }
}

__global__ void copy_output(char* output, const char* input, size_t bytes, int segments,
                            size_t stride) {
  size_t packs = bytes / 16;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < packs * segments;
       i += gridDim.x * (size_t)blockDim.x) {
    size_t off = (i / packs) * stride + (i % packs) * 16;
    uint4 v = *reinterpret_cast<const uint4*>(input + off);
    if ((reinterpret_cast<uintptr_t>(output) & 15u) == 0)
      *reinterpret_cast<uint4*>(output + off) = v;
    else {
      const auto* lanes = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        reinterpret_cast<uint16_t*>(output + off)[j] = lanes[j];
    }
  }
}

struct Plan {
  int id, pieces;
  size_t bytes;
#ifdef PCIE_COMM_PIPELINE_RDMA
  struct Step {
    ibv_sge sg[3]{};
    ibv_send_wr wr[3]{};
    uint32_t flag = 0;
  };

  Step steps[MAX_STEPS];
#endif
};

struct Handle {
  int rank = 0, world = 0, device = 0, fd = -1;
  size_t capacity = 0, flag_bytes = 0;
  char *slab[8]{}, *mapping = nullptr;
  bool pinned = false, rdma = false;
  Flags flags{};
  cudaStream_t copy{}, notify{};
  cudaEvent_t fork{}, copy_done{}, notify_done{}, copied[28]{}, ready[28]{};
  std::atomic<bool> stop{false}, started{false};
  std::atomic<uint64_t> submissions{0}, completions{0};
  std::thread proxy;
  std::mutex plan_mutex;
  std::vector<std::shared_ptr<Plan>> plans;
#ifdef PCIE_COMM_PIPELINE_RDMA
  ibv_context* context = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr *mr = nullptr, *flush_mr = nullptr;
  void* flush = nullptr;
  uint16_t lid = 0;
  ibv_mtu mtu = IBV_MTU_1024;
  uint64_t remote_base = 0;
  uint32_t remote_key = 0;
  int port = 1, cpu = -1;
#endif
  char* acc() const {
    return slab[rank];
  }

  char* out(int r) const {
    return slab[r] + capacity;
  }

  char* rs(int r) const {
    return slab[r] + 2 * capacity;
  }

  char* ag(int r) const {
    return slab[r] + 3 * capacity;
  }

  uint32_t* xf() const {
    return reinterpret_cast<uint32_t*>(slab[rank] + 4 * capacity);
  }

  uint32_t* epoch() const {
    return reinterpret_cast<uint32_t*>(slab[rank] + 4 * capacity + 128);
  }

  bool sender() const {
    return world == 8 && (rank == 3 || rank == 7);
  }

  bool receiver() const {
    return world == 8 && (rank == 0 || rank == 4);
  }

  ~Handle() {
    stop.store(true);
    if (proxy.joinable())
      proxy.join();
    cudaSetDevice(device);
    if (copy)
      cudaStreamSynchronize(copy);
    if (notify)
      cudaStreamSynchronize(notify);
#ifdef PCIE_COMM_PIPELINE_RDMA
    if (qp)
      ibv_destroy_qp(qp);
    if (cq)
      ibv_destroy_cq(cq);
    if (flush_mr)
      ibv_dereg_mr(flush_mr);
    if (mr)
      ibv_dereg_mr(mr);
    if (pd)
      ibv_dealloc_pd(pd);
    if (context)
      ibv_close_device(context);
    if (flush)
      cudaFreeHost(flush);
#endif
    for (int k = 0; k < 28; ++k) {
      if (copied[k])
        cudaEventDestroy(copied[k]);
      if (ready[k])
        cudaEventDestroy(ready[k]);
    }
    if (fork)
      cudaEventDestroy(fork);
    if (copy_done)
      cudaEventDestroy(copy_done);
    if (notify_done)
      cudaEventDestroy(notify_done);
    if (copy)
      cudaStreamDestroy(copy);
    if (notify)
      cudaStreamDestroy(notify);
    if (pinned)
      cudaHostUnregister(mapping);
    if (mapping)
      munmap(mapping, flag_bytes);
    if (fd >= 0)
      close(fd);
  }

  std::shared_ptr<Plan> plan_for(size_t bytes, int pieces);
#ifdef PCIE_COMM_PIPELINE_RDMA
  void open_nic(const std::string& name, int selected_port, int selected_cpu);
  void run_proxy();
#endif
};
#ifdef PCIE_COMM_PIPELINE_RDMA
static void vk(int value, const char* what) {
  if (value)
    throw std::runtime_error(std::string(what) + ": " + strerror(value > 0 ? value : errno));
}

void Handle::open_nic(const std::string& name, int selected_port, int selected_cpu) {
  if (!sender() && !receiver())
    return;
  port = selected_port;
  cpu = selected_cpu;
  int count = 0;
  ibv_device** list = ibv_get_device_list(&count);
  require(list != nullptr, "ibv_get_device_list failed");
  for (int i = 0; i < count; ++i)
    if (name == ibv_get_device_name(list[i]))
      context = ibv_open_device(list[i]);
  ibv_free_device_list(list);
  require(context != nullptr, "RDMA device unavailable");
  ibv_port_attr attr{};
  vk(ibv_query_port(context, port, &attr), "query port");
  require(attr.state == IBV_PORT_ACTIVE && attr.link_layer == IBV_LINK_LAYER_INFINIBAND &&
              attr.lid != 0,
          "pipeline RDMA requires an active InfiniBand LID port (RoCE is not supported)");
  lid = attr.lid;
  mtu = attr.active_mtu;
  pd = ibv_alloc_pd(context);
  require(pd != nullptr, "alloc PD failed");
  cq = ibv_create_cq(context, 128, nullptr, nullptr, 0);
  require(cq != nullptr, "create CQ failed");
  ibv_qp_init_attr qi{};
  qi.qp_type = IBV_QPT_RC;
  qi.send_cq = cq;
  qi.recv_cq = cq;
  qi.cap.max_send_wr = 128;
  qi.cap.max_send_sge = 1;
  qi.cap.max_inline_data = 4;
  qp = ibv_create_qp(pd, &qi);
  require(qp != nullptr, "create QP failed");
  mr = ibv_reg_mr(pd, slab[rank], 4 * capacity + 256,
                  IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
  require(mr != nullptr, "GPUDirect GPU memory registration failed");
  ck(cudaHostAlloc(&flush, 128, cudaHostAllocDefault));
  flush_mr = ibv_reg_mr(pd, flush, 128, IBV_ACCESS_LOCAL_WRITE);
  require(flush_mr != nullptr, "read-back buffer registration failed");
}

void Handle::run_proxy() {
  if (cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (cpu >= CPU_SETSIZE) {
      __atomic_store_n(flags.error(), 1, __ATOMIC_RELEASE);
      started = true;
      return;
    }
    CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set)) {
      __atomic_store_n(flags.error(), 1, __ATOMIC_RELEASE);
      started = true;
      return;
    }
  }
  pthread_setname_np(pthread_self(), "pcie-rdma");
  started.store(true);
  try {
    for (uint32_t epoch = 1; !stop.load(); ++epoch) {
      auto reached = [&](int32_t* flag) {
        return ipc::generation_reached(__atomic_load_n(flag, __ATOMIC_ACQUIRE),
                                       static_cast<int32_t>(epoch));
      };
      while (!reached(flags.at(rank, BEGIN))) {
        if (stop.load() || __atomic_load_n(flags.error(), __ATOMIC_ACQUIRE))
          return;
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      int id = __atomic_load_n(flags.at(rank, PLAN), __ATOMIC_ACQUIRE);
      std::shared_ptr<Plan> plan;
      {
        std::lock_guard<std::mutex> lock(plan_mutex);
        require(id >= 0 && id < int(plans.size()), "invalid RDMA plan");
        plan = plans[id];
      }
      for (int slot = 0; slot < 14 * plan->pieces; ++slot) {
        while (!reached(flags.at(rank, READY + slot))) {
          if (stop.load() || __atomic_load_n(flags.error(), __ATOMIC_ACQUIRE))
            return;
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        auto& s = plan->steps[slot];
        s.flag = epoch;
        ibv_send_wr* bad = nullptr;
        vk(ibv_post_send(qp, &s.wr[0], &bad), "post send");
        ++submissions;
      }
      int expected = 14 * plan->pieces * 3, count = 0;
      while (count < expected) {
        if (stop.load())
          return;
        ibv_wc wc[16];
        int n = ibv_poll_cq(cq, 16, wc);
        require(n >= 0, "poll CQ failed");
        for (int j = 0; j < n; ++j)
          require(wc[j].status == IBV_WC_SUCCESS, "RDMA completion failed");
        count += n;
      }
      completions += expected;
      __atomic_store_n(flags.at(rank, DONE), static_cast<int32_t>(epoch), __ATOMIC_RELEASE);
    }
  } catch (...) {
    __atomic_store_n(flags.error(), 1, __ATOMIC_RELEASE);
  }
}
#endif
std::shared_ptr<Plan> Handle::plan_for(size_t bytes, int pieces) {
  std::lock_guard<std::mutex> lock(plan_mutex);
  for (auto& p : plans)
    if (p->bytes == bytes && p->pieces == pieces)
      return p;
  auto p = std::make_shared<Plan>();
  p->id = int(plans.size());
  p->bytes = bytes;
  p->pieces = pieces;
#ifdef PCIE_COMM_PIPELINE_RDMA
  if (sender()) {
    size_t chunk = bytes / 8, piece_bytes = chunk / pieces;
    for (int k = 0; k < 14; ++k)
      for (int piece = 0; piece < pieces; ++piece) {
        int slot = k * pieces + piece;
        auto& s = p->steps[slot];
        bool rs_phase = k < 7;
        int j = rs_phase ? k : k - 7, c = rs_phase ? (rank - j + 8) % 8 : (rank + 1 - j + 8) % 8;
        size_t offset = c * chunk + piece * piece_bytes;
        s.sg[0].addr = reinterpret_cast<uintptr_t>((rs_phase ? acc() : out(rank)) + offset);
        s.sg[0].length = piece_bytes;
        s.sg[0].lkey = mr->lkey;
        s.wr[0].opcode = IBV_WR_RDMA_WRITE;
        s.wr[0].send_flags = IBV_SEND_SIGNALED;
        s.wr[0].sg_list = &s.sg[0];
        s.wr[0].num_sge = 1;
        s.wr[0].wr.rdma.remote_addr = remote_base + (rs_phase ? 2 : 3) * capacity + offset;
        s.wr[0].wr.rdma.rkey = remote_key;
        s.sg[1].addr = reinterpret_cast<uintptr_t>(flush);
        s.sg[1].length = 8;
        s.sg[1].lkey = flush_mr->lkey;
        s.wr[1].opcode = IBV_WR_RDMA_READ;
        s.wr[1].send_flags = IBV_SEND_SIGNALED;
        s.wr[1].sg_list = &s.sg[1];
        s.wr[1].num_sge = 1;
        s.wr[1].wr.rdma.remote_addr = s.wr[0].wr.rdma.remote_addr;
        s.wr[1].wr.rdma.rkey = remote_key;
        s.sg[2].addr = reinterpret_cast<uintptr_t>(&s.flag);
        s.sg[2].length = 4;
        s.wr[2].opcode = IBV_WR_RDMA_WRITE;
        s.wr[2].send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE | IBV_SEND_FENCE;
        s.wr[2].sg_list = &s.sg[2];
        s.wr[2].num_sge = 1;
        s.wr[2].wr.rdma.remote_addr = remote_base + 4 * capacity + slot * 4;
        s.wr[2].wr.rdma.rkey = remote_key;
        s.wr[0].next = &s.wr[1];
        s.wr[1].next = &s.wr[2];
      }
  }
#endif
  plans.push_back(p);
  return p;
}

static void fork(Handle& h, cudaStream_t stream) {
  ck(cudaEventRecord(h.fork, stream));
  ck(cudaStreamWaitEvent(h.copy, h.fork));
  ck(cudaStreamWaitEvent(h.notify, h.fork));
}

static void join(Handle& h, cudaStream_t stream) {
  ck(cudaEventRecord(h.copy_done, h.copy));
  ck(cudaEventRecord(h.notify_done, h.notify));
  ck(cudaStreamWaitEvent(stream, h.copy_done));
  ck(cudaStreamWaitEvent(stream, h.notify_done));
}

static void copied(Handle& h, int target, int slot, cudaStream_t stream) {
  ck(cudaEventRecord(h.copied[slot], h.copy));
  ck(cudaStreamWaitEvent(h.notify, h.copied[slot]));
  publish<<<1, 1, 0, h.notify>>>(h.flags.at(target, ARRIVE + slot), h.epoch());
  wait<<<1, 1, 0, stream>>>(h.flags.at(h.rank, ARRIVE + slot), h.epoch(), h.flags);
}

template <typename T>
static void butterfly(Handle& h, const T* input, T* output, size_t bytes, int pieces,
                      cudaStream_t stream) {
  int r = h.rank, a = r ^ 2, b = r ^ 1;
  size_t H = bytes / 2, S = bytes / 4, PB = S / pieces, ownHalf = (r >> 1) * H, ownQ = r * S,
         otherQ = ownHalf + (1 - (r & 1)) * S;
  const char* in = reinterpret_cast<const char*>(input);
  char* out = reinterpret_cast<char*>(output);
  // Every peer finishes reading the previous gather before granting this
  // generation. Neither staging nor a queued user's output consumer is raced.
  bump<<<1, 1, 0, stream>>>(h.epoch());
  publish<<<1, 1, 0, stream>>>(h.flags.at(r, GRANT), h.epoch());
  grant_wait<<<1, 1, 0, stream>>>(h.flags, h.epoch(), r);
  fork(h, stream);
  for (int stage = 0; stage < 4; ++stage)
    for (int p = 0; p < pieces; ++p) {
      int slot = stage * pieces + p, peer = (stage == 0 || stage == 3) ? a : b;
      size_t off = p * PB;
      if (stage > 0)
        ck(cudaStreamWaitEvent(h.copy, h.ready[(stage - 1) * pieces + p]));
      if (stage == 0) {
        if (pieces == 1)
          ck(cudaMemcpyAsync(h.rs(a), in + H - ownHalf, H, cudaMemcpyDeviceToDevice, h.copy));
        else
          for (int q = 0; q < 2; ++q)
            ck(cudaMemcpyAsync(h.rs(a) + q * S + off, in + H - ownHalf + q * S + off, PB,
                               cudaMemcpyDeviceToDevice, h.copy));
      } else if (stage == 1)
        ck(cudaMemcpyAsync(h.ag(b) + off, h.acc() + otherQ + off, PB, cudaMemcpyDeviceToDevice,
                           h.copy));
      else if (stage == 2)
        ck(cudaMemcpyAsync(h.out(b) + ownQ + off, h.out(r) + ownQ + off, PB,
                           cudaMemcpyDeviceToDevice, h.copy));
      else {
        if (pieces == 1)
          ck(cudaMemcpyAsync(h.out(a) + ownHalf, h.out(r) + ownHalf, H, cudaMemcpyDeviceToDevice,
                             h.copy));
        else
          for (int q = 0; q < 2; ++q)
            ck(cudaMemcpyAsync(h.out(a) + ownHalf + q * S + off, h.out(r) + ownHalf + q * S + off,
                               PB, cudaMemcpyDeviceToDevice, h.copy));
      }
      copied(h, peer, slot, stream);
      if (stage == 0)
        add_segments<T><<<2048, 256, 0, stream>>>(h.acc() + ownHalf + off, in + ownHalf + off,
                                                  h.rs(r) + off, pieces == 1 ? H : PB,
                                                  pieces == 1 ? 1 : 2, S);
      else if (stage == 1)
        reduce_to_output<T><<<2048, 256, 0, stream>>>(h.out(r) + ownQ + off, out + ownQ + off,
                                                      h.acc() + ownQ + off, h.ag(r) + off, PB);
      // Publish the piece's forwarding dependency before its local user copy,
      // so the copy stream can push the next gather hop concurrently.
      ck(cudaEventRecord(h.ready[slot], stream));
      if (stage == 2)
        copy_output<<<2048, 256, 0, stream>>>(out + otherQ + off, h.out(r) + otherQ + off, PB, 1,
                                              0);
      else if (stage == 3) {
        size_t otherHalf = H - ownHalf;
        copy_output<<<2048, 256, 0, stream>>>(out + otherHalf + off, h.out(r) + otherHalf + off,
                                              pieces == 1 ? H : PB, pieces == 1 ? 1 : 2, S);
      }
    }
  join(h, stream);
}

template <typename T>
static void ring(Handle& h, const T* input, T* output, size_t bytes, int pieces,
                 cudaStream_t stream) {
  int r = h.rank, next = (r + 1) % 8, prev = (r + 7) % 8;
  bool tx_cross = next / 4 != r / 4, rx_cross = prev / 4 != r / 4;
  auto plan = h.plan_for(bytes, pieces);
  size_t CH = bytes / 8, PB = CH / pieces;
  bump<<<1, 1, 0, stream>>>(h.epoch());
  if (tx_cross)
    begin_plan<<<1, 1, 0, stream>>>(h.flags, r, plan->id, h.epoch());
  ck(cudaMemcpyAsync(h.acc(), input, bytes, cudaMemcpyDeviceToDevice, stream));
  fork(h, stream);
  for (int k = 0; k < 14; ++k)
    for (int p = 0; p < pieces; ++p) {
      int slot = k * pieces + p;
      bool rs_phase = k < 7;
      int j = rs_phase ? k : k - 7;
      int send = rs_phase ? (r - j + 8) % 8 : (r + 1 - j + 8) % 8,
          recv = rs_phase ? (r - j - 1 + 16) % 8 : (r - j + 8) % 8;
      size_t so = send * CH + p * PB, ro = recv * CH + p * PB;
      if (k > 0)
        ck(cudaStreamWaitEvent(h.copy, h.ready[(k - 1) * pieces + p]));
      if (tx_cross)
        publish<<<1, 1, 0, h.copy>>>(h.flags.at(r, READY + slot), h.epoch());
      else {
        ck(cudaMemcpyAsync((rs_phase ? h.rs(next) : h.ag(next)) + so,
                           (rs_phase ? h.acc() : h.out(r)) + so, PB, cudaMemcpyDeviceToDevice,
                           h.copy));
        ck(cudaEventRecord(h.copied[slot], h.copy));
        ck(cudaStreamWaitEvent(h.notify, h.copied[slot]));
        publish<<<1, 1, 0, h.notify>>>(h.flags.at(next, ARRIVE + slot), h.epoch());
      }
      if (rx_cross)
        wait_nic<<<1, 1, 0, stream>>>(h.xf() + slot, h.epoch(), h.flags);
      else
        wait<<<1, 1, 0, stream>>>(h.flags.at(r, ARRIVE + slot), h.epoch(), h.flags);
      if (rs_phase) {
        add_segments<T>
            <<<512, 256, 0, stream>>>(h.acc() + ro, h.acc() + ro, h.rs(r) + ro, PB, 1, 0);
        if (k == 6)
          ck(cudaMemcpyAsync(h.out(r) + ro, h.acc() + ro, PB, cudaMemcpyDeviceToDevice, stream));
      } else
        ck(cudaMemcpyAsync(h.out(r) + ro, h.ag(r) + ro, PB, cudaMemcpyDeviceToDevice, stream));
      ck(cudaEventRecord(h.ready[slot], stream));
    }
  join(h, stream);
  if (tx_cross)
    wait<<<1, 1, 0, stream>>>(h.flags.at(r, DONE), h.epoch(), h.flags);
  ck(cudaMemcpyAsync(output, h.out(r), bytes, cudaMemcpyDeviceToDevice, stream));
  publish<<<1, 1, 0, stream>>>(h.flags.at(prev, ACK), h.epoch());
  wait<<<1, 1, 0, stream>>>(h.flags.at(r, ACK), h.epoch(), h.flags);
}

int64_t pipeline_workspace_size(int64_t max_numel) {
  pipeipc::require(max_numel > 0 && max_numel % 8 == 0, "invalid pipeline capacity");
  return 4 * max_numel * 2 + 256;
}

int64_t pipeline_flag_bytes(int64_t world) {
  pipeipc::require(world == 4 || world == 8, "pipeline supports TP4/TP8");
  return (world * pipeipc::RANK_SLOTS + 1) * pipeipc::SLOT_BYTES;
}

int64_t pipeline_init(tvm::ffi::Array<int64_t> ptrs, int64_t rank, int64_t max_numel,
                      tvm::ffi::String path, bool rdma, tvm::ffi::String nic, int64_t port,
                      int64_t cpu) {
  using namespace pipeipc;
  require(ptrs.size() == 4 || ptrs.size() == 8, "pipeline supports TP4/TP8");
  require(rank >= 0 && rank < int64_t(ptrs.size()), "invalid rank");
  require((ptrs.size() == 8) == rdma, "TP8 pipeline requires RDMA; TP4 pipeline is CE-only");
#ifndef PCIE_COMM_PIPELINE_RDMA
  require(!rdma, "module was built without RDMA");
#endif
  pipeline_workspace_size(max_numel);
  auto h = std::make_unique<Handle>();
  h->rank = rank;
  h->world = ptrs.size();
  h->capacity = max_numel * 2;
  h->rdma = rdma;
  ck(cudaGetDevice(&h->device));
  for (int r = 0; r < h->world; ++r) {
    require(ptrs[r] != 0, "null IPC slab");
    h->slab[r] = reinterpret_cast<char*>(ptrs[r]);
  }
  h->flag_bytes = pipeline_flag_bytes(h->world);
  h->fd = open(std::string(path).c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
  require(h->fd >= 0, "cannot open process-shared flag file");
  struct stat st{};
  require(fstat(h->fd, &st) == 0 && st.st_uid == getuid() && S_ISREG(st.st_mode) &&
              size_t(st.st_size) == h->flag_bytes,
          "invalid process-shared flag file");
  void* mapping = mmap(nullptr, h->flag_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, h->fd, 0);
  require(mapping != MAP_FAILED, "mmap flags failed");
  h->mapping = static_cast<char*>(mapping);
  ck(cudaHostRegister(h->mapping, h->flag_bytes,
                      cudaHostRegisterMapped | cudaHostRegisterPortable));
  h->pinned = true;
  void* device_flags = nullptr;
  ck(cudaHostGetDevicePointer(&device_flags, h->mapping, 0));
  h->flags = {static_cast<char*>(device_flags), h->world};
  // CPU and GPU addresses are identical on the supported UVA Linux hosts.
  require(device_flags == h->mapping, "mapped flags require UVA-identical host/device pointers");
  ck(cudaMemset(h->slab[rank], 0, 4 * h->capacity + 256));
  ck(cudaStreamCreateWithFlags(&h->copy, cudaStreamNonBlocking));
  ck(cudaStreamCreateWithFlags(&h->notify, cudaStreamNonBlocking));
  auto event = [](cudaEvent_t* e) { ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming)); };
  event(&h->fork);
  event(&h->copy_done);
  event(&h->notify_done);
  for (int k = 0; k < 28; ++k) {
    event(&h->copied[k]);
    event(&h->ready[k]);
  }
#ifdef PCIE_COMM_PIPELINE_RDMA
  if (rdma)
    h->open_nic(std::string(nic), port, cpu);
#endif
  return reinterpret_cast<int64_t>(h.release());
}

tvm::ffi::Array<int64_t> pipeline_metadata(int64_t handle) {
  auto& h = *reinterpret_cast<pipeipc::Handle*>(handle);
#ifdef PCIE_COMM_PIPELINE_RDMA
  if (h.qp)
    return {int64_t(h.qp->qp_num), int64_t(h.lid),      reinterpret_cast<int64_t>(h.slab[h.rank]),
            int64_t(h.capacity),   int64_t(h.mr->rkey), int64_t(h.mtu)};
#endif
  return {0, 0, 0, 0, 0, 0};
}

void pipeline_connect(int64_t handle, tvm::ffi::Array<int64_t> remote) {
  using namespace pipeipc;
  auto& h = *reinterpret_cast<Handle*>(handle);
#ifdef PCIE_COMM_PIPELINE_RDMA
  if (h.qp) {
    require(remote.size() == 6 && remote[0] > 0 && remote[3] == int64_t(h.capacity),
            "invalid RDMA peer metadata");
    h.remote_base = remote[2];
    h.remote_key = remote[4];
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT;
    a.pkey_index = 0;
    a.port_num = h.port;
    a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    vk(ibv_modify_qp(h.qp, &a,
                     IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS),
       "QP INIT");
    a = {};
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = static_cast<ibv_mtu>(std::min(int(h.mtu), int(remote[5])));
    a.dest_qp_num = remote[0];
    a.rq_psn = 0;
    a.max_dest_rd_atomic = 4;
    a.min_rnr_timer = 12;
    a.ah_attr.dlid = remote[1];
    a.ah_attr.port_num = h.port;
    vk(ibv_modify_qp(h.qp, &a,
                     IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                         IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
       "QP RTR");
    a = {};
    a.qp_state = IBV_QPS_RTS;
    a.sq_psn = 0;
    a.timeout = 14;
    a.retry_cnt = 7;
    a.rnr_retry = 7;
    a.max_rd_atomic = 4;
    vk(ibv_modify_qp(h.qp, &a,
                     IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                         IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC),
       "QP RTS");
    if (h.sender()) {
      h.proxy = std::thread([&h] { h.run_proxy(); });
      while (!h.started.load())
        std::this_thread::yield();
      require(!*h.flags.error(), "proxy CPU affinity failed");
    }
  }
#else
  (void)h;
  (void)remote;
#endif
}

void pipeline_dispose(int64_t handle) {
  auto* h = reinterpret_cast<pipeipc::Handle*>(handle);
  ffi::CUDADeviceGuard guard(h->device);
  delete h;
}

void pipeline_all_reduce(int64_t handle, TensorView input, TensorView output, int64_t pieces) {
  using namespace pipeipc;
  auto& h = *reinterpret_cast<Handle*>(handle);
  ffi::CUDADeviceGuard guard(input.device().device_id);
  require(input.device().device_id == h.device && output.device().device_id == h.device,
          "pipeline tensor device mismatch");
  require(input.IsContiguous() && output.IsContiguous() && input.numel() == output.numel(),
          "pipeline requires equal contiguous input/output");
  require(encode_dlpack_dtype(input.dtype()) == encode_dlpack_dtype(output.dtype()),
          "pipeline dtype mismatch");
  require(pieces == 1 || pieces == 2, "pipeline supports one or two pieces");
  int64_t n = input.numel();
  require(n > 0 && size_t(n * 2) <= h.capacity && n % (h.world * pieces * 8) == 0,
          "pipeline shape/capacity/alignment unsupported");
  require(input.data_ptr() != output.data_ptr(), "pipeline requires out-of-place output");
  auto stream = get_stream(input.device());
  switch (encode_dlpack_dtype(input.dtype())) {
    case bfloat16_code:
      if (h.world == 4)
        butterfly(h, (const nv_bfloat16*)input.data_ptr(), (nv_bfloat16*)output.data_ptr(), n * 2,
                  pieces, stream);
      else
        ring(h, (const nv_bfloat16*)input.data_ptr(), (nv_bfloat16*)output.data_ptr(), n * 2,
             pieces, stream);
      break;
    case float16_code:
      if (h.world == 4)
        butterfly(h, (const half*)input.data_ptr(), (half*)output.data_ptr(), n * 2, pieces,
                  stream);
      else
        ring(h, (const half*)input.data_ptr(), (half*)output.data_ptr(), n * 2, pieces, stream);
      break;
    default:
      throw std::invalid_argument("pipeline supports BF16/FP16 only");
  }
  ck(cudaPeekAtLastError());
}

tvm::ffi::Array<int64_t> pipeline_stats(int64_t handle) {
  auto& h = *reinterpret_cast<pipeipc::Handle*>(handle);
  std::lock_guard<std::mutex> lock(h.plan_mutex);
  return {int64_t(h.submissions.load()), int64_t(h.completions.load()), int64_t(h.plans.size()),
          int64_t(h.proxy.joinable())};
}
}  // namespace pipeipc_{ce,rdma}
#ifdef PCIE_COMM_PIPELINE_RDMA
namespace pipeipc = ::pipeipc_rdma;
#else
namespace pipeipc = ::pipeipc_ce;
#endif
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_workspace_size, pipeipc::pipeline_workspace_size);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_flag_bytes, pipeipc::pipeline_flag_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_init, pipeipc::pipeline_init);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_metadata, pipeipc::pipeline_metadata);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_connect, pipeipc::pipeline_connect);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_dispose, pipeipc::pipeline_dispose);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_all_reduce, pipeipc::pipeline_all_reduce);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_stats, pipeipc::pipeline_stats);
