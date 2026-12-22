#include "cuda_runtime.h"

#if !defined(__x86_64__)
#error "The CUDA emulator's fiber switch is written for x86-64."
#endif

namespace emu {

thread_local Block tl;

// Saves the callee-saved registers on the current stack, stores its stack
// pointer in *from, and continues on the stack `to`.
extern "C" void emu_switch(void** from, void* to);
asm(R"(
.text
.globl emu_switch
.type emu_switch,@function
emu_switch:
  pushq %rbp
  pushq %rbx
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  movq %rsp, (%rdi)
  movq %rsi, %rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbx
  popq %rbp
  ret
.size emu_switch,.-emu_switch
.section .note.GNU-stack,"",@progbits
.text
)");

static constexpr std::size_t kStackBytes = 256 * 1024;

void yield() { emu_switch(&tl.stack_pointer[tl.current], tl.scheduler_sp); }

static void fiber_main() {
  (*tl.body)();
  tl.done[tl.current] = true;
  --tl.alive;
  tl.progress = true;
  yield();
  std::abort();  // a finished fiber is never resumed
}

void wait(Barrier& b, int size) {
  const unsigned generation = b.generation;
  if (++b.count == size) {
    b.count = 0;
    ++b.generation;
    tl.progress = true;
    return;
  }
  while (b.generation == generation) yield();
}

static void run_block() {
  const int n = tl.threads;
  tl.all = {};
  tl.warp.assign((n + 31) / 32, {});
  tl.exchange.assign(2 * n, 0);
  tl.done.assign(n, false);
  tl.stack_pointer.assign(n, nullptr);
  while (static_cast<int>(tl.stacks.size()) < n) tl.stacks.emplace_back(kStackBytes);
  for (int i = 0; i < n; ++i) {
    // Offset each stack a little, or all of them compete for the same cache lines.
    auto top = reinterpret_cast<std::uintptr_t>(tl.stacks[i].data() + kStackBytes - i % 64 * 576) & ~std::uintptr_t(15);
    auto* sp = reinterpret_cast<void**>(top);
    *--sp = nullptr;  // keeps the stack aligned as if fiber_main had been called
    *--sp = reinterpret_cast<void*>(&fiber_main);
    for (int r = 0; r < 6; ++r) *--sp = nullptr;
    tl.stack_pointer[i] = sp;
  }
  tl.alive = n;
  while (tl.alive > 0) {
    tl.progress = false;
    for (int i = 0; i < n; ++i) {
      if (tl.done[i]) continue;
      tl.current = i;
      emu_switch(&tl.scheduler_sp, tl.stack_pointer[i]);
    }
    if (!tl.progress) {
      std::fprintf(stderr, "CUDA emulator: deadlock, not every thread reached the same barrier\n");
      std::abort();
    }
  }
}

void launch(dim3 grid, dim3 block, const std::function<void()>& body) {
  const long blocks = long(grid.x) * grid.y * grid.z;
  const int threads = static_cast<int>(block.x * block.y * block.z);
  if (blocks == 0 || threads == 0 || threads > 1024) {
    std::fprintf(stderr, "CUDA emulator: invalid launch size\n");
    std::abort();
  }
#pragma omp parallel for schedule(dynamic) if (blocks > 64)
  for (long b = 0; b < blocks; ++b) {
    tl.grid = grid;
    tl.block = block;
    tl.index = dim3(unsigned(b % grid.x), unsigned(b / grid.x % grid.y), unsigned(b / grid.x / grid.y));
    tl.threads = threads;
    tl.body = &body;
    run_block();
  }
}

}  // namespace emu
