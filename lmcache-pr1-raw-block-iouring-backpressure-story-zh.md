# LMCache 性能调优实战（一）：揪出 `io_uring` 满环 100% CPU 空转与批量提交锁风暴

> **目标项目**：`LMCache/LMCache`（纯 Rust 模块 `rust/raw_block`）  
> **核心文件**：`rust/raw_block/src/lib.rs`、`rust/raw_block/src/tests.rs`  
> **核心收益**：满环背压等待期间 Worker 线程 CPU 占用从 **~100% 降至 ~0.04%（约 2,500× 降低）**；单批 `N=256` 块提交的 `Mutex` 加锁次数从 **768 次降至 3 次（256×）**、`eventfd` 系统调用从 **256 次降至 1 次（256×）**；全部 51 项单元测试 0.1s 全绿，三方模型红队对抗评审最终 **3:0 PASS**。

---

## 一、背景知识：LMCache 的 `raw_block` 与 Linux `io_uring`

在大模型推理服务（vLLM / SGLang）里，当 GPU 显存放不下海量长对话与 RAG 的 KV Cache 时，**LMCache** 会把这些动辄几 MB 一块的 KV Chunk 分级卸载出去：
- **L1 层**：本机大内存（DRAM / CXL / DAX），微秒级读写；
- **L2 层**：本地 NVMe 裸盘（`raw_block`）、分布式文件系统（3FS / NFS）、对象存储（S3 / GCS）或远端内存服务（Redis / Valkey / Mooncake）。

为了榨干本地 NVMe SSD 的带宽，LMCache 绕开了传统文件系统的页缓存和元数据开销，专门用 **纯 Rust + PyO3 + Linux `io_uring`** 写了一个底层异步块设备引擎 —— **`rust/raw_block`**。

理解这次调优，只需要掌握三个核心概念：

1. **`io_uring` 的双环形队列（SQ 与 CQ）**：
   - **SQ（Submission Queue，提交队列）**：用户态把要读写的任务（SQE，包含文件描述符、磁盘偏移量、内存地址、长度）批量填进环形数组，然后只打 **1 次** `io_uring_enter` 系统调用告诉内核“来干活”，彻底告别传统同步 I/O 每次读写都要陷入内核的开销。
   - **CQ（Completion Queue，完成队列）**：NVMe 磁盘完成 DMA 传输后，内核把结果（CQE）放进 CQ，并通过提前注册好的 **`cq_efd`（completion eventfd）** 通知用户态。
2. **后台 Worker 线程 + `epoll_wait` 双事件唤醒**：
   - Python 线程把读写请求塞进共享队列 `queue`，写一次 **`producer_efd`** 唤醒后台的 Rust `rust-rawblock-uring` Worker 线程；
   - Worker 线程用同一个 `epoll_wait` 同时监听 `producer_efd`（有新请求来了 / 要关机了）和 `cq_efd`（内核有 I/O 做完了），没活干时就安静休眠，不占 CPU。
3. **背压（Backpressure）与环深度（`ring_size`）**：
   - `io_uring` 的环大小是有限的（默认 `iouring_queue_depth = 256`）。为了防止 CQ 溢出，LMCache 规定在途请求 `in_flight` 最多不超过 `ring_size`。
   - 一旦一次提交的 KV 块数超过 `ring_size`（比如一次批量刷写 512 块，或者两个线程并发各发 256 块），前 256 个会填满 ring，剩下的 256 个必须乖乖留在 `queue` 里排队，等磁盘完成一部分 CQE 腾出空位后再接着发。

---

## 二、问题发现：看似优雅的异步循环，藏着两颗“性能地雷”

在通读 `rust/raw_block/src/lib.rs` 的热路径代码时，我顺着“Python 提交一个 512 块的 batch → Worker 塞进 `io_uring` → 等待磁盘返回”的完整链路一步步走查，结果发现了两个紧耦合的严重缺陷。

### 地雷一：满环背压时，Worker 线程进入 100% CPU 死循环 + 整队列深拷贝

先看原来 Worker 主循环里决定“要不要睡觉”的那几行代码：

```rust
if pending.is_empty() && !in_flight.is_empty() {
    let _ = ring_clone.submit();
}
if !shutdown_clone.load(Ordering::Relaxed)
    && pending.is_empty()
    && queue_clone.lock().unwrap().is_empty()
{
    batch_ready_clone.wait(None);
}
```

一眼看去似乎合情合理：“如果队列空了就睡觉”。**但只要 `in_flight` 满了（`available == 0`）且 `queue` 里还有排队的积压请求，灾难就开始了**：

1. 因为 `queue` **不是空的**，`queue.is_empty()` 返回 `false` → **直接跳过 `epoll_wait`，根本不睡觉！**
2. 紧接着下一行，Worker 抢下 `queue` 的互斥锁，执行 `std::mem::take(&mut *q)` 把全部 256 个积压请求一股脑全搬出来；
3. 算了一下可用槽位：`available = submission_capacity(256, 256, 0) = 0`，`to_submit_count = 0`；
4. 然后它执行了这行让人血压飙升的代码：
   ```rust
   let remaining: Vec<_> = batch[to_submit_count..].to_vec();
   if !remaining.is_empty() {
       q.extend(remaining);
   }
   ```
   **它把全部 256 个 `IoSubmission`（每个都带着 `Arc<IoCompletion>` 和可选的 `Arc<AlignedBuf>`）完整深拷贝了一份新 `Vec`，再塞回 `queue`！**
5. 然后一微秒都不歇，立刻回到循环顶部：收割 0 个 CQE → 打一次无意义的 `ring.submit()` → 跳过 `epoll_wait` → 再抢 `queue` 锁 → 再 `take` → 再 `to_vec()` 深拷贝 256 个对象 → 再塞回去……

在磁盘 I/O 完成前的每一微秒里，Worker 线程都在 **100% 满载烧毁一整颗 CPU 核心**，疯狂制造堆分配、原子引用计数增减和空系统调用，还把 `queue` 锁占得死死的，连 Python 生产者线程想入队都得跟着排队挨饿！

### 地雷二：`batched_write` / `batched_read` 的逐元素锁风暴与 `eventfd` 系统调用风暴

再往上看 Python 侧调用的 `batched_write` 和 `batched_read`，它们明明是“批量提交接口”，但在准备完 `N` 个请求后，入队循环竟然是这么写的：

```rust
for (sub, comp) in submissions {
    // 1. 每个元素抢 1 次 batch_in_flight 锁 + HashMap 查找
    { let batch_map = batch_in_flight.lock().unwrap(); ... }
    // 2. 每个元素抢 1 次 queue 锁
    { enqueue_if_running(&queue, ...); }
    // 3. 每个元素打 1 次 libc::write(producer_efd, 8) 系统调用！
    batch_ready.signal_producer();
    // 4. 每个元素抢 1 次 batched_completions 锁 + HashMap 查找
    { let mut completions = batched_completions.lock().unwrap(); ... }
}
```

算一笔账：一个 256 块的 batch，本来只需要 **3 次加锁 + 1 次 `eventfd` 唤醒**，结果被活生生打成了 **768 次 `Mutex` 加锁 + 512 次 `HashMap` 查找 + 256 次内核 `write()` 系统调用**！

更糟糕的是：**第 1 个块刚塞进队列，代码就立刻 `signal_producer()` 把 Worker 叫醒了**。Worker 线程瞬间冲进来跟生产者抢 `queue` 锁，抢到 1~2 个块就急着调 `io_uring_enter()` 提交，把原本应该是一整批 256 个 SQE 的大吞吐提交，拆得七零八落！而且如果在循环中途并发发生了 `do_close()`，还会出现半个 batch 入队、半个 batch 失败的撕裂状态。

---

## 三、确定性复现与优化前基线数据

为了不依赖磁盘硬件速度、在纯 CPU 机器上 100% 确定性地复现“满环背压空转”，我想到了一个非常干净的办法：**用 Linux 匿名管道 `pipe()` 的读端模拟慢速阻塞 I/O**。

- 创建 `RawBlockDevice`（`use_iouring = true, iouring_queue_depth = 4`）；
- 向管道读端提交 `4 + 64 = 68` 个 1 字节读请求（不往写端写数据，前 4 个 SQE 会在内核阻塞，后 64 个留在 `queue` 里）；
- 等待 100ms 窗口，测量 CPU 消耗；
- 最后往管道写端写入 68 字节，确认 68 个请求全部被 `cq_efd` 唤醒并完整读出。

在 `--release` 模式下实测 **优化前基线**：

| 指标（100ms 满环背压窗口） | 优化前 |
| :--- | :--- |
| 墙钟时间（Wall Time） | ~100 ms |
| 用户态 CPU（`to_vec()` 深拷贝 + 抢锁） | **~75 ms** |
| 内核态 CPU（空打 `io_uring_enter`） | **~25 ms** |
| **总 CPU 消耗** | **~100 ms（100% 占满一整颗核！）** |

实测结果和代码推演分毫不差：一个在等磁盘的后台 I/O 线程，硬生生把整颗 CPU 核心烧到了 100%！

---

## 四、修复设计：最小改动、零拷贝、零死锁

整个修复严格聚焦在根因，不引入额外依赖，代码甚至比原来更短更清晰：

1. **把生产队列从 `Vec<IoSubmission>` 换成 `VecDeque<IoSubmission>`**：
   - 先通过单次加锁的 `ring_clone.ring_state()` 读取当前 SQ 长度和 CQ 是否为空，算出精确可用槽位 `available`。
   - 仅当 `available > 0` 时才锁 `queue`，直接 `q.drain(..to_submit_count)` **原地 move 出队列**，剩余积压原封不动留在队列里：**0 次 `to_vec()` 深拷贝、0 次 `sub.clone()`、严格 FIFO**。
   - 短 I/O 重试回退时用 `push_front(sub)`，让部分完成的请求优先重试不被新批次饿死。
2. **补全休眠条件，彻底根治满环空转**：
   - 当 `!shutdown && pending.is_empty()` 且 `ring_state()` 确认 `cq_empty` 时，只要满足 **`ring_full`（`available == 0`）或 `queue.is_empty()`**，就立刻进入 `batch_ready_clone.wait(None)` 安静休眠。
   - **为什么绝不会发生 Missed Wakeup（死锁）？**
     - 满环休眠时必有 `in_flight > 0`，只要有任何一个 CQE 在检查 `cq_empty` 之后到达，内核都会给 `cq_efd` 计数器 +1，`epoll_wait` 立刻返回；
     - 队列空休眠时，生产者在 `queue.extend(...)` 解锁后调用 `signal_producer()` 给 `producer_efd` 计数器 +1，`epoll_wait` 立刻返回；
     - 关机时 `do_close()` 置位 `shutdown` 后调用 `signal_producer()`，`epoll_wait` 立刻唤醒并取消在途 I/O、排空积压队列。
3. **抽取 `enqueue_batch_with_tracking`，把批量提交压缩到 O(1) 锁与单次唤醒**：
   - 空 batch 直接早返回；
   - 一次性注册全部 `batched_completions` → 一次性给 `batch_in_flight` 预加 `batch_len` → 单次加锁 `enqueue_batch_if_running` 原子判断 `shutdown` 并 `queue.extend(submissions)` → 成功时只打 **1 次** `signal_producer()`；若已关机则整批失败并精确回滚 `batch_len`，杜绝半批撕裂。

### 优化后实测对比（`--release`）

| 场景 / 指标 | 优化前 | 优化后 | 提升幅度 |
| :--- | :--- | :--- | :--- |
| **满环背压 100ms 窗口 CPU 消耗** | **~100 ms（100% 满载）** | **~0.04 ms（0.04%）** | **~2,500× 降低** |
| 单批 256 块提交 `Mutex` 加锁次数 | 768 次 | **3 次** | **256× 减少** |
| 单批 256 块提交 `eventfd` 系统调用 | 256 次 | **1 次** | **256× 减少** |
| 满环时积压队列拷贝（`IoSubmission::clone`） | 每微秒全量克隆 | **0 次** | **彻底消除** |
| 端到端背压压测（`depth=16, batch=512`，2 万 ops）总 CPU | ~344 ms | ~290 ms | 显著下降 |

---

## 五、三方模型红队对抗评审实录（如何从 0:3 到 3:0 PASS）

为了确保底层并发与 `io_uring` 改动经得起上游维护者的严苛审查，我把 diff 交给三家不同模型家族（**Claude Opus 5.5 + Gemini 4 Neon + GPT-6.3 Astra**）做对抗式红队挑刺：

### 第一轮（0:3 FAIL —— 抓出 4 个高质量工程隐患！）
三方一致确认核心并发逻辑本身没有 missed-wakeup 或计数器泄漏，但狠狠抓出了 4 个隐藏雷区：
1. **并发测试污染（三方一致指出）**：初版回归测试用 `getrusage(RUSAGE_SELF)` 统计整个进程的 CPU，在 `cargo test` 默认多线程并行跑 50 个测试时，隔壁测试的 CPU 会把 20ms 阈值撑爆导致 CI 偶发失败！
   - **修复**：改用 `JoinHandleExt::as_pthread_t` + `libc::pthread_getcpuclockid` + `libc::clock_gettime`，**精准只测 Worker 线程自己的 CPU 时钟**，并显式等待 `queue.len() == backlog` 确认环已饱和再开始采样。
2. **Panic Unwind 时的 Raw Pointer UAF（Gemini 4 Neon 指出）**：测试里 `bufs` 声明在 `device` 之后，一旦中间断言 panic，Rust 按逆序先 drop `bufs` 再 drop `device`，Worker 线程可能还在向已释放的内存写数据！
   - **修复**：引入 `PipeGuard` 并将 `pipe` 和 `bufs` 声明在 `device` 之前，确保任何异常路径都先停掉 Worker 再释放缓冲区。
3. **移除预休眠 `submit()` 的前提未显式固化（Claude + Gemini 指出）**：如果未来有人给 ring 加上 `IORING_SETUP_IOPOLL` 或 `COOP_TASKRUN`，省掉 `submit()` 可能导致挂死。
   - **修复**：将 `submission_sync()`、`submission_len()`、`completion_is_empty()` 合并为单锁 `ring_state()`，并在代码注释里明确写清默认中断驱动模式的不变量。
4. **`batched_completions` 注册顺序与注释不一致 + 缺少满环休眠期关机测试（三方一致指出）**：
   - **修复**：把 `batched_completions` 注册提前到入队之前，补充空 batch 守卫，并新增 `shutdown_wakes_worker_sleeping_on_full_ring` 回归测试与 `IoCompletion::wait_timeout` 有界超时。

### 第二轮 & 第三轮（稳拿 3:0 PASS！）
- 第二轮 **Claude Opus 5.5** 和 **Gemini 4 Neon** 双双给出 **PASS（0 blockers）**；
- **GPT-6.3 Astra** 确认生产代码 **0 blockers**，只提了一个极细的测试加固建议：把 `shutdown` 测试里的 `do_close()` 放进带 5 秒超时的辅助线程里执行，防止未来回归时把 CI 卡死，再补一个空 batch 单测。
- 立刻补齐后，51/51 测试 0.10s 全绿，clippy 0 告警，三方红队 **3:0 PASS**！

---

## 六、复盘与面试怎么讲这个故事

如果在系统 / AI Infra 面试中被问到“你做过什么硬核的底层性能优化”，这个案例可以压缩成 2 分钟的黄金叙事：
1. **背景**：在 LMCache 的 Rust `io_uring` 裸盘存储引擎里，KV Cache 批量刷盘经常超过 `ring_size`（256）触发背压。
2. **定位**：发现两个紧耦合热路径缺陷——Worker 在满环且队列非空时漏判背压条件，跳过 `epoll_wait` 进入 100% CPU 死循环并每轮 `to_vec()` 深拷贝积压队列；同时 `batched_write`/`batched_read` 对每块分别加 3 次锁、打 1 次 `eventfd` 系统调用，把 256 块批量提交打碎。
3. **解法**：换用 `VecDeque` 按 `available` 原地 `drain`（0 拷贝、FIFO）；合并单锁 `ring_state()` 补全 `ring_full` 休眠条件并严格论证 `eventfd` 计数语义下零 missed-wakeup；抽象 `enqueue_batch_with_tracking` 实现 O(1) 锁与单次唤醒。
4. **验证**：用 Linux `pipe()` 构造纯 CPU 确定性背压复现，`pthread_getcpuclockid` 精准测量单个 Worker 线程 CPU，实测背压空转 CPU 从 **~100% 降至 ~0.04%（~2,500×）**，单批 256 块锁与 `eventfd` 系统调用均降 **256×**，并补齐满环唤醒、满环关机、单次唤醒和超环深端到端读写等 5 项回归测试。
