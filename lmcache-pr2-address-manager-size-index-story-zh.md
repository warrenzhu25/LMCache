# LMCache 性能调优实战（二）：把核心内存分配器 `AddressManager` 从 $O(N)$ 线性扫描升级为 $O(\log N)$ 双索引 Best-Fit

> **目标项目**：`LMCache/LMCache`（纯 Python 核心内存底座 `lmcache/v1/memory_management.py`）  
> **核心文件**：`lmcache/v1/memory_management.py`、`tests/v1/test_address_manager.py`  
> **核心收益**：10,000 小碎片场景下 `allocate + free` 提速 **~11×（~215 ms → ~19 ms）**，`batched_allocate` 提速 **~2.7×**，OOM 探测提速 **~246×（~197 ms → ~0.8 ms）**；85/85 单元测试 0.44s 全绿，三方模型红队对抗评审 **3:0 PASS**。

---

## 一、背景知识：`AddressManager` 在 LMCache 里的角色

在 LMCache 中，无论是本机 **DRAM L1 内存池（`TensorMemoryAllocator` / `LazyMemoryAllocator` / `MixedMemoryAllocator`）**、**Device-DAX 持久化内存（`DevDaxMemoryAllocator`）**，还是 **GPUDirect Storage 裸盘槽位（`GdsL1MemoryManager`）**，它们底层管理一段大连续虚拟地址空间（比如 64 GiB ~ 512 GiB）时，全都共用同一个核心分配器 —— **`AddressManager`**。

它的职责跟操作系统里的 `malloc` 非常像，核心提供四个操作：
1. **`allocate(size)`**：在空闲区间里找一块至少 `aligned_size` 大的空洞，切下来返回 `(start, aligned_size)`；
2. **`batched_allocate(size, batch_size)`**：原子地一次性切出 `batch_size` 块同样大小的区域（如果凑不够，整个操作回滚不改任何状态，直接抛 `RuntimeError`）；
3. **`free(address, size)`**：归还一块区域，如果前后正好紧挨着其他空闲块（且不跨 `segment_bytes` 边界），就把它们**合并（Coalesce）**成一个更大的连续空闲块；
4. **`sbrk(size)`**：动态扩容地址空间，并按需与末尾空闲块合并。

---

## 二、问题发现：一棵按地址排序的树，撑不起混合尺寸碎片负载

打开 `lmcache/v1/memory_management.py` 看 `AddressManager` 的内部数据结构，你会立刻发现一个经典的教科书级瓶颈：

```python
self._explicit_list: SortedList[FreeBlock] = SortedList(key=lambda x: x.start)
```

为了在 `free()` 时能用 `bisect_left` 在 $O(\log N)$ 时间内找到前后相邻的空闲块做合并，它只维护了**一棵按起始地址 `start` 排序的 `SortedList`**。

这在“所有 KV Chunk 尺寸完全一样”的简单场景下问题不大；但在真实的大模型生产负载里，**混合尺寸分配**越来越普遍：
- **满块 KV Chunk + 尾部不完整 Unfull Chunk**（不同长度对话的最后一块大小不一）；
- **Hybrid 混合架构模型**（Full Attention、Sliding Window、Mamba 等不同 Object Group 的 KV 块大小各不相同）；
- **带 `segment_bytes` 分段注册的内存池**（为了配合 RDMA / GPU 传输，空闲块不能跨段合并）。

一旦运行一段时间，地址空间前半段积累了成千上万个“比当前请求尺寸小”的小空洞碎片，灾难就来了：

```python
for block in self._explicit_list:
    if block.size >= aligned_size:
        break
```

**每一次 `allocate()` 和 `batched_allocate()`，都要在全局互斥锁 `self._lock` 里从头到尾 $O(N)$ 线性扫描成千上万个不满足尺寸的小碎片！** 更糟的是，如果总空闲内存明明不够（OOM 探测，触发 L1 淘汰前经常发生），`batched_allocate()` 也要把整棵列表从头扫到尾才报错退出！

---

## 三、优化前基线压测（纯 CPU 复现）

在地址空间中构造 `N = 2,000` 和 `N = 10,000` 个孤立的 1-page（4 KiB）小空洞碎片，加上末尾连续空闲区，测试 8-page（32 KiB）块的分配与释放：

| 压测场景 | 优化前（线性扫描） |
| :--- | :--- |
| 无碎片 `allocate + free`（10,000 次） | ~60 ms（~6 µs/op） |
| 2,000 碎片 `allocate + free`（1,000 次） | **~51 ms（~51 µs/op）** |
| 10,000 碎片 `allocate + free`（1,000 次） | **~215 ms（~215 µs/op，严格线性恶化！）** |
| 10,000 碎片 `batched_allocate(16) + free`（300 次） | **~112 ms（~374 µs/batch）** |
| 10,000 碎片 `batched_allocate` OOM 探测（500 次） | **~197 ms（~394 µs/op）** |

从 0 碎片到 10,000 碎片，单次分配延迟暴涨 **36 倍**，而且全程霸占 `AddressManager._lock` 全局锁！

---

## 四、修复设计：经典双索引 Best-Fit 分配器

解法非常干净，不需要任何第三方新依赖（复用已有的 `sortedcontainers.SortedList`）：

1. **双索引协同（Dual-Index）**：
   - **主索引 `self._explicit_list`**（按 `start` 排序）：继续负责 `free()` / `sbrk()` 时的 $O(\log N)$ 相邻块查找与合并；
   - **二级索引 `self._size_index`**（按 `(size, start)` 排序）：专门负责 $O(\log N)$ 尺寸查找！相同大小时按最小 `start` 打破平局。
2. **严守 `SortedKeyList` 不变量（杜绝原地改 Key）**：
   - `SortedList(key=...)` 在内部缓存了每个元素的排序 key。因此封装 `_add_block()` 与 `_remove_block()`，并在 `_coalesce()` 的三条合并分支（`merge_prev && merge_succ`、`merge_prev`、`merge_succ`）里，**严格先从 `_size_index`（及变更 `start` 时的 `_explicit_list`）移除，再修改 `size`/`start`，最后重新插入**。
3. **`allocate()` 升级为 $O(\log N)$ Best-Fit**：
   - 直接 `idx = self._size_index.bisect_key_left((aligned_size, 0))` 一步定位到**最小的可满足空洞**，`block = self._size_index.pop(idx)` + `self._explicit_list.remove(block)`；
   - 相比 First-Fit，不仅复杂度从 $O(N)$ 降为 $O(\log N)$，还能优先填满刚好合适的小空洞、避免过早切碎大连续区。
4. **`batched_allocate()` 增加 $O(1)$ 容量快速失败 + 跳过全部小碎片**：
   - 先做 $O(1)$ 总空闲容量守卫：`if total_needed > self._size - self.total_allocated_size: raise RuntimeError(...)`；
   - 再用 `start_idx = self._size_index.bisect_key_left((aligned_size, 0))` 配合惰性切片 `self._size_index.islice(start_idx)`，**100% 跳过所有 `< aligned_size` 的小碎片**；若碎片凑不够依然保持原子回滚。
5. **强化 `check_consistency()`**：
   - 校验两棵树长度一致、`_size_index` 严格递增、引用完全同一批 `FreeBlock` 对象（`id(b)` 集合相等），并且对每个块用 `bisect_key_left((block.size, block.start))` 验证内部缓存 key 没有因误修改而过期。

### 优化前后对比

| 压测场景 | 优化前 | 优化后 | 提升 |
| :--- | :--- | :--- | :--- |
| 2,000 碎片 `allocate + free`（1,000 次） | ~51 ms | **~16 ms** | **~3× 提速** |
| 10,000 碎片 `allocate + free`（1,000 次） | ~215 ms | **~19 ms** | **~11× 提速** |
| 10,000 碎片 `batched_allocate(16) + free`（300 次） | ~112 ms | **~42 ms** | **~2.7× 提速** |
| 10,000 碎片 `batched_allocate` OOM 探测（500 次） | ~197 ms | **~0.8 ms** | **~246× 提速** |
| 无碎片单块 `allocate + free`（10,000 次） | ~60 ms | ~88 ms | +3 µs/op（可控微开销） |

---

## 五、三方模型红队对抗评审实录（如何从第一轮打磨到 3:0 PASS）

把 diff 交给 **Claude Opus 5.5 + Gemini 4 Neon + GPT-6.3 Astra** 三方独立红队对抗评审：

### 第一轮：核心算法全绿，抓出 2 个高质量测试与不变量隐患
三方一致确认 `_coalesce`、`allocate`、`batched_allocate`、`free`、`sbrk` 的双索引维护 0 bug，同时共同揪出了两个非常专业的问题：
1. **墙钟时间单测在共享 CI 上会 Flaky（三方一致指出）**：初版用了 `time.perf_counter()` 对比 500 vs 8,000 碎片耗时，遇到 CI 机器调度抖动可能误报。
   - **修复**：改为 **100% 确定性的算法结构断言** —— 继承 `SortedKeyList` 构造 `_NoScanSortedKeyList` 禁止 `__iter__`，在 500 碎片下证明 `allocate()`、`batched_allocate()` 和快速失败 OOM **0 次线性遍历 `_explicit_list`**（无修复必挂，有修复 0 flaky！）。
2. **`check_consistency()` 抓不住 `SortedKeyList` 内部过期缓存 Key（GPT-6.3 + Claude 指出）**：两棵树共享同一批可变 `FreeBlock` 对象，如果未来有人原地改了 `block.size` 没重插，简单的有序性和集合比较都会放过，但 `bisect_key_left` 会查不到导致假 OOM！
   - **修复**：在 `check_consistency()` 里增加 `bisect_key_left((block.size, block.start))` 精确回查，并新增回归测试故意原地修改 `block.size` 验证能立刻检出。
3. **顺手核查并补全**：全仓库验证 `total_allocated_size` 仅由 `AddressManager` 内部维护、无任何调用方依赖 `batched_allocate` 返回地址顺序；`__init__` 从 `_explicit_list` 填充 `_size_index` 防止生成器耗尽；补充跨多尺寸空洞与 segment 边界的批量分配回归测试。

### 第二轮：85/85 单测 0.44s 全绿，三方红队 **3:0 PASS**！
