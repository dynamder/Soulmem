//! 工作记忆：滑动窗口 + 记忆簇 + 活跃记录。
//!
//! 四块状态各自内部可变，因此公开方法一律只取 `&self`；`Arc<WorkingMemory>` 可跨线程共享，
//! 调用方不需要（也无法）拿到独占引用。

// 为什么所有变更方法都只取 `&self`：检索管线按契约接收 `Arc<WorkingMemory>`
// （见 `DefaultPipelineConfig::into_request`），编排层并行处理一批 query 时同时存在多份 `Arc`。
// 若变更要求 `&mut self`，调用方只能退化成 `Arc::get_mut`，而共享计数 > 1 时它返回 `None`
// ——变更被静默跳过，既无法察觉也无法恢复。
//
// 四块状态的可变性载体：`WorkingState` 是 `parking_lot::RwLock`；`SlidingWindow` 自身即内部可变
// （`Arc<RwLock<..>>` + 原子计数）；记忆簇是 `MemoryClusterHandle`；`records` 是
// `parking_lot::RwLock<HashMap<..>>`。
//
// 锁的纪律：`records` 只经 `read_records` / `write_records` 的闭包访问，锁守卫一律不外泄
// （`parking_lot` 守卫默认 `!Send`，闭包形式从结构上排除"守卫跨越 await 存活"）。
//
// 这些锁只保护各自字段，跨字段的复合不变量（例如"簇里新增节点的同时登记活跃记录"）不由它们
// 保证：`add_node` 先写簇、再写 `records`，两把锁不同时持有；更强的原子性要由调用方定义顺序契约。

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub mod record;
pub mod sliding_window;

use self::record::{Record, UserFeedback};
use self::sliding_window::SlidingWindow;
use crate::cluster::cluster_handle::MemoryClusterHandle;
use crate::cluster::memory_cluster::MemoryCluster;
use soul_mem_core::memory_note::MemoryId;
use soul_mem_query::embedding::note::EmbeddedMemoryNote;

/// 工作记忆状态。
///
/// 实现 `Copy`：它只经 [`WorkingMemory::state`] 按值读出，取值不越过任何锁边界。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum WorkingState {
    /// 空闲：当前没有进行中的交互。
    Idle,
    /// 工作：正在处理一次交互。
    Working,
}

/// 工作记忆结构体(SlidingWindow & MemoryCluster & records)。
///
/// 全部字段内部可变，因此公开方法一律只取 `&self`（见模块注释）。
#[derive(Debug)]
pub struct WorkingMemory {
    state: RwLock<WorkingState>,
    sliding_window: SlidingWindow,
    memory_cluster: MemoryClusterHandle,
    records: RwLock<HashMap<MemoryId, Record>>,
    // 本工作循环内的提取命中计数（循环开始时清空）
    cycle_hits: RwLock<HashMap<MemoryId, u32>>,
}

impl WorkingMemory {
    /// 新建工作记忆。
    ///
    /// `window_capacity` 是滑动窗口的容量：`push` 报告超容后，由调用方 `pop` 队首并
    /// 决定是否摘要（见 [`sliding_window`] 的模块注释）。
    pub fn new(window_capacity: usize) -> Self {
        Self {
            state: RwLock::new(WorkingState::Idle),
            sliding_window: SlidingWindow::new(window_capacity),
            memory_cluster: MemoryCluster::new().into_handle(),
            records: RwLock::new(HashMap::new()),
            cycle_hits: RwLock::new(HashMap::new()),
        }
    }

    // 状态机

    /// 当前状态（按值读出）。
    pub fn state(&self) -> WorkingState {
        *self.state.read()
    }

    /// 转入 `Working`；进入新的工作循环时清空本循环命中计数。
    pub fn transition_to_working(&self) {
        // 两把锁不同时持有（见模块注释）：先放掉 `state` 再清计数。重复清空是幂等的。
        let entered_new_cycle = {
            let mut state = self.state.write();
            let entered_new_cycle = *state != WorkingState::Working;
            *state = WorkingState::Working;
            entered_new_cycle
        };
        if entered_new_cycle {
            self.cycle_hits.write().clear();
        }
    }

    /// 转入 `Idle`。
    pub fn transition_to_idle(&self) {
        *self.state.write() = WorkingState::Idle;
    }

    /// 是否处于 `Working`。
    pub fn is_working(&self) -> bool {
        self.state() == WorkingState::Working
    }

    // 滑动窗口

    /// 滑动窗口引用。
    ///
    /// 返回共享引用即可：`SlidingWindow` 自身内部可变。
    pub fn sliding_window(&self) -> &SlidingWindow {
        &self.sliding_window
    }

    // 记忆簇

    /// 新增节点，并为它登记活跃记录（记录已存在时保留原记录，不重置计数）。
    pub fn add_node(&self, node: EmbeddedMemoryNote) {
        let node_id = node.note().id();
        self.memory_cluster
            .write(|cluster| cluster.add_single_node(node));

        self.records
            .write()
            .entry(node_id)
            .or_insert_with(|| Record::new(node_id));
    }

    /// 移除节点，同时移除对应的记录与本循环命中计数。
    pub fn remove_node(&self, node_id: MemoryId) -> Option<EmbeddedMemoryNote> {
        self.records.write().remove(&node_id);
        self.cycle_hits.write().remove(&node_id);
        self.memory_cluster
            .write(|cluster| cluster.remove_single_node(node_id))
    }

    /// 记忆簇句柄（克隆即共享同一份簇，加锁粒度由句柄的 `read_or_compute`/`write` 决定）。
    pub fn memory_cluster(&self) -> MemoryClusterHandle {
        self.memory_cluster.clone()
    }

    // 活跃记录

    /// 记录一次检索命中；节点尚无记录时按需创建。
    pub fn record_retrieval(&self, node_id: MemoryId) {
        // "查-改-插"整体持一次写锁：拆成两次取锁的话，并发的两次命中会各自判定为
        // "无记录" 并各自插入，后插入的那次把先前的计数覆盖掉。
        {
            let mut records = self.records.write();
            match records.get_mut(&node_id) {
                Some(record) => record.record_retrieval(),
                None => {
                    let mut record = Record::new(node_id);
                    record.record_retrieval();
                    records.insert(node_id, record);
                }
            }
        }
        *self.cycle_hits.write().entry(node_id).or_insert(0) += 1;
    }

    /// 追加一条用户反馈；节点尚无记录时按需创建，避免反馈被静默丢弃。
    pub fn add_feedback(&self, node_id: MemoryId, feedback: UserFeedback) {
        // 与 record_retrieval 同理：同一个复合操作只取一次写锁。
        let mut records = self.records.write();
        match records.get_mut(&node_id) {
            Some(record) => record.add_feedback(feedback),
            None => {
                let mut record = Record::new(node_id);
                record.add_feedback(feedback);
                records.insert(node_id, record);
            }
        }
    }

    /// 只读访问活跃记录。守卫不外泄（见文件头的锁纪律）。
    pub fn read_records<R>(&self, read: impl FnOnce(&HashMap<MemoryId, Record>) -> R) -> R {
        read(&self.records.read())
    }

    /// 可变访问活跃记录。守卫不外泄（见文件头的锁纪律）。
    pub fn write_records<R>(&self, write: impl FnOnce(&mut HashMap<MemoryId, Record>) -> R) -> R {
        write(&mut self.records.write())
    }

    /// 只读访问本工作循环的命中计数。守卫不外泄（见模块注释的"锁的纪律"）。
    pub fn read_cycle_hits<R>(&self, read: impl FnOnce(&HashMap<MemoryId, u32>) -> R) -> R {
        read(&self.cycle_hits.read())
    }
}
