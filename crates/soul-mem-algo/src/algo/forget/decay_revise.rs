use chrono::{DateTime, Utc};
use jieba_rs::Jieba;
use soul_mem_core::memory_links::MemoryLink;
use soul_mem_core::memory_note::{MemoryNote, MemoryType};
use soul_mem_llm::LlmEngine;
use soul_mem_runtime::cluster::memory_cluster::{GraphMemoryLink, MemoryCluster};

use super::decay_calculator::{DEFAULT_MAX_ACTIVATION_CAP, update_missing_degree_incremental};
use super::mask;

/// 基础半衰期（小时）
pub const DEFAULT_BASE_HALF_LIFE_HOURS: f32 = 24.0;
/// 活跃因子 —— 激活次数对半衰期的加成系数
pub const DEFAULT_ACTIVE_FACTOR: f32 = 0.1;
/// 缺失度低于此阈值时不执行任何遗忘操作
pub const MASK_THRESHOLD: f32 = 0.05;
/// 缺失度高于此阈值时触发 LLM 修订
pub const REVISE_THRESHOLD: f32 = 0.15;

/// 对单次惰性遗忘结果的描述
#[derive(Debug)]
pub enum ForgetAction {
    /// 无需遗忘（节点类型不支持或缺失度低于 MASK_THRESHOLD）
    NoAction,
    /// 仅执行遮罩（缺失度中等，LLM 未被调用）
    MaskOnly {
        missing_degree: f32,
        masked_count: usize,
        masked_text: String,
    },
    /// 遮罩 → LLM 推测修订 → 内容已更新
    Revised {
        old_summary: String,
        new_summary: String,
        masked_text: String,
    },
}

/// 对节点执行惰性遗忘。
///
/// 先在 `compute_and_update_missing_degree` 中刷新并存储缺失度（对所有节点生效），
/// 随后**仅**对 `Event` / `Situation` 和 `SemMemory` 触发遮罩 / LLM：
/// - 缺失度 < MASK_THRESHOLD → `NoAction`（无需操作）
/// - MASK_THRESHOLD ≤ 缺失度 < REVISE_THRESHOLD → 仅遮罩概要，不调 LLM
/// - 缺失度 ≥ REVISE_THRESHOLD → 遮罩概要 + 调用 LLM 推测重建
///
/// # 参数
/// - `node` — 可变的内存节点
/// - `current_time` — 当前时间
/// - `jieba` — Jieba 分词器实例
/// - `system_prompt` — 可选的自定义 LLM system prompt，`None` 使用默认值
/// - `engine` — 统一的 LLM 引擎；`None` 表示本次运行没有可用 LLM，
///   此时退化为仅遮罩（**全遮罩的确定性结果仍然保留**，见 `reconstruct_summary`）
pub async fn lazy_forget(
    node: &mut MemoryNote,
    current_time: DateTime<Utc>,
    jieba: &Jieba,
    system_prompt: Option<&str>,
    engine: Option<&LlmEngine>,
) -> ForgetAction {
    // 步骤〇：对所有节点刷新并存储当前缺失度
    let md = compute_and_update_missing_degree(node, current_time);

    // 仅 Event / Situation / SemMemory 触发遮罩 / LLM，其余节点仅更新缺失度
    if !matches!(
        node.mem_type(),
        MemoryType::Episodic(
            soul_mem_core::memory_note::episodic::Episodic::Event(_)
                | soul_mem_core::memory_note::episodic::Episodic::Situation(_)
        ) | MemoryType::Semantic(_)
    ) {
        return ForgetAction::NoAction;
    }

    if md < MASK_THRESHOLD {
        return ForgetAction::NoAction;
    }

    let old_summary = match node.mem_type() {
        MemoryType::Episodic(soul_mem_core::memory_note::episodic::Episodic::Event(event)) => {
            event.description.render_plain()
        }
        MemoryType::Episodic(soul_mem_core::memory_note::episodic::Episodic::Situation(
            situation,
        )) => situation.description.render_plain(),
        MemoryType::Semantic(s) => s.content.clone(),
        _ => return ForgetAction::NoAction,
    };

    // 步骤一：分词遮罩（独立模块 mask）
    let mask_result = mask::mask_text(&old_summary, md, jieba);

    if md < REVISE_THRESHOLD {
        set_summary(node, &mask_result.masked_text);
        return ForgetAction::MaskOnly {
            missing_degree: md,
            masked_count: mask_result.masked_count,
            masked_text: mask_result.masked_text,
        };
    }

    // 步骤二：LLM 补全（独立模块 llm_completion）
    let masked_text = mask_result.masked_text;
    match super::llm_completion::reconstruct_summary(&masked_text, system_prompt, engine).await {
        Ok(new_summary) => {
            set_summary(node, &new_summary);
            ForgetAction::Revised {
                old_summary,
                new_summary,
                masked_text,
            }
        }
        Err(error) => {
            // 降级而不是把失败当成功：节点上留下遮罩文本，原始文本已不可逆。
            // **必须留日志**——旧实现这里是 `Err(_)` 完全静默，出了问题无从查起。
            log::warn!(
                "记忆补全失败，降级为仅遮罩（kind={}, unavailable={}）: {}",
                error.kind().as_str(),
                error.is_unavailable(),
                error.message()
            );
            set_summary(node, &masked_text);
            ForgetAction::MaskOnly {
                missing_degree: md,
                masked_count: mask_result.masked_count,
                masked_text,
            }
        }
    }
}

fn set_summary(node: &mut MemoryNote, text: &str) {
    match node.mem_type_mut() {
        MemoryType::Episodic(soul_mem_core::memory_note::episodic::Episodic::Event(event)) => {
            event.description =
                soul_mem_core::memory_note::atomic::AtomicDescription::from_text(text)
        }
        MemoryType::Episodic(soul_mem_core::memory_note::episodic::Episodic::Situation(
            situation,
        )) => {
            situation.description =
                soul_mem_core::memory_note::atomic::AtomicDescription::from_text(text)
        }
        MemoryType::Semantic(s) => s.content = text.to_string(),
        _ => {}
    }
}

/// 计算并更新节点当前的遗忘缺失度，写入 `MemoryNote.missing_degree`。
///
/// 使用增量公式：基于上次存储的缺失度与时间差推算当前值，避免重复从头计算。
/// 适用于**所有**节点类型（SemMemory / Event / Situation / Procedure 等），
/// 仅负责记录缺失度，不触发任何遮罩或 LLM 机制。
///
/// 返回更新后的缺失度（0.0 ~ 1.0）。
pub fn compute_and_update_missing_degree(
    node: &mut MemoryNote,
    current_time: DateTime<Utc>,
) -> f32 {
    let md = update_missing_degree_incremental(
        node.missing_degree(),
        node.last_forget_time(),
        current_time,
        node.retrieval_count(),
        DEFAULT_BASE_HALF_LIFE_HOURS,
        DEFAULT_ACTIVE_FACTOR,
        DEFAULT_MAX_ACTIVATION_CAP,
    );
    node.set_missing_degree(md);
    node.set_last_forget_time(current_time);
    md
}

/// 只读计算节点当前遗忘缺失度，不写回节点。
///
/// 用于检索中对大量节点计算权重（读锁下安全，O(1)/节点）。
pub fn current_missing_degree(node: &MemoryNote, current_time: DateTime<Utc>) -> f32 {
    update_missing_degree_incremental(
        node.missing_degree(),
        node.last_forget_time(),
        current_time,
        node.retrieval_count(),
        DEFAULT_BASE_HALF_LIFE_HOURS,
        DEFAULT_ACTIVE_FACTOR,
        DEFAULT_MAX_ACTIVATION_CAP,
    )
}

/// 只读计算边当前遗忘缺失度，不写回边。
///
/// 边无激活次数（retrieval_count = 0），衰减公式与节点一致。
pub fn current_edge_missing_degree(link: &GraphMemoryLink, current_time: DateTime<Utc>) -> f32 {
    update_missing_degree_incremental(
        link.missing_degree(),
        link.last_forget_time(),
        current_time,
        0,
        DEFAULT_BASE_HALF_LIFE_HOURS,
        DEFAULT_ACTIVE_FACTOR,
        DEFAULT_MAX_ACTIVATION_CAP,
    )
}

/// 检索权重占位符：当前为 `(1 - missing_degree)`，后续可替换为更精细的权重模型。
pub fn weight_placeholder(missing_degree: f32) -> f64 {
    (1.0 - missing_degree.clamp(0.0, 1.0)) as f64
}

/// 衰减单条边（core 层 `MemoryLink`）：边自身独立增量衰减，与节点无关。
/// 返回衰减后的强度。
pub fn decay_edge(link: &mut MemoryLink, current_time: DateTime<Utc>) -> f64 {
    let md = update_missing_degree_incremental(
        link.missing_degree(),
        link.last_forget_time(),
        current_time,
        0,
        DEFAULT_BASE_HALF_LIFE_HOURS,
        DEFAULT_ACTIVE_FACTOR,
        DEFAULT_MAX_ACTIVATION_CAP,
    );
    link.set_missing_degree(md);
    link.set_last_forget_time(current_time);
    link.intensity * (1.0 - md as f64)
}

/// 衰减图中单条边（`GraphMemoryLink`）：边自身独立增量衰减，与节点无关。
/// 返回衰减后的强度。
pub fn decay_graph_edge(link: &mut GraphMemoryLink, current_time: DateTime<Utc>) -> f64 {
    let md = update_missing_degree_incremental(
        link.missing_degree(),
        link.last_forget_time(),
        current_time,
        0,
        DEFAULT_BASE_HALF_LIFE_HOURS,
        DEFAULT_ACTIVE_FACTOR,
        DEFAULT_MAX_ACTIVATION_CAP,
    );
    link.set_missing_degree(md);
    link.set_last_forget_time(current_time);
    link.intensity() * (1.0 - md as f64)
}

/// 计算并更新**所有**节点与边的遗忘缺失度，不触发任何遮罩 / LLM 操作。
///
/// 适用于检索前的批量刷新：对图中每个节点与边就地写入最新缺失度与计算时间。
pub fn compute_all_missing_degrees(cluster: &mut MemoryCluster, current_time: DateTime<Utc>) {
    let graph = cluster.graph_mut();
    let node_indices: Vec<_> = graph.node_indices().collect();
    let edge_indices: Vec<_> = graph.edge_indices().collect();

    for node_idx in node_indices {
        if let Some(embedded) = graph.node_weight_mut(node_idx) {
            let node = &mut embedded.note;
            let md = update_missing_degree_incremental(
                node.missing_degree(),
                node.last_forget_time(),
                current_time,
                node.retrieval_count(),
                DEFAULT_BASE_HALF_LIFE_HOURS,
                DEFAULT_ACTIVE_FACTOR,
                DEFAULT_MAX_ACTIVATION_CAP,
            );
            node.set_missing_degree(md);
            node.set_last_forget_time(current_time);
        }
    }

    for edge_idx in edge_indices {
        if let Some(link) = graph.edge_weight_mut(edge_idx) {
            let md = update_missing_degree_incremental(
                link.missing_degree(),
                link.last_forget_time(),
                current_time,
                0,
                DEFAULT_BASE_HALF_LIFE_HOURS,
                DEFAULT_ACTIVE_FACTOR,
                DEFAULT_MAX_ACTIVATION_CAP,
            );
            link.set_missing_degree(md);
            link.set_last_forget_time(current_time);
        }
    }
}

/// 获取节点的概要文本（narrative 或 content）
pub fn get_summary(node: &MemoryNote) -> Option<String> {
    match node.mem_type() {
        MemoryType::Episodic(soul_mem_core::memory_note::episodic::Episodic::Event(event)) => {
            Some(event.description.render_plain())
        }
        MemoryType::Episodic(soul_mem_core::memory_note::episodic::Episodic::Situation(
            situation,
        )) => Some(situation.description.render_plain()),
        MemoryType::Semantic(s) => Some(s.content.clone()),
        _ => None,
    }
}

pub use super::llm_completion::align_sem_fields;

// ========================================================================
// 测试 —— 第二部分：两种可遮罩节点完整流程；第三部分：三组遮罩；
//           第五部分：整体（按顺序执行第一、二、三部分）
// 需要环境变量 API_KEY / API_BASE / MODEL
// 运行: cargo test -p soul-mem-algo -- "part" --nocapture --ignored
// ========================================================================
