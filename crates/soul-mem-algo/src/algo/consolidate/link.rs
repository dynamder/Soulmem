//! 巩固连边：把本轮的活跃节点与新生成的记忆节点一起交给 LLM，拿回一组新边。
//!
//! 输入是 [`ActiveNode`]（只有 id，内容按 id 从工作记忆的记忆簇取回）与刚由
//! [`super::generate`] 产出的新节点。两者拼成一份节点清单，经统一的
//! [`soul_mem_llm::LlmEngine`] 发出，提示词见 `generate_link_prompt.in`。
//! 清单里新节点带 `[NEW]` 标记，提示词要求它们**必须**与旧节点连边。

use std::collections::HashSet;

use serde::Deserialize;
use soul_mem_core::memory_links::{MemoryLink, MemoryLinkBuilder, MemoryLinkType};
use soul_mem_core::memory_note::episodic::Episodic;
use soul_mem_core::memory_note::proc_mem::ActionType;
use soul_mem_core::memory_note::{MemoryId, MemoryNote, MemoryType};
use soul_mem_llm::{LlmEngine, LlmError, Task};
use soul_mem_runtime::working_memory::WorkingMemory;

use super::select::ActiveNode;

pub const DEFAULT_LINK_SYSTEM_PROMPT: &str = include_str!("generate_link_prompt.in");

/// 单轮最多接受多少条新边。
const MAX_LINKS: usize = 32;

/// LLM 返回的单条边。
#[derive(Debug, Deserialize)]
struct Edge {
    from: MemoryId,
    to: MemoryId,
    link_type: MemoryLinkType,
    /// 省略时按 [`MemoryLinkBuilder`] 的默认值（`1.0`）处理。
    #[serde(default)]
    intensity: Option<f64>,
}

/// 让 LLM 为这批节点生成连接边。
///
/// `active` 是 [`super::select`] 择出的本轮活跃节点，`new_nodes` 是
/// [`super::generate`] 从摘要新生成的节点。`active` 中无法在记忆簇里解析到内容的
/// id 会被跳过（陈旧或非法 id），不会打断整轮。
///
/// 引用不存在节点、以及自环的边会被丢弃；结果按 LLM 给出的顺序截断到
/// [`MAX_LINKS`] 条。
pub async fn generate_links(
    working_mem: &WorkingMemory,
    active: &[ActiveNode],
    new_nodes: &[MemoryNote],
    engine: &LlmEngine,
) -> Result<Vec<MemoryLink>, LlmError> {
    // 拼清单与收集合法 id 都在这一次读锁内完成——锁不跨 await 持有。
    let (user, known) = working_mem.memory_cluster().read_or_compute(|cluster| {
        let mut user = String::from("Memory nodes:\n");
        let mut known = HashSet::new();
        for node in active {
            if let Some(embedded) = cluster.get_node(node.id) {
                let note = embedded.note();
                user.push_str(&node_line(note, false));
                user.push('\n');
                known.insert(note.id());
            }
        }
        for note in new_nodes {
            user.push_str(&node_line(note, true));
            user.push('\n');
            known.insert(note.id());
        }
        (user, known)
    });

    let completion = engine
        .complete(Task::system_user(DEFAULT_LINK_SYSTEM_PROMPT, user))
        .await?;
    let edges: Vec<Edge> = soul_mem_llm::json::parse_json_array(&completion.text)?;

    let links = edges
        .into_iter()
        .filter(|edge| {
            edge.from != edge.to && known.contains(&edge.from) && known.contains(&edge.to)
        })
        .take(MAX_LINKS)
        .map(|edge| {
            let builder = MemoryLinkBuilder::new(edge.from, edge.to, edge.link_type);
            match edge.intensity {
                Some(intensity) => builder.intensity(intensity).build(),
                None => builder.build(),
            }
        })
        .collect();
    Ok(links)
}

/// 提示词里的一行节点：`- <id> [<kind>] [NEW] <摘要> [tags=...]`。
///
/// 非新节点不出现 `[NEW]`。
fn node_line(note: &MemoryNote, is_new: bool) -> String {
    let new_mark = if is_new { "[NEW] " } else { "" };
    let tags = if note.tags().is_empty() {
        String::new()
    } else {
        format!(" tags={}", note.tags().join("/"))
    };
    format!(
        "- {} [{}] {}{}{}",
        note.id(),
        kind_of(note),
        new_mark,
        describe(note),
        tags
    )
}

/// 节点类型标签。与 `generate_link_prompt.in` 的措辞一一对应，改动时同步。
fn kind_of(note: &MemoryNote) -> &'static str {
    match note.mem_type() {
        MemoryType::Semantic(_) => "semantic",
        MemoryType::Episodic(Episodic::Event(_)) => "event",
        MemoryType::Episodic(Episodic::Situation(_)) => "situation",
        MemoryType::Episodic(Episodic::Time(_)) => "time",
        MemoryType::Procedure(_) => "procedure",
    }
}

/// 把节点压成喂给 LLM 的最小充分摘要。
fn describe(note: &MemoryNote) -> String {
    match note.mem_type() {
        MemoryType::Semantic(sem) => join(&[sem.content.clone(), sem.description.render_plain()]),
        MemoryType::Episodic(Episodic::Event(event)) => event.description.render_plain(),
        MemoryType::Episodic(Episodic::Situation(situation)) => {
            situation.description.render_plain()
        }
        MemoryType::Episodic(Episodic::Time(time)) => time.label(),
        MemoryType::Procedure(procedure) => {
            let action = procedure.get_action();
            let action_kind = match action.get_action_type() {
                ActionType::Speak => "speak",
                ActionType::Skill(_) => "skill",
                ActionType::Think => "think",
            };
            format!("{} [{action_kind}]", action.get_content())
        }
    }
}

/// 用 ` | ` 连接非空片段，丢掉纯空白项。
fn join(parts: &[String]) -> String {
    parts
        .iter()
        .filter(|part| !part.trim().is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" | ")
}
