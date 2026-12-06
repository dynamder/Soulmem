//! 对外渲染契约：把记忆节点转成可跨进程/跨语言传递的形态。
//!
//! `RenderedMemoryNote` 的字段集合与序列化名是协议的一部分：
//! - `MemoryKind` 的 `snake_case` 名与 proto 枚举一一对应，改动即破坏兼容；
//! - `score` 由调用方传入并原样透传，本层不校验；
//! - `content` 为空串时由调用方决定是否丢弃，本层不丢。
//!
//! 时间节点不是记忆条目：它只在检索/时间解析内部使用，但 `Render` 仍需给出
//! 一个稳定表示，供调试与检查工具使用。

use serde::{Deserialize, Serialize};

use crate::memory_note::episodic::Episodic;
use crate::memory_note::{MemoryNote, MemoryType};

#[cfg(test)]
mod tests;

/// 对外类型判别字段。serde 名与 proto 枚举一一对应，改动即破坏兼容。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Semantic,
    Event,
    Situation,
    Procedure,
    Time,
}

impl MemoryKind {
    /// 展示/日志用的中文名，不是协议字段。
    pub fn label(&self) -> &'static str {
        match self {
            Self::Semantic => "语义",
            Self::Event => "事件",
            Self::Situation => "情境",
            Self::Procedure => "流程",
            Self::Time => "时间",
        }
    }
}

/// 单个记忆节点的对外表示。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderedMemoryNote {
    pub kind: MemoryKind,
    pub score: f64,
    pub content: String,
}

impl RenderedMemoryNote {
    pub fn label(&self) -> &'static str {
        self.kind.label()
    }
}

/// 把内部类型渲染为对外契约类型。
pub trait Render {
    type Output;

    fn render(&self, score: f64) -> Self::Output;
}

impl Render for MemoryNote {
    type Output = RenderedMemoryNote;

    fn render(&self, score: f64) -> Self::Output {
        let (kind, content) = match self.mem_type() {
            MemoryType::Semantic(sem) => {
                let description = sem.description.render_plain();
                let content = if description.trim().is_empty() {
                    sem.content.clone()
                } else {
                    format!("{}（{}）", sem.content, description)
                };
                (MemoryKind::Semantic, content)
            }
            MemoryType::Episodic(Episodic::Event(event)) => {
                (MemoryKind::Event, event.description.render_plain())
            }
            MemoryType::Episodic(Episodic::Situation(situation)) => {
                (MemoryKind::Situation, situation.description.render_plain())
            }
            MemoryType::Episodic(Episodic::Time(time)) => (MemoryKind::Time, time.label()),
            MemoryType::Procedure(proc) => (
                MemoryKind::Procedure,
                proc.get_action().get_content().to_string(),
            ),
        };

        RenderedMemoryNote {
            kind,
            score,
            content,
        }
    }
}
