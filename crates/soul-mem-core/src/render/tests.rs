//! [`Render`] 契约测试：类型映射、内容取值规则、序列化形状。
//!
//! 单独成文件而非内联在 `render.rs` 里，是为了让契约断言（键集合、kind 拼写）
//! 与实现分开维护——改动实现时这些断言应当**仍然失败**，那正是它们的作用。

use chrono::{TimeZone, Utc};
use serde_json::json;

use super::{MemoryKind, Render, RenderedMemoryNote};
use crate::memory_note::atomic::AtomicDescription;
use crate::memory_note::episodic::{
    Episodic, Event, Granularity, Situation, Time, TimeId, TimeNode,
};
use crate::memory_note::proc_mem::{Action, ActionType, ProcMemory};
use crate::memory_note::sem_mem::{ConceptType, SemMemory};
use crate::memory_note::{MemoryId, MemoryNote, MemoryNoteBuilder, MemoryType};

fn note(mem_type: MemoryType) -> MemoryNote {
    MemoryNoteBuilder::new(mem_type)
        .build()
        .expect("test fixture: default timestamps satisfy builder invariants")
}

fn render_of(kind: MemoryKind) -> RenderedMemoryNote {
    RenderedMemoryNote {
        kind,
        score: 0.0,
        content: String::new(),
    }
}

fn event(description: &str) -> MemoryType {
    MemoryType::Episodic(Episodic::Event(Event::new(
        TimeId::from(MemoryId::new()),
        AtomicDescription::from_text(description),
    )))
}

fn situation(description: &str) -> MemoryType {
    MemoryType::Episodic(Episodic::Situation(Situation::new(
        AtomicDescription::from_text(description),
    )))
}

/// 语义记忆 → `Semantic`，内容取 `content`，`description` 非空时追加括号
#[test]
fn render_semantic_appends_description_when_present() {
    let with_desc = note(MemoryType::Semantic(SemMemory::new(
        "酒馆".to_string(),
        ConceptType::Entity,
        "人们喝酒聊天的地方",
    )));
    let rendered = with_desc.render(0.75);
    assert_eq!(rendered.kind, MemoryKind::Semantic);
    assert_eq!(rendered.content, "酒馆（人们喝酒聊天的地方）");
    assert_eq!(rendered.score, 0.75);

    let no_desc = note(MemoryType::Semantic(SemMemory::new(
        "酒馆".to_string(),
        ConceptType::Entity,
        "",
    )));
    assert_eq!(no_desc.render(0.75).content, "酒馆");
}

/// `description` 全为空白时视为空，不产出空括号
#[test]
fn render_semantic_treats_blank_description_as_empty() {
    let mem = note(MemoryType::Semantic(SemMemory::new(
        "酒馆".to_string(),
        ConceptType::Entity,
        "   ",
    )));

    assert_eq!(mem.render(0.1).content, "酒馆");
}

/// 事件 → `Event`，内容取描述
#[test]
fn render_event_uses_description() {
    let rendered = note(event("傍晚在庭院里斟茶")).render(0.4);
    assert_eq!(rendered.kind, MemoryKind::Event);
    assert_eq!(rendered.content, "傍晚在庭院里斟茶");
}

/// 情境 → `Situation`，内容取模式定义
#[test]
fn render_situation_uses_description() {
    let rendered = note(situation("在咖啡馆喝茶")).render(0.2);
    assert_eq!(rendered.kind, MemoryKind::Situation);
    assert_eq!(rendered.content, "在咖啡馆喝茶");
}

/// 时间节点 → `Time`，内容取时间标签
#[test]
fn render_time_uses_label() {
    let precise = note(MemoryType::Episodic(Episodic::Time(TimeNode::new(
        Time::PrecisePoint(
            Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0)
                .single()
                .expect("test fixture: fixed timestamp is unambiguous"),
        ),
        Granularity::Instant,
        None,
    ))));
    assert_eq!(precise.render(0.0).kind, MemoryKind::Time);
    assert_eq!(precise.render(0.0).content, "2024-01-01T00:00:00+00:00");

    let fuzzy = note(MemoryType::Episodic(Episodic::Time(TimeNode::new(
        Time::Fuzzy("很久以前".to_string()),
        Granularity::Era,
        None,
    ))));
    assert_eq!(fuzzy.render(0.0).content, "很久以前");
}

/// 流程 → `Procedure`，内容取动作
#[test]
fn render_procedure_uses_action_content() {
    let mem = note(MemoryType::Procedure(ProcMemory::new(Action::new(
        "speak softly".to_string(),
        ActionType::new_speak(),
    ))));
    let rendered = mem.render(0.6);
    assert_eq!(rendered.kind, MemoryKind::Procedure);
    assert_eq!(rendered.content, "speak softly");
}

/// kind 的 serde 名是协议字段
#[test]
fn memory_kind_serializes_snake_case() {
    assert_eq!(
        serde_json::to_value(MemoryKind::Semantic).unwrap(),
        json!("semantic")
    );
    assert_eq!(
        serde_json::to_value(MemoryKind::Event).unwrap(),
        json!("event")
    );
    assert_eq!(
        serde_json::to_value(MemoryKind::Situation).unwrap(),
        json!("situation")
    );
    assert_eq!(
        serde_json::to_value(MemoryKind::Procedure).unwrap(),
        json!("procedure")
    );
    assert_eq!(
        serde_json::to_value(MemoryKind::Time).unwrap(),
        json!("time")
    );
}

/// 渲染结果的键集合固定为 kind / score / content
#[test]
fn rendered_note_has_stable_shape() {
    let value = serde_json::to_value(render_of(MemoryKind::Event)).unwrap();
    assert_eq!(
        value,
        json!({
            "kind": "event",
            "score": 0.0,
            "content": ""
        })
    );
}

#[test]
fn label_is_chinese() {
    assert_eq!(render_of(MemoryKind::Semantic).label(), "语义");
    assert_eq!(render_of(MemoryKind::Event).label(), "事件");
    assert_eq!(render_of(MemoryKind::Situation).label(), "情境");
    assert_eq!(render_of(MemoryKind::Procedure).label(), "流程");
    assert_eq!(render_of(MemoryKind::Time).label(), "时间");
}
