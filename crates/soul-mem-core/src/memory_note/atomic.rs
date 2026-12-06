//! 非结构化文本的唯一载体：文本 token + 实体引用 + 来源/模态。

use serde::{Deserialize, Serialize};

use crate::memory_note::MemoryId;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtomicDescription {
    pub elements: Vec<DescriptionElement>,
    pub source: Source,
    pub modality: Modality,
}

impl AtomicDescription {
    pub fn new(elements: Vec<DescriptionElement>, source: Source, modality: Modality) -> Self {
        Self {
            elements,
            source,
            modality,
        }
    }

    pub fn from_text(text: impl Into<String>) -> Self {
        Self {
            elements: vec![DescriptionElement::Text(text.into())],
            source: Source::Own,
            modality: Modality::Fact,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.elements.iter().all(|element| match element {
            DescriptionElement::Text(text) => text.trim().is_empty(),
            DescriptionElement::EntityRef(_) => false,
        })
    }

    /// 无实体解析器时的降级渲染：`EntityRef` 输出为 `[<memory-id>]`。
    pub fn render_plain(&self) -> String {
        self.render_with(|_| None)
    }

    pub fn render_with(&self, resolve: impl Fn(MemoryId) -> Option<String>) -> String {
        let mut out = String::new();
        for element in &self.elements {
            match element {
                DescriptionElement::Text(text) => out.push_str(text),
                DescriptionElement::EntityRef(id) => match resolve(*id) {
                    Some(name) => out.push_str(&name),
                    None => out.push_str(&format!("[{id}]")),
                },
            }
        }
        out
    }
}

impl From<String> for AtomicDescription {
    fn from(value: String) -> Self {
        Self::from_text(value)
    }
}

impl From<&str> for AtomicDescription {
    fn from(value: &str) -> Self {
        Self::from_text(value)
    }
}

impl Default for AtomicDescription {
    fn default() -> Self {
        Self {
            elements: Vec::new(),
            source: Source::Own,
            modality: Modality::Fact,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DescriptionElement {
    Text(String),
    /// 指向 Semantic 记忆节点。
    EntityRef(MemoryId),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    /// 自己经历或自己认定。`Self` 是 Rust 关键字，落库名为 `Own`。
    Own,
    Intimacy(MemoryId),
    ThirdParty(MemoryId),
    Unclear,
}

impl Default for Source {
    fn default() -> Self {
        Self::Own
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Modality {
    Fact,
    Inference,
    Belief,
}

impl Default for Modality {
    fn default() -> Self {
        Self::Fact
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_text_defaults_to_own_fact() {
        let description = AtomicDescription::from_text("傍晚在庭院里斟茶");
        assert_eq!(description.source, Source::Own);
        assert_eq!(description.modality, Modality::Fact);
        assert_eq!(description.render_plain(), "傍晚在庭院里斟茶");
    }

    #[test]
    fn render_plain_joins_text_and_entity_fallback() {
        let entity = MemoryId::new();
        let description = AtomicDescription::new(
            vec![
                DescriptionElement::Text("和".to_string()),
                DescriptionElement::EntityRef(entity),
                DescriptionElement::Text("在庭院里".to_string()),
            ],
            Source::Own,
            Modality::Fact,
        );
        assert_eq!(description.render_plain(), format!("和[{entity}]在庭院里"));
    }

    #[test]
    fn render_with_resolves_entity_names() {
        let entity = MemoryId::new();
        let description = AtomicDescription::new(
            vec![
                DescriptionElement::Text("和".to_string()),
                DescriptionElement::EntityRef(entity),
            ],
            Source::Intimacy(entity),
            Modality::Belief,
        );
        assert_eq!(
            description.render_with(|id| (id == entity).then(|| "蕾米莉亚".to_string())),
            "和蕾米莉亚"
        );
    }

    #[test]
    fn blank_text_counts_as_empty_but_an_entity_does_not() {
        let blank = AtomicDescription::from_text("   ");
        assert!(blank.is_empty());

        let with_entity = AtomicDescription::new(
            vec![DescriptionElement::EntityRef(MemoryId::new())],
            Source::Unclear,
            Modality::Inference,
        );
        assert!(!with_entity.is_empty());
    }
}
