use serde::{Deserialize, Serialize};

use crate::memory_note::atomic::AtomicDescription;

// 概念类型
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConceptType {
    Entity,
    Abstract,
}

// 语义记忆节点
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemMemory {
    pub content: String,
    pub aliases: Vec<String>,
    pub concept_type: ConceptType,
    pub description: AtomicDescription,
}

impl SemMemory {
    pub fn new(
        content: String,
        concept_type: ConceptType,
        description: impl Into<AtomicDescription>,
    ) -> Self {
        Self {
            content,
            aliases: Vec::new(),
            concept_type,
            description: description.into(),
        }
    }
}

impl Default for SemMemory {
    fn default() -> Self {
        Self {
            content: String::new(),
            aliases: Vec::new(),
            concept_type: ConceptType::Entity,
            description: AtomicDescription::default(),
        }
    }
}
