//! 单一文本向量的记忆侧实现。
//!
//! 所有记忆类型共用一列 embedding：输入是 `render_for_embedding()` 的文本。
//! 标签不进入 embedding（标签走 BM25 / 过滤），时间节点没有 embedding。

use serde::{Deserialize, Serialize};

use crate::embedding::{Embeddable, EmbeddingGenResult, EmbeddingModel, EmbeddingVec};
use soul_mem_core::memory_note::episodic::Episodic;
use soul_mem_core::memory_note::{MemoryNote, MemoryType};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEmbedding {
    /// `None` = 该记忆没有可嵌入文本（当前只有 Time）。
    pub text: Option<EmbeddingVec>,
}

impl MemoryEmbedding {
    pub fn new(text: Option<EmbeddingVec>) -> Self {
        Self { text }
    }

    pub fn text(&self) -> Option<&EmbeddingVec> {
        self.text.as_ref()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_none()
    }
}

/// 记忆侧的 embedding 输入。语义记忆把概念名/别名与描述拼在一起；
/// 事件与情境只取描述；流程取动作文本；时间不嵌入。
pub fn render_for_embedding(mem_type: &MemoryType) -> Option<String> {
    let text = match mem_type {
        MemoryType::Semantic(sem) => {
            let description = sem.description.render_plain();
            let mut parts: Vec<&str> = vec![sem.content.as_str()];
            parts.extend(sem.aliases.iter().map(String::as_str));
            if !description.trim().is_empty() {
                parts.push(description.as_str());
            }
            parts
                .into_iter()
                .filter(|part| !part.trim().is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        }
        MemoryType::Episodic(Episodic::Event(event)) => event.description.render_plain(),
        MemoryType::Episodic(Episodic::Situation(situation)) => {
            situation.description.render_plain()
        }
        MemoryType::Episodic(Episodic::Time(_)) => return None,
        MemoryType::Procedure(proc) => proc.get_action().get_content().to_string(),
    };
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

impl Embeddable for MemoryType {
    type EmbeddingGen = MemoryEmbedding;
    type EmbeddingFused = EmbeddedMemoryType;

    fn embed(&self, model: &dyn EmbeddingModel) -> EmbeddingGenResult<Self::EmbeddingGen> {
        let text = match render_for_embedding(self) {
            Some(text) => Some(model.infer_with_chunk(&text)?),
            None => None,
        };
        Ok(MemoryEmbedding::new(text))
    }

    fn embed_and_fuse(
        self,
        model: &dyn EmbeddingModel,
    ) -> EmbeddingGenResult<Self::EmbeddingFused> {
        Ok(EmbeddedMemoryType {
            embedding: self.embed(model)?,
            mem_type: self,
        })
    }
}

pub struct EmbeddedMemoryType {
    pub embedding: MemoryEmbedding,
    pub mem_type: MemoryType,
}

impl EmbeddedMemoryType {
    pub fn new(mem_type: MemoryType, embedding: MemoryEmbedding) -> Self {
        Self {
            mem_type,
            embedding,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedMemoryNote {
    pub embedding: MemoryEmbedding,
    pub note: MemoryNote,
}

impl EmbeddedMemoryNote {
    pub fn note(&self) -> &MemoryNote {
        &self.note
    }
    pub fn embedding(&self) -> &MemoryEmbedding {
        &self.embedding
    }
    pub fn into_tuple(self) -> (MemoryNote, MemoryEmbedding) {
        (self.note, self.embedding)
    }
}

impl Embeddable for MemoryNote {
    type EmbeddingGen = MemoryEmbedding;
    type EmbeddingFused = EmbeddedMemoryNote;

    fn embed(&self, model: &dyn EmbeddingModel) -> EmbeddingGenResult<Self::EmbeddingGen> {
        self.mem_type().embed(model)
    }

    fn embed_and_fuse(
        self,
        model: &dyn EmbeddingModel,
    ) -> EmbeddingGenResult<Self::EmbeddingFused> {
        let embedding = self.mem_type().embed(model)?;
        Ok(EmbeddedMemoryNote {
            note: self,
            embedding,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::{EmbeddingGenResult, EmbeddingVec};
    use soul_mem_core::memory_note::atomic::AtomicDescription;
    use soul_mem_core::memory_note::episodic::{
        Episodic, Event, Granularity, Situation, Time, TimeId, TimeNode,
    };
    use soul_mem_core::memory_note::proc_mem::{Action, ActionType, ProcMemory};
    use soul_mem_core::memory_note::sem_mem::{ConceptType, SemMemory};
    use soul_mem_core::memory_note::{MemoryId, MemoryNoteBuilder, MemoryType};

    struct FakeModel;

    impl FakeModel {
        fn vec(&self, input: &str) -> EmbeddingVec {
            let len = input.chars().count() as f32;
            EmbeddingVec::new(vec![1.0, len, (len % 3.0) + 1.0, 0.5])
        }
    }

    impl EmbeddingModel for FakeModel {
        fn infer_batch(&self, input: &[&str]) -> EmbeddingGenResult<Vec<EmbeddingVec>> {
            Ok(input.iter().map(|s| self.vec(s)).collect())
        }
        fn infer_with_chunk(&self, input: &str) -> EmbeddingGenResult<EmbeddingVec> {
            Ok(self.vec(input))
        }
        fn infer_and_fuse(&self, input: &[&str]) -> EmbeddingGenResult<EmbeddingVec> {
            let vecs = self.infer_batch(input)?;
            Ok(vecs
                .first()
                .cloned()
                .unwrap_or_else(|| EmbeddingVec::zero(4)))
        }
        fn max_input_token(&self) -> usize {
            512
        }
        fn dim(&self) -> usize {
            4
        }
    }

    fn event(text: &str) -> MemoryType {
        MemoryType::Episodic(Episodic::Event(Event::new(
            TimeId::from(MemoryId::new()),
            AtomicDescription::from_text(text),
        )))
    }

    #[test]
    fn semantic_text_includes_content_aliases_and_description() {
        let mut sem = SemMemory::new("咖啡馆".to_string(), ConceptType::Abstract, "街角那家");
        sem.aliases.push("咖啡厅".to_string());
        let text = render_for_embedding(&MemoryType::Semantic(sem)).expect("text");
        assert!(text.contains("咖啡馆"));
        assert!(text.contains("咖啡厅"));
        assert!(text.contains("街角那家"));
    }

    #[test]
    fn event_and_situation_use_description() {
        assert_eq!(
            render_for_embedding(&event("傍晚在庭院里斟茶")).as_deref(),
            Some("傍晚在庭院里斟茶")
        );
        let situation = MemoryType::Episodic(Episodic::Situation(Situation::new(
            AtomicDescription::from_text("在咖啡馆喝茶"),
        )));
        assert_eq!(
            render_for_embedding(&situation).as_deref(),
            Some("在咖啡馆喝茶")
        );
    }

    #[test]
    fn procedure_uses_action_content() {
        let proc = ProcMemory::new(Action::new(
            "speak softly".to_string(),
            ActionType::new_speak(),
        ));
        assert_eq!(
            render_for_embedding(&MemoryType::Procedure(proc)).as_deref(),
            Some("speak softly")
        );
    }

    #[test]
    fn time_has_no_embedding() {
        let time = MemoryType::Episodic(Episodic::Time(TimeNode::new(
            Time::Fuzzy("很久以前".to_string()),
            Granularity::Era,
            None,
        )));
        assert!(render_for_embedding(&time).is_none());
        let note = MemoryNoteBuilder::new(time).build().unwrap();
        assert!(note.embed(&FakeModel).unwrap().text().is_none());
    }

    #[test]
    fn empty_description_has_no_embedding() {
        let note = MemoryNoteBuilder::new(event("   ")).build().unwrap();
        assert!(note.embed(&FakeModel).unwrap().text().is_none());
    }

    #[test]
    fn event_embedding_is_single_text_vector() {
        let note = MemoryNoteBuilder::new(event("傍晚在庭院里斟茶"))
            .build()
            .unwrap();
        let embedded = note.embed(&FakeModel).unwrap();
        assert_eq!(embedded.text().map(|v| v.shape()), Some(4));
    }
}
