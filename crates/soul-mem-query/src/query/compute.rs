//! 评分核心：单列文本向量的余弦 + 字符串通道。
//!
//! 记忆侧只有一列 embedding，因此这里不再按语义/情境子字段分别打分；
//! 字符串通道也退化为整段文本的相似度。时间过滤属于检索前置层，不在这里实现。

use crate::embedding::{
    EmbeddingCalcError, EmbeddingCalcResult, note::EmbeddedMemoryNote,
    query::note::EmbeddedMemoryRetrieveQuery,
};
use crate::query::string_distance::compute_note_string_score;

use soul_mem_core::memory_note::MemoryId;

pub trait AnonymousQueryCompute {
    type Query;
    fn anonymous_compute(&self, query: &Self::Query) -> EmbeddingCalcResult<f32>;
}

pub trait QueryCompute: AnonymousQueryCompute {
    fn compute(&self, query: &Self::Query) -> EmbeddingCalcResult<QueryComputeResult>;
}

pub struct QueryComputeResult {
    pub id: MemoryId,
    pub score: f32,
}

impl QueryComputeResult {
    pub fn new(id: MemoryId, score: f32) -> Self {
        Self { id, score }
    }
}

fn cosine_or_zero(
    note: Option<&crate::embedding::EmbeddingVec>,
    query: &crate::embedding::EmbeddingVec,
) -> EmbeddingCalcResult<f32> {
    let Some(note) = note else {
        return Ok(0.0);
    };
    let score = note.cosine_similarity(query)?;
    if !score.is_finite() {
        return Err(EmbeddingCalcError::InvalidNumValue);
    }
    Ok(score.max(0.0))
}

impl AnonymousQueryCompute for EmbeddedMemoryNote {
    type Query = EmbeddedMemoryRetrieveQuery;

    fn anonymous_compute(&self, query: &Self::Query) -> EmbeddingCalcResult<f32> {
        self.compute_fused(query, query.embedding.string_blend_alpha)
    }
}

impl EmbeddedMemoryNote {
    /// 融合评分：embedding 余弦与字符串距离按 `string_blend_alpha` 混合。
    pub fn compute_fused(
        &self,
        query: &EmbeddedMemoryRetrieveQuery,
        string_blend_alpha: f32,
    ) -> EmbeddingCalcResult<f32> {
        let embedding_score = cosine_or_zero(self.embedding().text(), query.embedding.text())?;
        let string_score = compute_note_string_score(self.note(), &query.query);
        if string_score <= 0.0 {
            return Ok(embedding_score);
        }
        let blended =
            string_blend_alpha * embedding_score + (1.0 - string_blend_alpha) * string_score;
        Ok(embedding_score.max(blended))
    }
}

impl QueryCompute for EmbeddedMemoryNote {
    fn compute(&self, query: &Self::Query) -> EmbeddingCalcResult<QueryComputeResult> {
        let score = self.compute_fused(query, query.embedding.string_blend_alpha)?;
        Ok(QueryComputeResult::new(self.note().id(), score))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::EmbeddingVec;
    use crate::embedding::note::{MemoryEmbedding, render_for_embedding};
    use crate::embedding::query::note::MemoryRetrieveQueryEmbedding;
    use crate::query::retrieve::{MemoryRetrieveQuery, MemoryRetrieveQueryVariant};
    use soul_mem_core::memory_note::atomic::AtomicDescription;
    use soul_mem_core::memory_note::episodic::{
        Episodic, Event, Granularity, Time, TimeId, TimeNode,
    };
    use soul_mem_core::memory_note::{MemoryId, MemoryNoteBuilder, MemoryType};

    fn event(text: &str) -> MemoryType {
        MemoryType::Episodic(Episodic::Event(Event::new(
            TimeId::from(MemoryId::new()),
            AtomicDescription::from_text(text),
        )))
    }

    fn embedded(text: &str, vector: Vec<f32>) -> EmbeddedMemoryNote {
        let note = MemoryNoteBuilder::new(event(text)).build().unwrap();
        EmbeddedMemoryNote {
            note,
            embedding: MemoryEmbedding::new(Some(EmbeddingVec::new(vector))),
        }
    }

    fn query(vector: Vec<f32>) -> EmbeddedMemoryRetrieveQuery {
        let query = MemoryRetrieveQuery::new(vec![], MemoryRetrieveQueryVariant::Semantic(vec![]));
        EmbeddedMemoryRetrieveQuery {
            embedding: MemoryRetrieveQueryEmbedding::new(EmbeddingVec::new(vector)),
            query,
        }
    }

    #[test]
    fn identical_vectors_score_one() {
        let note = embedded("傍晚在庭院里斟茶", vec![1.0, 0.0]);
        assert!((note.compute(&query(vec![1.0, 0.0])).unwrap().score - 1.0).abs() < 1e-6);
    }

    #[test]
    fn orthogonal_vectors_score_zero() {
        let note = embedded("傍晚在庭院里斟茶", vec![1.0, 0.0]);
        assert_eq!(note.compute(&query(vec![0.0, 1.0])).unwrap().score, 0.0);
    }

    #[test]
    fn note_without_embedding_scores_zero() {
        let time = MemoryType::Episodic(Episodic::Time(TimeNode::new(
            Time::Fuzzy("很久以前".to_string()),
            Granularity::Era,
            None,
        )));
        let note = MemoryNoteBuilder::new(time).build().unwrap();
        let embedded = EmbeddedMemoryNote {
            note,
            embedding: MemoryEmbedding::new(None),
        };
        assert_eq!(embedded.compute(&query(vec![1.0, 0.0])).unwrap().score, 0.0);
    }

    #[test]
    fn negative_cosine_is_folded_to_zero() {
        let note = embedded("傍晚在庭院里斟茶", vec![1.0, 0.0]);
        assert_eq!(note.compute(&query(vec![-1.0, 0.0])).unwrap().score, 0.0);
    }

    #[test]
    fn render_for_embedding_is_the_single_source() {
        let note = MemoryNoteBuilder::new(event("傍晚在庭院里斟茶"))
            .build()
            .unwrap();
        assert_eq!(
            render_for_embedding(note.mem_type()).as_deref(),
            Some("傍晚在庭院里斟茶")
        );
    }
}
