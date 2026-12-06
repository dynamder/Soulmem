//! 查询侧的单文本向量。
//!
//! 记忆侧只有一列 embedding，所以查询侧也只保留一条文本通道；`tag` 与
//! 结构化查询单元在 `MemoryRetrieveQuery::text()` 里拼成同一段文本。

use crate::embedding::{
    Embeddable, EmbeddingGenResult, EmbeddingModel, EmbeddingVec, blend_weights::BlendWeights,
};
use crate::query::retrieve::MemoryRetrieveQuery;

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryRetrieveQueryEmbedding {
    pub text: EmbeddingVec,
    /// embedding 在最终混合分中的权重，`1 - string_blend_alpha` 为字符串得分权重。
    pub string_blend_alpha: f32,
    pub blend_weights: BlendWeights,
}

impl MemoryRetrieveQueryEmbedding {
    pub fn new(text: EmbeddingVec) -> Self {
        let bw = BlendWeights::default();
        Self {
            text,
            string_blend_alpha: bw.string_blend_alpha,
            blend_weights: bw,
        }
    }

    pub fn text(&self) -> &EmbeddingVec {
        &self.text
    }

    pub fn with_weights(mut self, bw: BlendWeights) -> Self {
        let bw = bw.normalized();
        self.string_blend_alpha = bw.string_blend_alpha;
        self.blend_weights = bw;
        self
    }

    pub fn into_text(self) -> EmbeddingVec {
        self.text
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddedMemoryRetrieveQuery {
    pub embedding: MemoryRetrieveQueryEmbedding,
    pub query: MemoryRetrieveQuery,
}

impl Embeddable for MemoryRetrieveQuery {
    type EmbeddingGen = MemoryRetrieveQueryEmbedding;
    type EmbeddingFused = EmbeddedMemoryRetrieveQuery;

    fn embed(&self, model: &dyn EmbeddingModel) -> EmbeddingGenResult<Self::EmbeddingGen> {
        let text = self.text();
        let vector = if text.trim().is_empty() {
            EmbeddingVec::zero(model.dim())
        } else {
            model.infer_query_with_chunk(&text)?
        };
        Ok(MemoryRetrieveQueryEmbedding::new(vector))
    }

    fn embed_and_fuse(
        self,
        model: &dyn EmbeddingModel,
    ) -> EmbeddingGenResult<Self::EmbeddingFused> {
        let embedding = self.embed(model)?;
        Ok(EmbeddedMemoryRetrieveQuery {
            embedding,
            query: self,
        })
    }
}
