//! `NoteRow`：`memory_note` 表的 SDK 交互行类型。
//!
//! 向量只有一列 `text_emb`，由 `render_for_embedding()` 的文本生成；`None` 表示
//! 该记忆没有可嵌入文本（当前只有 Time）。`mem_type` 以嵌套对象保存完整载荷。

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use soul_mem_core::memory_links::MemoryLink;
use soul_mem_core::memory_note::{MemoryId, MemoryNoteBuilder, MemoryType};
use soul_mem_query::embedding::EmbeddingVec;
use soul_mem_query::embedding::note::{EmbeddedMemoryNote, MemoryEmbedding};
use soul_mem_query::embedding::query::note::MemoryRetrieveQueryEmbedding;
use surrealdb::types::SurrealValue;

use super::{EmbeddingSlot, MapperError, MapperResult};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, SurrealValue)]
#[surreal(crate = "surrealdb::types")]
pub struct NoteRow {
    /// 记忆 id。序列化为 `memory_id` 字段，避免与 SurrealDB 记录自带的 `id` 字段冲突。
    #[serde(rename = "memory_id")]
    #[surreal(rename = "memory_id", wrap)]
    pub id: MemoryId,

    pub tags: Vec<String>,
    pub retrieval_count: usize,
    pub create_time: DateTime<Utc>,
    pub last_accessed_time: DateTime<Utc>,
    pub missing_degree: f32,
    pub last_forget_time: DateTime<Utc>,

    #[surreal(wrap)]
    pub mem_type: MemoryType,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[surreal(wrap)]
    pub text_emb: Option<EmbeddingVec>,
}

impl NoteRow {
    /// 写方向：从已嵌入记忆构建行（flatten）。`mem_links` 不在此列（独立 LinkRow 表）。
    pub fn from_embedded(embedded: EmbeddedMemoryNote) -> MapperResult<NoteRow> {
        let EmbeddedMemoryNote { note, embedding } = embedded;
        let MemoryEmbedding { text } = embedding;
        let id = note.id();
        let tags = note.tags().to_vec();
        let retrieval_count = note.retrieval_count();
        let create_time = note.creation_time();
        let last_accessed_time = note.last_accessed_time();
        let missing_degree = note.missing_degree();
        let last_forget_time = note.last_forget_time();
        let mem_type = note.into_mem_type();
        Ok(NoteRowBuilder::new(id, mem_type)
            .tags(tags)
            .retrieval_count(retrieval_count)
            .create_time(create_time)
            .last_accessed_time(last_accessed_time)
            .missing_degree(missing_degree)
            .last_forget_time(last_forget_time)
            .text_emb(text)
            .build())
    }

    /// 读方向：还原完整 `EmbeddedMemoryNote`。`links` 由仓储层从 `memory_link` 表取回后合并。
    pub fn into_embedded(self, links: Vec<MemoryLink>) -> MapperResult<EmbeddedMemoryNote> {
        let note = MemoryNoteBuilder::new(self.mem_type)
            .id(self.id)
            .tags(self.tags)
            .retrieval_count(self.retrieval_count)
            .create_time(self.create_time)
            .last_accessed_time(self.last_accessed_time)
            .mem_links(links)
            .missing_degree(self.missing_degree)
            .last_forget_time(self.last_forget_time)
            .build()?;
        let embedding = MemoryEmbedding::new(self.text_emb);
        Ok(EmbeddedMemoryNote { note, embedding })
    }
}

/// `NoteRow` 构建器：必填 id/类型，其余链式覆盖。
pub struct NoteRowBuilder {
    row: NoteRow,
}

impl NoteRowBuilder {
    pub fn new(id: MemoryId, mem_type: MemoryType) -> Self {
        let now = Utc::now();
        Self {
            row: NoteRow {
                id,
                tags: Vec::new(),
                retrieval_count: 0,
                create_time: now,
                last_accessed_time: now,
                missing_degree: 0.0,
                last_forget_time: now,
                mem_type,
                text_emb: None,
            },
        }
    }

    pub fn tags(mut self, tags: Vec<String>) -> Self {
        self.row.tags = tags;
        self
    }
    pub fn retrieval_count(mut self, v: usize) -> Self {
        self.row.retrieval_count = v;
        self
    }
    pub fn create_time(mut self, t: DateTime<Utc>) -> Self {
        self.row.create_time = t;
        self
    }
    pub fn last_accessed_time(mut self, t: DateTime<Utc>) -> Self {
        self.row.last_accessed_time = t;
        self
    }
    pub fn missing_degree(mut self, v: f32) -> Self {
        self.row.missing_degree = v;
        self
    }
    pub fn last_forget_time(mut self, t: DateTime<Utc>) -> Self {
        self.row.last_forget_time = t;
        self
    }
    pub fn text_emb(mut self, vec: Option<EmbeddingVec>) -> Self {
        self.row.text_emb = vec;
        self
    }
    pub fn build(self) -> NoteRow {
        self.row
    }
}

impl TryFrom<NoteRow> for EmbeddedMemoryNote {
    type Error = MapperError;

    fn try_from(row: NoteRow) -> MapperResult<Self> {
        row.into_embedded(Vec::new())
    }
}

/// 把查询侧嵌入展平为逐槽位 KNN 的 (槽位, 向量) 对。
pub(crate) fn flatten_query_embedding(
    query: MemoryRetrieveQueryEmbedding,
) -> MapperResult<Vec<(EmbeddingSlot, EmbeddingVec)>> {
    Ok(vec![(EmbeddingSlot::Text, query.into_text())])
}

#[cfg(test)]
mod tests {
    use super::*;
    use soul_mem_core::memory_note::MemoryType;
    use soul_mem_core::memory_note::atomic::AtomicDescription;
    use soul_mem_core::memory_note::episodic::{Episodic, Event, TimeId};

    fn event_note() -> soul_mem_core::memory_note::MemoryNote {
        let event = Event::new(
            TimeId::from(MemoryId::new()),
            AtomicDescription::from_text("傍晚在庭院里斟茶"),
        );
        MemoryNoteBuilder::new(MemoryType::Episodic(Episodic::Event(event)))
            .build()
            .expect("fixture")
    }

    #[test]
    fn note_row_roundtrip_keeps_text_embedding() {
        let note = event_note();
        let embedded = EmbeddedMemoryNote {
            note,
            embedding: MemoryEmbedding::new(Some(EmbeddingVec::new(vec![1.0, 2.0]))),
        };
        let row = NoteRow::from_embedded(embedded).expect("row");
        let back = row.into_embedded(Vec::new()).expect("back");
        assert_eq!(
            back.embedding().text().map(|v| v.shape()),
            Some(2),
            "text embedding must survive the row roundtrip"
        );
    }

    #[test]
    fn missing_text_embedding_roundtrips_as_none() {
        let note = event_note();
        let embedded = EmbeddedMemoryNote {
            note,
            embedding: MemoryEmbedding::new(None),
        };
        let row = NoteRow::from_embedded(embedded).expect("row");
        let back = row.into_embedded(Vec::new()).expect("back");
        assert!(back.embedding().text().is_none());
    }
}
