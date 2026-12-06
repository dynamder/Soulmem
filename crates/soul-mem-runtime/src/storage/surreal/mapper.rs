//! SurrealDB 行类型与 soul-mem-core/soul-mem-query 类型之间的数据转换。
//!
//! 职责边界：
//! - 本模块只做**类型转换**（行 ↔ 核心类型），不做任何 SQL/仓储逻辑；
//! - `NoteRow`/`LinkRow` 是直接与 surrealdb SDK 交互的行类型；
//! - 向量部分只有一列 `text_emb`：输入是渲染后的 `AtomicDescription` 文本。

pub mod link;
pub mod note;

use soul_mem_core::memory_note::MemoryId;
use soul_mem_query::embedding::note::EmbeddedMemoryNote;
use surrealdb::types::{RecordId, RecordIdKey};

pub use link::LinkRow;
pub use note::NoteRow;

/// 向量槽位：当前只有整段文本一列。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmbeddingSlot {
    Text,
}

impl EmbeddingSlot {
    pub const ALL: [EmbeddingSlot; 1] = [EmbeddingSlot::Text];

    pub fn column(self) -> &'static str {
        match self {
            EmbeddingSlot::Text => "text_emb",
        }
    }
}

/// `MemoryId` → `memory_note:<uuid>` 记录 id 的转换 trait。
pub trait MemoryIdCodec {
    fn to_record_id(self) -> RecordId;
}

impl MemoryIdCodec for MemoryId {
    fn to_record_id(self) -> RecordId {
        RecordId::new("memory_note", self.to_string())
    }
}

pub trait RecordIdCodec {
    fn to_memory_id(&self) -> MapperResult<MemoryId>;
}

impl RecordIdCodec for RecordId {
    fn to_memory_id(&self) -> MapperResult<MemoryId> {
        if self.table.as_str() != "memory_note" {
            return Err(MapperError::InvalidRecordKey(format!("{self:?}")));
        }
        match &self.key {
            RecordIdKey::Uuid(u) => Ok(MemoryId::from(uuid::Uuid::from(*u))),
            RecordIdKey::String(s) => uuid::Uuid::parse_str(s)
                .map(MemoryId::from)
                .map_err(|_| MapperError::InvalidRecordKey(format!("{self:?}"))),
            _ => Err(MapperError::InvalidRecordKey(format!("{self:?}"))),
        }
    }
}

/// mapper 错误。仓储层将其映射进 [`super::StorageError`]。
#[derive(Debug, thiserror::Error)]
pub enum MapperError {
    #[error("cannot build MemoryNote: {0}")]
    NoteBuild(#[from] soul_mem_core::memory_note::MemoryNoteBuildError),

    #[error("embedding calculation failed: {0}")]
    EmbeddingCalc(#[from] soul_mem_query::embedding::EmbeddingCalcError),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("record id `{0}` is not a memory_note reference with a uuid key")]
    InvalidRecordKey(String),

    #[error("required field `{0}` missing on row")]
    MissingField(&'static str),
}

pub type MapperResult<T> = Result<T, MapperError>;

/// 解析 DB 返回的 record 字符串（``memory_note:`<uuid>` `` 或 `memory_note:<uuid>`）为 MemoryId。
pub fn record_str_to_memory_id(s: &str) -> MapperResult<MemoryId> {
    let key = s
        .strip_prefix("memory_note:")
        .ok_or_else(|| MapperError::InvalidRecordKey(s.to_string()))?;
    let key = key.trim_matches('`');
    uuid::Uuid::parse_str(key)
        .map(MemoryId::from)
        .map_err(|_| MapperError::InvalidRecordKey(s.to_string()))
}

/// 把一条已嵌入的记忆拆成「note 行 + 全部链接行」，供仓储层同一事务写入。
pub fn split_embedded(embedded: EmbeddedMemoryNote) -> MapperResult<(NoteRow, Vec<LinkRow>)> {
    let links = embedded.note().links().iter().map(LinkRow::from).collect();
    let row = NoteRow::from_embedded(embedded)?;
    Ok((row, links))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_column_is_stable() {
        assert_eq!(EmbeddingSlot::ALL.len(), 1);
        assert_eq!(EmbeddingSlot::Text.column(), "text_emb");
        assert!(include_str!("schema.surql").contains("DEFINE FIELD IF NOT EXISTS text_emb"));
        assert!(include_str!("schema.surql").contains("FIELDS text_emb HNSW"));
    }
}
