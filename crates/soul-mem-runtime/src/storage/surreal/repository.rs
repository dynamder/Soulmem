//! SurrealDB 仓储层：`MemoryRepository` 的 surrealdb 实现（单列文本 HNSW）。
//!
//! - 连接：嵌入式 SurrealKv（`connect`，生产）或 Mem（`connect_mem`，测试）。
//! - Schema：`include_str!("schema.surql")` 幂等初始化。
//! - 写：`split_embedded` → 事务内全量 CONTENT 替换 note 行 + 差分同步出边
//!   （只删 payload 里没有的旧边，其余就地覆盖；不能全删后按同 record id 写回，见 `write_one`）。
//!   不用 MERGE——深合并会残留外部标签 enum 的旧变体键（详见 `MemoryRepository::upsert_notes`）。
//! - 读：`memory_id` 过滤取回 NoteRow，`text_emb` 还原嵌入，`memory_link` 边合并链接。
//! - 召回：查询文本向量 → `text_emb` `<|k, EF|>` KNN → union 候选 → fetch_notes
//!   （精确重排留在调用方，DB 只做候选召回）。

use std::collections::{HashMap, HashSet};
use std::path::Path;

use async_trait::async_trait;
use serde_json::Value;

use soul_mem_core::memory_links::{LinkId, MemoryLink};
use soul_mem_core::memory_note::MemoryId;
use soul_mem_query::embedding::note::EmbeddedMemoryNote;
use soul_mem_query::embedding::query::note::MemoryRetrieveQueryEmbedding;
use surrealdb::Surreal;
use surrealdb::engine::local::{Db, Mem, SurrealKv};
use surrealdb::types::SurrealValue;

use super::super::{EntityKind, MemoryRepository, StorageError, StorageResult};
use super::mapper::note::{NoteRow, flatten_query_embedding};
use super::mapper::{MemoryIdCodec, record_str_to_memory_id, split_embedded};

/// SurrealDB 仓储实现。`db` 为嵌入式连接（SurrealKv / Mem）。
pub struct SurrealRepository {
    db: Surreal<Db>,
}

impl SurrealRepository {
    /// 连接嵌入式 SurrealKv（磁盘持久化，生产路径）。
    pub async fn connect(
        path: impl AsRef<Path>,
        character: impl AsRef<str>,
    ) -> Result<Self, surrealdb::Error> {
        let db = Surreal::new::<SurrealKv>(path.as_ref()).await?;
        db.use_ns("soulmem").use_db(character.as_ref()).await?;
        Ok(Self { db })
    }

    /// 连接嵌入式内存库（kv-mem，进程退出即失）。供集成测试与临时使用；
    /// 生产持久化请用 [`Self::connect`]。
    pub async fn connect_mem() -> Result<Self, surrealdb::Error> {
        let db = Surreal::new::<Mem>(()).await?;
        db.use_ns("soulmem").use_db("soulmem").await?;
        Ok(Self { db })
    }

    /// 幂等初始化 schema（`include_str!` 引入 `schema.surql`）。
    pub async fn init_schema(&self) -> StorageResult<()> {
        self.db.query(include_str!("schema.surql")).await?;
        Ok(())
    }

    /// 批量写：整个 batch 一个事务（原子性），事务内逐条 SDK `upsert().content()` 全量替换。
    ///
    /// 注：3.2.4 无可靠的批量 upsert 路径（探针实证：`UPSERT/UPDATE MERGE` 的数组 CONTENT 不被支持；
    /// `INSERT $batch ON DUPLICATE KEY UPDATE` 的 `$value` 引用会丢字段）。故用事务内循环。
    async fn upsert_batch(&self, mem_notes: Vec<EmbeddedMemoryNote>) -> StorageResult<()> {
        if mem_notes.is_empty() {
            return Ok(());
        }
        let txn = self.db.clone().begin().await?;
        let result: StorageResult<()> = async {
            for embedded in mem_notes {
                Self::write_one(&txn, embedded).await?;
            }
            Ok(())
        }
        .await;
        match result {
            Ok(()) => {
                txn.commit().await?;
                Ok(())
            }
            Err(e) => {
                txn.cancel().await?;
                Err(e)
            }
        }
    }

    /// 事务内写一条：note 行（SDK content 全量替换）+ 差分同步出边。
    ///
    /// 出边的语义仍是「payload 的 `note.links` 是该节点出边的完整真相源」；
    /// 变化只在实现：只删 payload 里没有的旧边，payload 内的边就地覆盖（原因见函数内注释）。
    async fn write_one(
        txn: &surrealdb::method::Transaction<Db>,
        embedded: EmbeddedMemoryNote,
    ) -> StorageResult<()> {
        let (row, link_rows) = split_embedded(embedded)?;
        let note_key = row.id.to_string();
        let note_rid = row.id.to_record_id();
        // NoteRow 派生 SurrealValue：into_value() 产出 SDK Value（datetime → Datetime）。
        // 全量 CONTENT 替换：None 槽位 → Value::None，旧列一并清空，保证与变体严格一致
        // （MERGE 深合并会残留旧变体键与旧槽位向量，见 `MemoryRepository::upsert_notes`）。
        let note_sur_value = row.into_value();
        let link_sdks: Vec<(String, surrealdb::types::Value)> = link_rows
            .iter()
            .map(|lr| (lr.id.to_string(), lr.clone().into_value()))
            .collect();

        txn.upsert::<Option<Value>>(("memory_note", note_key.as_str()))
            .content(note_sur_value)
            .await?;
        // 差分同步出边（按端点删边无 SDK 等价，手写 query）：
        // 只删「本次 payload 里没有的」旧边，payload 内的边走下面的 upsert 就地覆盖。
        // 语义不变：payload 的 links 仍是该 note 的完整边集（links 为空即表达「无出边」，
        // 差分删除后自然清空，非数据丢失）。
        //
        // 为什么不是「先按 `in` 全删、再把 payload 逐条 upsert 回来」：SurrealDB 3.2.4
        // 在同一事务内删除某记录、随后以**同一 record id** 重建时，提交后该记录不存在
        // 且不报错——实测 UPSERT 与 CREATE 同样丢，加不加 `link_id` 唯一索引同样丢，
        // 按记录 id 删也一样；只有「不删」「删后写不同 id」「删与写分属两个事务」三种
        // 对照形态正常。全删再写回于是让「同一条边被再次声明」直接消失：
        // fetch → 改 → upsert 这条文档明确支持的 read-modify-write 路径每写一次就
        // 丢一批边（回归测试见本文件 `upsert_rewrite_keeps_declared_links` 等）。
        // 差分删除避开该行为，同时保持单事务原子性，并保住 LinkId 身份与边自身
        // 累积的遗忘状态（重建 LinkId 会把 intensity/missing_degree 清零）。
        let keep: Vec<String> = link_sdks.iter().map(|(key, _)| key.clone()).collect();
        txn.query("DELETE memory_link WHERE `in` = $rid AND link_id NOT IN $keep")
            .bind(("rid", note_rid))
            .bind(("keep", keep))
            .await?;
        for (lr_key, lr_sdk) in &link_sdks {
            txn.upsert::<Option<Value>>(("memory_link", lr_key.as_str()))
                .content(lr_sdk.clone())
                .await?;
        }
        Ok(())
    }
}

/// 事务内取回 note 行（`memory_id IN` 过滤）。
async fn query_notes_tx(
    txn: &surrealdb::method::Transaction<Db>,
    mem_ids: &[MemoryId],
) -> StorageResult<Vec<NoteRow>> {
    if mem_ids.is_empty() {
        return Ok(Vec::new());
    }
    let id_strs: Vec<String> = mem_ids.iter().map(|id| id.to_string()).collect();
    let mut res = txn
        .query("SELECT * FROM memory_note WHERE memory_id IN $ids")
        .bind(("ids", id_strs))
        .await?;
    let raw: Vec<Value> = res.take(0)?;
    let rows = raw
        .into_iter()
        .map(serde_json::from_value::<NoteRow>)
        .collect::<Result<Vec<NoteRow>, serde_json::Error>>()?;
    Ok(rows)
}

/// 事务内取回指向 `mem_ids` 的出边（`in` = 这些节点），按 from 分组还原为 MemoryLink。
///
/// 手动解析行而非 `LinkRow` 反序列化：DB 返回的 record 值序列化为带反引号的字符串
/// （如 ``memory_note:`<uuid>``），`RecordId` 的 Deserialize 不接受字符串形状。
async fn query_out_links_tx(
    txn: &surrealdb::method::Transaction<Db>,
    mem_ids: &[MemoryId],
) -> StorageResult<HashMap<MemoryId, Vec<MemoryLink>>> {
    if mem_ids.is_empty() {
        return Ok(HashMap::new());
    }
    let id_strs: Vec<String> = mem_ids.iter().map(|id| id.to_string()).collect();
    let mut res = txn
        .query(
            "SELECT * FROM memory_link \
             WHERE `in` IN (SELECT VALUE id FROM memory_note WHERE memory_id IN $ids)",
        )
        .bind(("ids", id_strs))
        .await?;
    let raw: Vec<Value> = res.take(0)?;
    let mut by_from: HashMap<MemoryId, Vec<MemoryLink>> = HashMap::new();
    for v in raw {
        let from = record_str_to_memory_id(v.get("in").and_then(|x| x.as_str()).unwrap_or(""))?;
        let to = record_str_to_memory_id(v.get("out").and_then(|x| x.as_str()).unwrap_or(""))?;
        let link_type: soul_mem_core::memory_links::MemoryLinkType = serde_json::from_value(
            v.get("link_type").cloned().unwrap_or(Value::Null),
        )
        .map_err(|e| StorageError::Serialize {
            kind: EntityKind::Link,
            source: e,
        })?;
        let link = soul_mem_core::memory_links::MemoryLinkBuilder::new(from, to, link_type)
            .id(LinkId::from(
                uuid::Uuid::parse_str(v.get("link_id").and_then(|x| x.as_str()).unwrap_or(""))
                    .map_err(|_| StorageError::InvalidArgument("bad link_id".into()))?,
            ))
            .intensity(v.get("intensity").and_then(|x| x.as_f64()).unwrap_or(1.0))
            .missing_degree(
                v.get("missing_degree")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0) as f32,
            )
            .last_forget_time(
                serde_json::from_value(v.get("last_forget_time").cloned().unwrap_or(Value::Null))
                    .map_err(|e| StorageError::Serialize {
                    kind: EntityKind::Link,
                    source: e,
                })?,
            )
            .build();
        by_from.entry(link.from()).or_default().push(link);
    }
    Ok(by_from)
}

/// 事务内组装：note 行 + 出边 → `EmbeddedMemoryNote`（读事务的一致快照核心）。
async fn fetch_notes_tx(
    txn: &surrealdb::method::Transaction<Db>,
    mem_ids: &[MemoryId],
) -> StorageResult<Vec<EmbeddedMemoryNote>> {
    let rows = query_notes_tx(txn, mem_ids).await?;
    let links = query_out_links_tx(txn, mem_ids).await?;
    let mut by_id: HashMap<MemoryId, NoteRow> = rows.into_iter().map(|r| (r.id, r)).collect();

    let mut out = Vec::with_capacity(by_id.len());
    for id in mem_ids {
        if let Some(row) = by_id.remove(id) {
            let note_links = links.get(id).cloned().unwrap_or_default();
            out.push(row.into_embedded(note_links)?);
        }
    }
    Ok(out)
}

#[async_trait]
impl MemoryRepository for SurrealRepository {
    async fn upsert_notes(&self, mem_notes: Vec<EmbeddedMemoryNote>) -> StorageResult<()> {
        self.upsert_batch(mem_notes).await
    }

    async fn fetch_neighbors(
        &self,
        source_ids: &[MemoryId],
        depth: usize,
    ) -> StorageResult<Vec<EmbeddedMemoryNote>> {
        if source_ids.is_empty() {
            return Ok(Vec::new());
        }
        // 读事务：BFS 逐层 + 取回全部在一个事务内（一致快照）
        let txn = self.db.clone().begin().await?;
        let result: StorageResult<Vec<EmbeddedMemoryNote>> = async {
            let mut visited: HashSet<MemoryId> = source_ids.iter().copied().collect();
            let mut frontier: Vec<MemoryId> = source_ids.to_vec();

            for _ in 0..depth {
                if frontier.is_empty() {
                    break;
                }
                let id_strs: Vec<String> = frontier.iter().map(|id| id.to_string()).collect();
                let mut res = txn
                    .query(
                        "SELECT `in`, out FROM memory_link \
                         WHERE `in` IN (SELECT VALUE id FROM memory_note WHERE memory_id IN $ids) \
                            OR out IN (SELECT VALUE id FROM memory_note WHERE memory_id IN $ids)",
                    )
                    .bind(("ids", id_strs))
                    .await?;
                let edges: Vec<Value> = res.take(0)?;
                let mut next: Vec<MemoryId> = Vec::new();
                for e in edges {
                    for key in ["in", "out"] {
                        if let Some(mid) = e
                            .get(key)
                            .and_then(|x| x.as_str())
                            .and_then(|v| record_str_to_memory_id(v).ok())
                            && visited.insert(mid)
                        {
                            next.push(mid);
                        }
                    }
                }
                frontier = next;
            }

            let source_set: HashSet<MemoryId> = source_ids.iter().copied().collect();
            let mut neighbors: Vec<MemoryId> = visited.difference(&source_set).copied().collect();
            neighbors.sort();
            fetch_notes_tx(&txn, &neighbors).await
        }
        .await;
        txn.cancel().await?; // 读事务，丢弃
        result
    }

    async fn fetch_notes(&self, mem_ids: &[MemoryId]) -> StorageResult<Vec<EmbeddedMemoryNote>> {
        if mem_ids.is_empty() {
            return Ok(Vec::new());
        }
        let txn = self.db.clone().begin().await?;
        let result = fetch_notes_tx(&txn, mem_ids).await;
        txn.cancel().await?; // 读事务，丢弃
        result
    }

    async fn similarity_fetch(
        &self,
        queries: Vec<MemoryRetrieveQueryEmbedding>,
        candidate_k: usize,
    ) -> StorageResult<Vec<EmbeddedMemoryNote>> {
        // 读事务：全部槽位 KNN + 取回在一个事务内（一致快照）
        let txn = self.db.clone().begin().await?;
        let result: StorageResult<Vec<EmbeddedMemoryNote>> = async {
            let k = candidate_k.max(1) as i64; // 每槽位召回数（精确重排在调用方）
            let ef = k * 2;
            let mut candidates: Vec<MemoryId> = Vec::new();

            for query in queries {
                let slots = flatten_query_embedding(query)?;
                for (slot, vec) in slots {
                    if vec.is_zero() {
                        continue; // 零向量（如空 tag）不参与 KNN
                    }
                    let col = slot.column();
                    let sql =
                        format!("SELECT memory_id FROM memory_note WHERE {col} <|{k}, {ef}|> $q");
                    // EmbeddingVec 未实现 SurrealValue，into_inner 零拷贝取出 Vec<f32> 绑定
                    let q = vec.into_inner();
                    let mut res = txn.query(sql).bind(("q", q)).await?;
                    let hits: Vec<Value> = res.take(0)?;
                    for h in hits {
                        if let Some(uuid) = h
                            .get("memory_id")
                            .and_then(|x| x.as_str())
                            .and_then(|s| uuid::Uuid::parse_str(s).ok())
                        {
                            let mid = MemoryId::from(uuid);
                            if !candidates.contains(&mid) {
                                candidates.push(mid);
                            }
                        }
                    }
                }
            }

            fetch_notes_tx(&txn, &candidates).await
        }
        .await;
        txn.cancel().await?; // 读事务，丢弃
        result
    }

    async fn remove_notes(&self, mem_ids: &[MemoryId]) -> StorageResult<()> {
        if mem_ids.is_empty() {
            return Ok(());
        }
        // 写事务：删边 + 删 note 原子
        let txn = self.db.clone().begin().await?;
        let result: StorageResult<()> = async {
            let id_strs: Vec<String> = mem_ids.iter().map(|id| id.to_string()).collect();
            // 删边（按端点删无 SDK 等价，手写 query）；note 删除走 SDK delete
            txn.query(
                "DELETE memory_link WHERE `in` IN (SELECT VALUE id FROM memory_note WHERE memory_id IN $ids) \
                  OR out IN (SELECT VALUE id FROM memory_note WHERE memory_id IN $ids)",
            )
            .bind(("ids", id_strs))
            .await?;
            for id in mem_ids {
                txn.delete::<Option<Value>>(("memory_note", id.to_string().as_str()))
                    .await?;
            }
            Ok(())
        }
        .await;
        match result {
            Ok(()) => {
                txn.commit().await?;
                Ok(())
            }
            Err(e) => {
                txn.cancel().await?;
                Err(e)
            }
        }
    }

    async fn remove_links(&self, link_ids: &[LinkId]) -> StorageResult<()> {
        if link_ids.is_empty() {
            return Ok(());
        }
        // 写事务：批量删除原子
        let txn = self.db.clone().begin().await?;
        let result: StorageResult<()> = async {
            for id in link_ids {
                txn.delete::<Option<Value>>(("memory_link", id.to_string().as_str()))
                    .await?;
            }
            Ok(())
        }
        .await;
        match result {
            Ok(()) => {
                txn.commit().await?;
                Ok(())
            }
            Err(e) => {
                txn.cancel().await?;
                Err(e)
            }
        }
    }
}
