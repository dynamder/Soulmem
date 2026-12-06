//! 巩固持久化：把本次巩固产生的新节点与新边、或工作记忆的当前快照写入长期存储。
//!
//! 长期存储里一个节点的 `links` 是它**完整出边集**（`upsert_notes` 会据此重建出边），
//! 因此任何新增边都必须先把源节点的既有出边一并带上再写回。这里从工作记忆取源节点的
//! 完整快照、把新边挂上去，整批一次事务写入；写入成功后才改动工作记忆，失败时工作
//! 记忆保持原样。

use std::collections::{HashMap, HashSet};

use soul_mem_core::memory_links::MemoryLink;
use soul_mem_core::memory_note::{MemoryId, MemoryNote};
use soul_mem_query::embedding::note::EmbeddedMemoryNote;
use soul_mem_query::embedding::{Embeddable, EmbeddingGenError, EmbeddingModel};
use soul_mem_runtime::storage::{MemoryRepository, StorageError};
use soul_mem_runtime::working_memory::WorkingMemory;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PersistError {
    #[error("embedding consolidated memory failed: {0}")]
    Embedding(#[from] EmbeddingGenError),
    #[error("writing consolidated memory to long-term storage failed: {0}")]
    Storage(#[from] StorageError),
}

/// 一次巩固持久化的结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PersistReport {
    /// 本次写入长期存储的节点数。
    pub notes_written: usize,
    /// 新加入工作记忆的节点数。
    pub new_notes: usize,
    /// 成功挂到源节点上的新边数。
    pub links_attached: usize,
    /// 因端点不存在而被丢弃的边数。
    pub links_dropped: usize,
}

/// 把本次巩固的新节点与新边写入长期存储，并同步进工作记忆。
///
/// - `new_notes` 由 [`super::generate`] 从摘要拆出，尚无嵌入；本函数负责嵌入。
/// - `links` 由 [`super::link`] 生成，两端必须属于工作记忆或 `new_notes`；
///   端点未知的边会被丢弃并记一条日志。
/// - 新边挂到源节点后，源节点的全部既有出边会随快照一起写回，不会被覆盖丢失。
///
/// 写入成功后新节点才进入工作记忆；嵌入或存储失败时工作记忆不变。
pub async fn persist_consolidation(
    repo: &dyn MemoryRepository,
    working_mem: &WorkingMemory,
    model: &dyn EmbeddingModel,
    new_notes: Vec<MemoryNote>,
    links: Vec<MemoryLink>,
) -> Result<PersistReport, PersistError> {
    let new_ids: HashSet<MemoryId> = new_notes.iter().map(MemoryNote::id).collect();
    let known = working_mem.memory_cluster().read_or_compute(|cluster| {
        cluster
            .graph()
            .node_weights()
            .map(|note| note.note().id())
            .collect::<HashSet<_>>()
    });

    let mut links_dropped = 0;
    let links: Vec<MemoryLink> = links
        .into_iter()
        .filter(|link| {
            let known_endpoint = |id: MemoryId| known.contains(&id) || new_ids.contains(&id);
            let valid = known_endpoint(link.from()) && known_endpoint(link.to());
            if !valid {
                links_dropped += 1;
                log::warn!(
                    "巩固持久化丢弃端点未知的边 {} -> {}",
                    link.from(),
                    link.to()
                );
            }
            valid
        })
        .collect();

    let source_ids: HashSet<MemoryId> = links
        .iter()
        .map(|link| link.from())
        .filter(|id| !new_ids.contains(id))
        .collect();

    let mut embedded_new: Vec<EmbeddedMemoryNote> = Vec::with_capacity(new_notes.len());
    for note in new_notes {
        embedded_new.push(note.embed_and_fuse(model)?);
    }

    let mut existing_sources = working_mem.memory_cluster().read_or_compute(|cluster| {
        source_ids
            .iter()
            .filter_map(|id| cluster.get_node(*id).cloned().map(|note| (*id, note)))
            .collect::<HashMap<_, _>>()
    });

    let mut attached: HashMap<MemoryId, Vec<MemoryLink>> = HashMap::new();
    let mut links_attached = 0;
    for link in links {
        let source = if new_ids.contains(&link.from()) {
            embedded_new
                .iter_mut()
                .find(|note| note.note().id() == link.from())
        } else {
            existing_sources.get_mut(&link.from())
        };
        let Some(source) = source else {
            links_dropped += 1;
            log::warn!(
                "巩固持久化丢弃源节点已不在工作记忆中的边 {} -> {}",
                link.from(),
                link.to()
            );
            continue;
        };
        if attach_link(source, &link) {
            links_attached += 1;
            attached.entry(link.from()).or_default().push(link);
        }
    }

    let existing_sources: Vec<EmbeddedMemoryNote> = existing_sources
        .into_iter()
        .filter(|(id, _)| attached.contains_key(id))
        .map(|(_, note)| note)
        .collect();
    let notes_written = embedded_new.len() + existing_sources.len();
    if notes_written > 0 {
        let batch = embedded_new
            .iter()
            .cloned()
            .chain(existing_sources)
            .collect();
        repo.upsert_notes(batch).await?;
    }

    for note in embedded_new {
        working_mem.add_node(note);
    }

    if !attached.is_empty() {
        let cluster = working_mem.memory_cluster();
        cluster.write(|cluster| {
            for (from, links) in &attached {
                {
                    let Some(source) = cluster.get_node_mut(*from) else {
                        continue;
                    };
                    for link in links {
                        if !source
                            .note()
                            .links()
                            .iter()
                            .any(|edge| edge.id() == link.id())
                        {
                            source.note.links_mut().push(link.clone());
                        }
                    }
                }
                cluster.refresh_node(from);
            }
        });
    }

    Ok(PersistReport {
        notes_written,
        new_notes: new_ids.len(),
        links_attached,
        links_dropped,
    })
}

/// 把当前工作记忆的全部节点写回长期存储（定时快照或优雅退出时使用）。
///
/// 节点已带嵌入，这里不再调用嵌入模型；空工作记忆不产生写事务。
pub async fn persist_working_memory(
    repo: &dyn MemoryRepository,
    working_mem: &WorkingMemory,
) -> Result<PersistReport, PersistError> {
    let notes: Vec<EmbeddedMemoryNote> = working_mem
        .memory_cluster()
        .read_or_compute(|cluster| cluster.graph().node_weights().cloned().collect());
    let notes_written = notes.len();
    if notes_written > 0 {
        repo.upsert_notes(notes).await?;
    }
    Ok(PersistReport {
        notes_written,
        ..PersistReport::default()
    })
}

fn attach_link(note: &mut EmbeddedMemoryNote, link: &MemoryLink) -> bool {
    if note
        .note()
        .links()
        .iter()
        .any(|edge| edge.id() == link.id())
    {
        return false;
    }
    note.note.links_mut().push(link.clone());
    true
}
