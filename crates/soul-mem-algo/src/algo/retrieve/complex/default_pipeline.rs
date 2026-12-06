use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;

use crate::algo::retrieve::{
    RetrRequest, RetrStrategy,
    bayes_action::ActionTypeSlots,
    complex::{AssociateWithActionConfig, RetrAssociateWithAction},
    short_only::{RetrShortOnly, ShortOnlyConfig},
    similarity::{RetrSimilarity, SimilarityConfig},
};
use soul_mem_core::memory_note::MemoryId;
use soul_mem_query::embedding::query::note::EmbeddedMemoryRetrieveQuery;
use soul_mem_runtime::working_memory::{WorkingMemory, sliding_window::Information};

#[derive(Debug, Clone, Deserialize)]
pub struct DefaultPipelineConfig {
    pub short_mem_with_history: ShortOnlyConfig,
    pub similarity: SimilarityConfig,
    pub assoc_with_action: AssociateWithActionConfig,
}

impl DefaultPipelineConfig {
    pub fn into_request(
        self,
        working_memory: Arc<WorkingMemory>,
        query: EmbeddedMemoryRetrieveQuery,
        priority: u32,
    ) -> DefaultPipelineRequest {
        DefaultPipelineRequest {
            working_mem: working_memory,
            query,
            priority,
            pipeline_config: self,
        }
    }
}

pub struct RetrDefaultPipeline;

/// 默认pipeline返回的记忆note数量上限
const MAX_PIPELINE_NOTES: usize = 10;

/// 将相似性种子与PPR关联结果按MemoryId合并去重（同id取更高分），
/// 按分数降序后截断到 MAX_PIPELINE_NOTES。
/// 两种来源的分数均处于 [0,1] 量纲，可直接比较。
#[hotpath::measure]
fn merge_note_scores(
    similarity: Vec<(MemoryId, f32)>,
    association: Vec<(MemoryId, f64)>,
) -> Vec<(MemoryId, f64)> {
    let mut score_map: HashMap<MemoryId, f64> = HashMap::new();
    for (id, score) in similarity {
        let score = score as f64;
        score_map
            .entry(id)
            .and_modify(|s| *s = s.max(score))
            .or_insert(score);
    }
    for (id, score) in association {
        score_map
            .entry(id)
            .and_modify(|s| *s = s.max(score))
            .or_insert(score);
    }
    let mut merged: Vec<(MemoryId, f64)> = score_map.into_iter().collect();
    merged.sort_by(|a, b| b.1.total_cmp(&a.1));
    merged.truncate(MAX_PIPELINE_NOTES);
    merged
}

pub struct DefaultPipelineRequest {
    working_mem: Arc<WorkingMemory>,
    pipeline_config: DefaultPipelineConfig,
    query: EmbeddedMemoryRetrieveQuery,
    priority: u32,
}

pub struct DefaultPipelineResult {
    pub association: Vec<(MemoryId, f64)>,
    /// 动作推理结果：按 `ActionType` 每类至多一个（Speak / Think 席位；
    /// Skill 为占位席位，当前不产出）。
    pub action: ActionTypeSlots,
    pub short_history: Arc<[Information]>,
    pub short_mem: Arc<str>,
    pub priority: u32,
}

impl RetrRequest for DefaultPipelineRequest {}

impl RetrStrategy for RetrDefaultPipeline {
    type Request = DefaultPipelineRequest;
    type Return<'a> = DefaultPipelineResult;
    #[hotpath::measure]
    fn retrieve(&self, request: Self::Request) -> Self::Return<'_> {
        //短期记忆：滑动窗口和摘要
        let short_mem_request = request
            .pipeline_config
            .short_mem_with_history
            .into_request(Arc::clone(&request.working_mem));
        let short_mem_res = RetrShortOnly {}.retrieve(short_mem_request);

        //向量相似性搜索，提取ppr源节点
        let similarity_request = request
            .pipeline_config
            .similarity
            .into_request(Arc::clone(&request.working_mem), request.query);
        let similarity_res = RetrSimilarity {}.retrieve(similarity_request);

        //PPR联想及动作概率推理
        let association_with_action_request = request
            .pipeline_config
            .assoc_with_action
            .into_request(Arc::clone(&request.working_mem), similarity_res.clone());
        let association_with_action_res =
            RetrAssociateWithAction {}.retrieve(association_with_action_request);

        //合并去重：直接命中（similarity）与PPR关联（association）统一按分排序，上限MAX_PIPELINE_NOTES
        let merged_memory = merge_note_scores(similarity_res, association_with_action_res.memory);

        DefaultPipelineResult {
            association: merged_memory,
            action: association_with_action_res.slots,
            short_history: short_mem_res.0,
            short_mem: short_mem_res.1,
            priority: request.priority,
        }
    }
}
