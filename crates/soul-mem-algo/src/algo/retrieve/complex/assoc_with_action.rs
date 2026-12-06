use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;

use crate::algo::retrieve::{
    RetrRequest, RetrStrategy,
    association::{AssociationConfig, AssociationRequest, RetrAssociation},
    bayes_action::{ActionTypeSlots, BayesActionRequest, RetrBayesAction},
};
use soul_mem_core::memory_note::episodic::Episodic;
use soul_mem_core::memory_note::{MemoryId, MemoryType};
use soul_mem_runtime::working_memory::WorkingMemory;

#[derive(Debug, Clone, Deserialize)]
pub struct AssociateWithActionConfig {
    #[serde(default)]
    pub association: AssociationConfig,
    /// 抽象情境源在 Bayes 动作提取中的权重倍率（抽象优先；具体源权重为 1.0）。
    #[serde(default = "default_abstract_source_priority")]
    pub abstract_source_priority: f64,
}

fn default_abstract_source_priority() -> f64 {
    2.0
}

impl Default for AssociateWithActionConfig {
    fn default() -> Self {
        Self {
            association: AssociationConfig::default(),
            abstract_source_priority: default_abstract_source_priority(),
        }
    }
}

impl AssociateWithActionConfig {
    pub fn into_request(
        self,
        working_mem: Arc<WorkingMemory>,
        source: Vec<(MemoryId, f32)>,
    ) -> AssociateWithActionRequest {
        AssociateWithActionRequest {
            association: self
                .association
                .into_request(Arc::clone(&working_mem), source),
            abstract_source_priority: self.abstract_source_priority,
        }
    }
}

pub struct RetrAssociateWithAction;

pub struct AssociateWithActionRequest {
    association: AssociationRequest,
    abstract_source_priority: f64,
}

impl AssociateWithActionRequest {
    pub fn new(association: AssociationRequest) -> Self {
        Self {
            association,
            abstract_source_priority: default_abstract_source_priority(),
        }
    }
    pub fn with_abstract_source_priority(mut self, priority: f64) -> Self {
        self.abstract_source_priority = priority;
        self
    }
}

impl RetrRequest for AssociateWithActionRequest {}

pub struct AssociateWithActionResult {
    pub memory: Vec<(MemoryId, f64)>,
    /// 动作推理结果：按 `ActionType` 每类至多一个（见 [`ActionTypeSlots`]）。
    pub slots: ActionTypeSlots,
}

impl RetrStrategy for RetrAssociateWithAction {
    type Request = AssociateWithActionRequest;
    type Return<'a> = AssociateWithActionResult;

    #[hotpath::measure]
    fn retrieve(&self, request: Self::Request) -> Self::Return<'_> {
        let working_mem = Arc::clone(&request.association.working_mem);
        // 相似度种子（直接命中）与 PPR 关联结果的并集共同作为 Bayes 源候选，
        // 避免"具体情境直接命中但 PPR 未扩散"时丢失具体兜底。
        let sim_sources = request.association.source.clone();
        let association_res = RetrAssociation {}.retrieve(request.association);
        if association_res.is_empty() {
            return AssociateWithActionResult {
                memory: Vec::new(),
                slots: ActionTypeSlots::default(),
            };
        }

        // 只保留 Episodic 节点（Situation 模式 + Event 实例）作为 Bayes 源：
        // Semantic 节点不触发行为（beta_ver：语义→proc 只作自我认知补充）。
        let merged = merge_situation_sources(&working_mem, &sim_sources, &association_res);
        // 抽象优先：抽象源权重 × abstract_source_priority；具体源权重 1.0。
        // 抽象源为空时退化为仅具体源（模式尚未巩固泛化时的兜底）。
        let mut bayes_sources: Vec<(MemoryId, f64)> = Vec::new();
        for (id, score, is_abstract) in merged {
            let weight = if is_abstract {
                score * request.abstract_source_priority
            } else {
                score
            };
            bayes_sources.push((id, weight));
        }
        if bayes_sources.is_empty() {
            return AssociateWithActionResult {
                memory: association_res,
                slots: ActionTypeSlots::default(),
            };
        }

        let normalized_bayes_sources = softmax(&bayes_sources);

        let action_request = BayesActionRequest::new(working_mem, normalized_bayes_sources);
        let slots = RetrBayesAction {}.retrieve(action_request);

        AssociateWithActionResult {
            memory: association_res,
            slots,
        }
    }
}

/// 合并相似度种子与 PPR 关联结果（同 id 取 max），只返回 Situation 节点，
/// 附带是否为情境模式的标记（`true` = Situation，`false` = Event）。
#[hotpath::measure]
fn merge_situation_sources(
    working_mem: &Arc<WorkingMemory>,
    sim_sources: &[(MemoryId, f32)],
    assoc: &[(MemoryId, f64)],
) -> Vec<(MemoryId, f64, bool)> {
    let type_map: HashMap<MemoryId, bool> = working_mem.memory_cluster().read_or_compute(|c| {
        c.graph()
            .node_weights()
            .filter_map(|n| match n.note().mem_type() {
                MemoryType::Episodic(Episodic::Situation(_)) => Some((n.note().id(), true)),
                MemoryType::Episodic(Episodic::Event(_)) => Some((n.note().id(), false)),
                _ => None,
            })
            .collect()
    });

    let mut score_map: HashMap<MemoryId, (f64, bool)> = HashMap::new();
    let combined = sim_sources
        .iter()
        .map(|&(id, s)| (id, s as f64))
        .chain(assoc.iter().map(|&(id, s)| (id, s)));
    for (id, score) in combined {
        // PPR 会返回全图节点（未激活的节点分为 0），零分节点不是有效 Bayes 源：
        // 直接过滤，避免 softmax 给零分源非零权重后触发无关动作。
        if score <= 0.0 {
            continue;
        }
        if let Some(&is_abstract) = type_map.get(&id) {
            score_map
                .entry(id)
                .and_modify(|(best, _)| *best = best.max(score))
                .or_insert((score, is_abstract));
        }
    }
    score_map
        .into_iter()
        .map(|(id, (score, is_abstract))| (id, score, is_abstract))
        .collect()
}

fn softmax(logits: &[(MemoryId, f64)]) -> Vec<(MemoryId, f64)> {
    let max_x = logits
        .iter()
        .max_by(|&(_, v1), &(_, v2)| v1.partial_cmp(v2).unwrap_or(std::cmp::Ordering::Equal))
        .map(|&(_, v)| v)
        .unwrap_or(0.0);

    let sum = logits
        .iter()
        .map(|&(_, x)| f64::exp(x - max_x))
        .sum::<f64>();

    logits
        .iter()
        .map(|&(id, x)| (id, f64::exp(x - max_x) / sum))
        .collect()
}
