use std::{collections::HashMap, sync::Arc};

use petgraph::{Direction::Outgoing, visit::EdgeRef};

use serde::Deserialize;

use crate::algo::retrieve::{RetrRequest, RetrStrategy};

use soul_mem_core::memory_links::{
    MemoryLinkType,
    proc_mem::{ProcMemLink, TrigToAction},
};
use soul_mem_core::memory_note::proc_mem::ActionType;
use soul_mem_core::memory_note::{MemoryId, MemoryType};
use soul_mem_runtime::cluster::memory_cluster::MemoryCluster;
use soul_mem_runtime::working_memory::WorkingMemory;

/// 动作席位：某个 `ActionType` 上被判出的**唯一**动作。
///
/// `score` 是贝叶斯推理的累积触发概率（`Σ prob × 源权重`），单位与
/// `TrigToAction.prob` 一致，量纲为"权重归一化后的相对概率"，非概率分布，
/// 上界不固定（源权重若经 softmax 归一化则 ≤ 各源 prob 的加权均值）。
#[derive(Debug, Clone, PartialEq)]
pub struct ActionSeat {
    pub id: MemoryId,
    pub score: f64,
}

/// 动作推理结果：按 [`ActionType`] 分成三个固定席位，每席**至多一个**动作。
///
/// 席位与类型一一对应，调用方无需再从记忆图反查节点类型；没有候选的类型
/// 对应 `None`（席位可空），因此刻意不提供 `ActionTypeSlots::new()`。
///
/// 已知性质：席位内的胜出者由贪心选择决定——得分只由
/// `TrigToAction.prob × 源权重` 决定，**与动作内容无关**；同类型内多个候选
/// 若共享同一批源边，分数可以完全相同，此时仅由 `MemoryId` 的 tiebreak 决定。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ActionTypeSlots {
    /// `ActionType::Speak`：语气 / 说话方式。
    pub speak: Option<ActionSeat>,
    /// `ActionType::Think`：思维习惯。
    ///
    /// `proc_none`（内容为"没有采取任何特定行动"）在图里也标记为 `Think`：
    /// 它在**语义上等同 null**，但类型上必须归入本席位，且照常参与贪心竞争——
    /// 它得分最高时本席位就返回 `proc_none` 本身，"是否当作空"由调用方解释。
    pub think: Option<ActionSeat>,
    /// `ActionType::Skill`：技能动作。
    ///
    /// `SkillRecord` 目前是空占位（无技能标识），组内没有可区分个体的信息，
    /// 且当前检索**不产出技能动作**（[`best_per_action_type`] 直接跳过该类型），
    /// 因此本席位恒为 `None`。预留席位是为了让"每类型一席"的结构在类型上完整。
    pub skill: Option<ActionSeat>,
}

impl ActionTypeSlots {
    /// 三个席位是否全空。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 已占用的席位数（0..=3）。
    pub fn len(&self) -> usize {
        [
            self.speak.is_some(),
            self.think.is_some(),
            self.skill.is_some(),
        ]
        .into_iter()
        .filter(|occupied| *occupied)
        .count()
    }

    /// 按类型取席位。
    pub fn get(&self, action_type: &ActionType) -> Option<&ActionSeat> {
        match action_type {
            ActionType::Speak => self.speak.as_ref(),
            ActionType::Think => self.think.as_ref(),
            ActionType::Skill(_) => self.skill.as_ref(),
        }
    }

    /// 按类型写入席位。
    pub fn set(&mut self, action_type: &ActionType, seat: Option<ActionSeat>) {
        match action_type {
            ActionType::Speak => self.speak = seat,
            ActionType::Think => self.think = seat,
            ActionType::Skill(_) => self.skill = seat,
        }
    }

    /// 已占用的席位，附带类型标注；空席位被丢弃，结果按分数降序
    /// （同分时按类型枚举顺序，保证输出确定）。
    pub fn seated(&self) -> Vec<(ActionType, ActionSeat)> {
        let mut seats: Vec<(ActionType, ActionSeat)> = ActionType::all()
            .into_iter()
            .filter_map(|action_type| {
                self.get(&action_type)
                    .cloned()
                    .map(|seat| (action_type, seat))
            })
            .collect();
        seats.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
        seats
    }

    /// 三个席位本身（顺序：Speak / Think / Skill），无论是否为空。
    pub fn into_seats(self) -> [Option<ActionSeat>; 3] {
        [self.speak, self.think, self.skill]
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct BayesActionConfig {}

impl BayesActionConfig {
    /// 构造请求。每类型固定一席（贪心取最高分），无可配置项：
    /// 席位数由 [`ActionTypeSlots`] 的类型结构决定，不再是可调 top-k。
    pub fn into_request(
        self,
        working_mem: Arc<WorkingMemory>,
        source: Vec<(MemoryId, f64)>,
    ) -> BayesActionRequest {
        BayesActionRequest {
            working_mem,
            source,
        }
    }
}

pub struct BayesActionRequest {
    pub working_mem: Arc<WorkingMemory>,
    pub source: Vec<(MemoryId, f64)>,
}

impl BayesActionRequest {
    pub fn new(working_mem: Arc<WorkingMemory>, source: Vec<(MemoryId, f64)>) -> Self {
        Self {
            working_mem,
            source,
        }
    }
}

pub struct RetrBayesAction;

impl RetrRequest for BayesActionRequest {}

impl RetrStrategy for RetrBayesAction {
    type Request = BayesActionRequest;
    type Return<'a> = ActionTypeSlots;

    #[hotpath::measure]
    fn retrieve(&self, request: Self::Request) -> Self::Return<'_> {
        let cluster = request.working_mem.memory_cluster();

        cluster.read_or_compute(|mem_cluster| {
            let mut possible_actions = get_possible_actions(mem_cluster, &request.source);

            // 概率累积与源顺序无关（+ 满足交换律），因此"贪心取每组最高分"的结果
            // 不受 `source` 排列影响；源内部则靠 `seated()` 的排序保证输出确定。
            request.source.iter().for_each(|&(id, weight)| {
                let idx = mem_cluster.get_mem_index(id);

                if let Some(idx) = idx {
                    let links = mem_cluster.graph().edges_directed(idx, Outgoing);

                    for link in links {
                        let neighbor_idx = link.target();

                        if let Some(embed_note) = mem_cluster.graph().node_weight(neighbor_idx) {
                            let note_id = embed_note.note().id();
                            let link_type = link.weight().link_type();

                            if let MemoryType::Procedure(_) = embed_note.note().mem_type()
                                && let MemoryLinkType::Proc(link_weight) = link_type
                            {
                                match link_weight {
                                    ProcMemLink::TrigToAction(TrigToAction { prob, .. }) => {
                                        if let Some(v) = possible_actions.get_mut(&note_id) {
                                            *v += prob * weight;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });

            best_per_action_type(mem_cluster, &possible_actions)
        })
    }
}

/// 按 `ActionType` 分席的**贪心**选择：每个类型只取分数最高的那一个候选。
///
/// - 分组键是节点的 `ActionType`（`Speak` / `Think` / `Skill`），结果至多 3 条；
/// - 空组产生空席位（`None`），不补齐、不填充；
/// - 同分时取 `MemoryId` 较小者（`MemoryId` 派生 `Ord`），保证同一张图上
///   结果逐位可复现——`HashMap` 的迭代顺序不参与决策；
/// - `ActionType::Skill` 当前直接跳过：`SkillRecord` 是空占位，无法在组内
///   区分个体，取谁都只是 tiebreak 的产物，因此不产出技能动作。
#[hotpath::measure]
fn best_per_action_type(
    cluster: &MemoryCluster,
    scores: &HashMap<MemoryId, f64>,
) -> ActionTypeSlots {
    let mut best: HashMap<ActionType, ActionSeat> = HashMap::new();

    for (id, score) in scores {
        let Some(idx) = cluster.get_mem_index(*id) else {
            continue;
        };
        let Some(note) = cluster.graph().node_weight(idx) else {
            continue;
        };
        let MemoryType::Procedure(proc_mem) = note.note().mem_type() else {
            continue;
        };

        let action_type = proc_mem.get_action().get_action_type();
        // 技能动作无个体标识，胜出者没有判别依据 → 本次不产出
        if matches!(action_type, ActionType::Skill(_)) {
            continue;
        }

        let better = match best.get(action_type) {
            None => true,
            Some(current) => {
                *score > current.score || (*score == current.score && *id < current.id)
            }
        };
        if better {
            best.insert(
                action_type.clone(),
                ActionSeat {
                    id: *id,
                    score: *score,
                },
            );
        }
    }

    let mut slots = ActionTypeSlots::default();
    for (action_type, seat) in best {
        slots.set(&action_type, Some(seat));
    }
    slots
}

#[hotpath::measure]
fn get_possible_actions(
    cluster: &MemoryCluster,
    source: &[(MemoryId, f64)],
) -> HashMap<MemoryId, f64> {
    source
        .iter()
        .filter_map(|&(id, _weight)| {
            let idx = cluster.get_mem_index(id)?;
            //同时检查邻居节点类型(Procedure)与链接类型(Proc)，
            //只有经Proc链接可达的动作节点才会指导行为，避免Sem/Situation链接
            //可达的Procedure节点以0.0分挤占席位
            let action_neighbors =
                cluster
                    .graph()
                    .edges_directed(idx, Outgoing)
                    .filter_map(|edge| {
                        let node_idx = edge.target();
                        if !matches!(edge.weight().link_type(), MemoryLinkType::Proc(_)) {
                            return None;
                        }
                        let note = cluster.graph().node_weight(node_idx)?;
                        match note.note().mem_type() {
                            MemoryType::Procedure(_) => Some((note.note().id(), 0.0)),
                            _ => None,
                        }
                    });
            Some(action_neighbors)
        })
        .flatten()
        .collect()
}
