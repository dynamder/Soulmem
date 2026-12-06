use serde::Deserialize;
use soul_mem_query::query::compute::QueryCompute;

use super::RetrStrategy;
use crate::algo::retrieve::RetrRequest;
use soul_mem_core::memory_note::MemoryId;

use rayon::iter::IntoParallelIterator;
use rayon::iter::ParallelIterator;
use soul_mem_query::embedding::query::note::EmbeddedMemoryRetrieveQuery;
use soul_mem_runtime::working_memory::WorkingMemory;
use std::sync::Arc;

#[derive(Debug, Clone, Deserialize)]
pub struct SimilarityConfig {
    #[serde(default = "default_similarity_threshold")]
    pub similarity_threshold: f32,
    #[serde(default = "default_max_results")]
    pub max_results: usize,
}

fn default_similarity_threshold() -> f32 {
    0.35
}
fn default_max_results() -> usize {
    4
}

impl SimilarityConfig {
    pub fn into_request(
        self,
        working_mem: Arc<WorkingMemory>,
        query: EmbeddedMemoryRetrieveQuery,
    ) -> SimilarityRequest {
        SimilarityRequest {
            working_mem,
            query,
            similarity_threshold: self.similarity_threshold,
            max_results: self.max_results,
        }
    }
}

pub struct RetrSimilarity;

pub struct SimilarityRequest {
    working_mem: Arc<WorkingMemory>,
    query: EmbeddedMemoryRetrieveQuery,
    similarity_threshold: f32,
    max_results: usize,
}

impl RetrRequest for SimilarityRequest {}

impl RetrStrategy for RetrSimilarity {
    type Request = SimilarityRequest;
    type Return<'a> = Vec<(MemoryId, f32)>;

    #[hotpath::measure]
    fn retrieve(&self, request: Self::Request) -> Self::Return<'_> {
        // similarity_threshold 语义为"最低兜底分"：低于该分的节点直接过滤，
        // 达到该分的节点按分数取 top-k（max_results），绝对阈值不再饿死查询。
        let floor = request.similarity_threshold;
        let cluster = request.working_mem.memory_cluster();
        cluster.read_or_compute(|mem_cluster| {
            let node_weights = mem_cluster.graph().node_weights().collect::<Vec<_>>();

            let mut query_calc = node_weights
                .into_par_iter()
                .filter_map(|mem_note| {
                    let compute_res = mem_note.compute(&request.query).ok();
                    match compute_res {
                        Some(res) => {
                            if !res.score.is_finite() {
                                None
                            } else {
                                if res.score < floor { None } else { Some(res) }
                            }
                        }
                        None => None,
                    }
                })
                .collect::<Vec<_>>();

            query_calc.sort_by(|a, b| b.score.total_cmp(&a.score));

            query_calc
                .into_iter()
                .take(request.max_results)
                .map(|r| (r.id, r.score))
                .collect()
        })
    }
}
