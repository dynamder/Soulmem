//! 字符串通道：整段文本的相似度。
//!
//! 数据模型收敛为一列文本后，不再按语义/情境子字段做 max pooling；
//! 这里只保留一个可编译的整段比较实现，供 `compute_fused` 融合。

use crate::embedding::blend_weights::BlendWeights;
use crate::embedding::note::render_for_embedding;
use crate::query::retrieve::MemoryRetrieveQuery;

/// Jaro-Winkler 字符串相似度，范围 [0, 1]；短串（≤4 字符）的插入可能退化为 0。
pub fn jaro_winkler_score(a: &str, b: &str) -> f32 {
    strsim::jaro_winkler(a, b) as f32
}

/// 归一化 Levenshtein 相似度，范围 [0, 1]；能捕捉插入/删除造成的错位。
pub fn normalized_levenshtein_score(a: &str, b: &str) -> f32 {
    strsim::normalized_levenshtein(a, b) as f32
}

/// 取 `max(Jaro-Winkler, normalized Levenshtein)`；双方为空视为一致，仅一方为空视为 0。
pub fn string_distance_score(a: &str, b: &str) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    jaro_winkler_score(a, b).max(normalized_levenshtein_score(a, b))
}

/// 使用默认权重的便捷入口。
pub fn compute_note_string_score(
    note: &soul_mem_core::memory_note::MemoryNote,
    query: &MemoryRetrieveQuery,
) -> f32 {
    compute_note_string_score_weighted(note, query, &BlendWeights::default())
}

/// 整段文本比较；子字段权重在当前结构下不再适用，参数只为保持调用方签名。
pub fn compute_note_string_score_weighted(
    note: &soul_mem_core::memory_note::MemoryNote,
    query: &MemoryRetrieveQuery,
    _weights: &BlendWeights,
) -> f32 {
    let note_text = render_for_embedding(note.mem_type()).unwrap_or_default();
    let query_text = query.text();
    if note_text.trim().is_empty() || query_text.trim().is_empty() {
        return 0.0;
    }
    string_distance_score(&query_text, &note_text)
}
