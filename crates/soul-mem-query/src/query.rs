//! 检索侧的查询类型与评分。
//!
//! # 三个模块
//!
//! - [`compute`]：评分入口。记忆侧只有一列文本向量，`EmbeddedMemoryNote::compute_fused`
//!   融合 embedding 余弦与字符串通道。
//! - [`string_distance`]：字符串通道，对整段渲染文本做比较。
//! - [`retrieve`]：查询侧的领域类型（语义/情境查询单元、`MemoryRetrieveQuery` 等）。
//!
//! # 已知陷阱
//!
//! `SituationQueryUnit::with_time_span` 仍会保存 `time_span`，但当前评分不使用它；
//! 时间检索应在检索前置层完成，而不是混进文本相似度。

pub mod compute;
pub mod retrieve;
pub mod string_distance;
