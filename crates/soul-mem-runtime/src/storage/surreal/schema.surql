-- SoulMem SurrealDB schema（memory_note / memory_link）
-- 由 crates/soul-mem-runtime/src/storage/surreal/repository.rs 经 include_str! 引入，
-- 幂等执行（全部 IF NOT EXISTS）。
-- 向量只有一列 text_emb：输入是渲染后的 AtomicDescription 文本。

-- ============ memory_note ============
DEFINE TABLE IF NOT EXISTS memory_note SCHEMAFULL;

DEFINE FIELD IF NOT EXISTS memory_id ON TABLE memory_note TYPE string;
DEFINE FIELD IF NOT EXISTS tags ON TABLE memory_note TYPE array<string>;
DEFINE FIELD IF NOT EXISTS retrieval_count ON TABLE memory_note TYPE int;
DEFINE FIELD IF NOT EXISTS create_time ON TABLE memory_note TYPE datetime;
DEFINE FIELD IF NOT EXISTS last_accessed_time ON TABLE memory_note TYPE datetime;
DEFINE FIELD IF NOT EXISTS missing_degree ON TABLE memory_note TYPE float;
DEFINE FIELD IF NOT EXISTS last_forget_time ON TABLE memory_note TYPE datetime;
DEFINE FIELD IF NOT EXISTS mem_type ON TABLE memory_note TYPE object FLEXIBLE;
DEFINE FIELD IF NOT EXISTS text_emb ON TABLE memory_note TYPE option<array<float>>;

DEFINE INDEX IF NOT EXISTS idx_memory_note_memory_id ON TABLE memory_note COLUMNS memory_id UNIQUE;
DEFINE INDEX IF NOT EXISTS idx_memory_note_text ON TABLE memory_note FIELDS text_emb HNSW DIMENSION 512 TYPE F32 DISTANCE COSINE;

-- ============ memory_link（图边记录）============
DEFINE TABLE IF NOT EXISTS memory_link SCHEMAFULL;

DEFINE FIELD IF NOT EXISTS link_id ON TABLE memory_link TYPE string;
DEFINE FIELD IF NOT EXISTS `in` ON TABLE memory_link TYPE record<memory_note>;
DEFINE FIELD IF NOT EXISTS out ON TABLE memory_link TYPE record<memory_note>;
DEFINE FIELD IF NOT EXISTS intensity ON TABLE memory_link TYPE number;
DEFINE FIELD IF NOT EXISTS missing_degree ON TABLE memory_link TYPE float;
DEFINE FIELD IF NOT EXISTS last_forget_time ON TABLE memory_link TYPE datetime;
DEFINE FIELD IF NOT EXISTS link_type ON TABLE memory_link TYPE object FLEXIBLE;

DEFINE INDEX IF NOT EXISTS idx_memory_link_link_id ON TABLE memory_link COLUMNS link_id UNIQUE;
DEFINE INDEX IF NOT EXISTS idx_memory_link_in ON TABLE memory_link COLUMNS `in`;
DEFINE INDEX IF NOT EXISTS idx_memory_link_out ON TABLE memory_link COLUMNS out;
