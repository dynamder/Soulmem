use chrono::{TimeZone, Utc};
use soul_mem_core::memory_links::episodic::EventMemLink;
use soul_mem_core::memory_links::{MemoryLink, MemoryLinkType};
use soul_mem_core::memory_note::atomic::AtomicDescription;
use soul_mem_core::memory_note::episodic::{
    Episodic, Event, Granularity, Situation, Time, TimeId, TimeNode,
};
use soul_mem_core::memory_note::{MemoryId, MemoryNoteBuilder, MemoryType};
use soul_mem_query::embedding::EmbeddingVec;
use soul_mem_query::embedding::note::{EmbeddedMemoryNote, MemoryEmbedding};
use soul_mem_query::embedding::query::note::MemoryRetrieveQueryEmbedding;
use soul_mem_runtime::storage::MemoryRepository;
use soul_mem_runtime::storage::surreal::SurrealRepository;

const DIM: usize = 512;

fn basis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

#[tokio::test]
async fn episodic_roundtrip_and_text_knn() {
    let repo = SurrealRepository::connect_mem().await.expect("mem db");
    repo.init_schema().await.expect("schema");

    let time_id = MemoryId::new();
    let event_id = MemoryId::new();
    let situation_id = MemoryId::new();

    let time = MemoryNoteBuilder::new(MemoryType::Episodic(Episodic::Time(TimeNode::new(
        Time::PrecisePoint(Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).single().unwrap()),
        Granularity::Instant,
        None,
    ))))
    .id(time_id)
    .build()
    .unwrap();

    let situation = MemoryNoteBuilder::new(MemoryType::Episodic(Episodic::Situation(
        Situation::new(AtomicDescription::from_text("在庭院里斟茶")),
    )))
    .id(situation_id)
    .build()
    .unwrap();

    let event = MemoryNoteBuilder::new(MemoryType::Episodic(Episodic::Event(Event::new(
        TimeId::from(time_id),
        AtomicDescription::from_text("傍晚在庭院里为大小姐斟茶"),
    ))))
    .id(event_id)
    .mem_links(vec![MemoryLink::new(
        event_id,
        situation_id,
        MemoryLinkType::Event(EventMemLink::Instantiates),
    )])
    .build()
    .unwrap();

    repo.upsert_notes(vec![
        EmbeddedMemoryNote {
            note: time,
            embedding: MemoryEmbedding::new(None),
        },
        EmbeddedMemoryNote {
            note: situation,
            embedding: MemoryEmbedding::new(Some(EmbeddingVec::new(basis(1)))),
        },
        EmbeddedMemoryNote {
            note: event,
            embedding: MemoryEmbedding::new(Some(EmbeddingVec::new(basis(0)))),
        },
    ])
    .await
    .expect("upsert");

    let fetched = repo
        .fetch_notes(&[event_id, situation_id, time_id])
        .await
        .expect("fetch");
    assert_eq!(fetched.len(), 3);
    let event = fetched
        .iter()
        .find(|n| n.note().id() == event_id)
        .expect("event");
    assert!(matches!(
        event.note().mem_type(),
        MemoryType::Episodic(Episodic::Event(_))
    ));
    assert_eq!(event.note().links().len(), 1);
    assert!(matches!(
        event.note().links()[0].link_type(),
        MemoryLinkType::Event(EventMemLink::Instantiates)
    ));

    let hits = repo
        .similarity_fetch(
            vec![MemoryRetrieveQueryEmbedding::new(EmbeddingVec::new(basis(
                0,
            )))],
            5,
        )
        .await
        .expect("knn");
    assert!(hits.iter().any(|n| n.note().id() == event_id));
}
