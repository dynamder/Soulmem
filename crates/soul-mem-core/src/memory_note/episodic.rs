//! 情景记忆载荷：事件、情境模式、被具体化的时间值。

use std::fmt::Display;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::memory_note::MemoryId;
use crate::memory_note::atomic::AtomicDescription;

#[derive(Debug, Eq, PartialEq, Ord, PartialOrd, Copy, Clone, Hash, Serialize, Deserialize)]
pub struct TimeId(MemoryId);

impl TimeId {
    pub fn new(id: MemoryId) -> Self {
        Self(id)
    }
    pub fn as_memory_id(self) -> MemoryId {
        self.0
    }
}

impl From<MemoryId> for TimeId {
    fn from(id: MemoryId) -> Self {
        Self(id)
    }
}

impl From<TimeId> for MemoryId {
    fn from(id: TimeId) -> Self {
        id.0
    }
}

impl Default for TimeId {
    fn default() -> Self {
        Self(MemoryId::default())
    }
}

impl Display for TimeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Episodic {
    Event(Event),
    Situation(Situation),
    Time(TimeNode),
}

impl Episodic {
    pub fn as_event(&self) -> Option<&Event> {
        match self {
            Self::Event(event) => Some(event),
            _ => None,
        }
    }
    pub fn as_situation(&self) -> Option<&Situation> {
        match self {
            Self::Situation(situation) => Some(situation),
            _ => None,
        }
    }
    pub fn as_time(&self) -> Option<&TimeNode> {
        match self {
            Self::Time(time) => Some(time),
            _ => None,
        }
    }
}

impl From<Event> for Episodic {
    fn from(event: Event) -> Self {
        Self::Event(event)
    }
}

impl From<Situation> for Episodic {
    fn from(situation: Situation) -> Self {
        Self::Situation(situation)
    }
}

impl From<TimeNode> for Episodic {
    fn from(time: TimeNode) -> Self {
        Self::Time(time)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub time: TimeId,
    pub description: AtomicDescription,
}

impl Event {
    pub fn new(time: TimeId, description: AtomicDescription) -> Self {
        Self { time, description }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Situation {
    pub description: AtomicDescription,
}

impl Situation {
    pub fn new(description: AtomicDescription) -> Self {
        Self { description }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeNode {
    pub time: Time,
    pub granularity: Granularity,
    /// 相对/模糊时间的解析参照点。
    pub anchor: Option<TimeId>,
}

impl TimeNode {
    pub fn new(time: Time, granularity: Granularity, anchor: Option<TimeId>) -> Self {
        Self {
            time,
            granularity,
            anchor,
        }
    }

    pub fn label(&self) -> String {
        self.time.label()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Time {
    PrecisePoint(DateTime<Utc>),
    PreciseSpan {
        start: Option<DateTime<Utc>>,
        end: Option<DateTime<Utc>>,
    },
    Fuzzy(String),
}

impl Time {
    pub fn label(&self) -> String {
        match self {
            Self::PrecisePoint(point) => point.to_rfc3339(),
            Self::PreciseSpan { start, end } => {
                let start = start.map(|t| t.to_rfc3339()).unwrap_or_default();
                let end = end.map(|t| t.to_rfc3339()).unwrap_or_default();
                format!("{start}..{end}")
            }
            Self::Fuzzy(raw) => raw.clone(),
        }
    }

    pub fn is_fuzzy(&self) -> bool {
        matches!(self, Self::Fuzzy(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Granularity {
    Instant,
    Day,
    Week,
    Month,
    Year,
    Era,
    Unknown,
}

impl Default for Granularity {
    fn default() -> Self {
        Self::Unknown
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn point() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0)
            .single()
            .expect("fixed timestamp")
    }

    #[test]
    fn time_id_roundtrips_memory_id() {
        let id = MemoryId::new();
        assert_eq!(MemoryId::from(TimeId::from(id)), id);
    }

    #[test]
    fn time_labels_cover_all_variants() {
        assert_eq!(Time::PrecisePoint(point()).label(), point().to_rfc3339());
        assert_eq!(
            Time::PreciseSpan {
                start: Some(point()),
                end: None,
            }
            .label(),
            format!("{}..", point().to_rfc3339())
        );
        assert_eq!(Time::Fuzzy("很久以前".to_string()).label(), "很久以前");
        assert!(Time::Fuzzy("很久以前".to_string()).is_fuzzy());
    }

    #[test]
    fn episodic_accessors_are_type_safe() {
        let event = Episodic::Event(Event::new(
            TimeId::from(MemoryId::new()),
            AtomicDescription::from_text("斟茶"),
        ));
        assert!(event.as_event().is_some());
        assert!(event.as_situation().is_none());
        assert!(event.as_time().is_none());

        let situation =
            Episodic::Situation(Situation::new(AtomicDescription::from_text("在咖啡馆喝茶")));
        assert!(situation.as_situation().is_some());

        let time = Episodic::Time(TimeNode::new(
            Time::Fuzzy("某天".to_string()),
            Granularity::Day,
            Some(TimeId::from(MemoryId::new())),
        ));
        assert!(time.as_time().is_some());
        assert_eq!(
            time.as_time().map(TimeNode::label),
            Some("某天".to_string())
        );
    }
}
