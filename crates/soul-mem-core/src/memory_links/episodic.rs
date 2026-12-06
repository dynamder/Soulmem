//! 情景子图的边：事件构成关系与时间骨架关系。

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EventMemLink {
    /// 子事件 → 父事件。
    PartOf,
    /// 事件 → 情境模式。
    Instantiates,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeMemLink {
    /// 早 → 晚。
    Before,
    /// 父时间 → 子时间。
    Contains,
}
