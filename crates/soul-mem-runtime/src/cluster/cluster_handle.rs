use std::sync::Arc;

use crate::cluster::memory_cluster::MemoryCluster;

use parking_lot::RwLock;

#[derive(Debug, Clone)]
pub struct MemoryClusterHandle {
    pub(super) cluster: Arc<RwLock<MemoryCluster>>,
}
impl MemoryClusterHandle {
    pub fn read_or_compute<R>(&self, read_comp_closure: impl FnOnce(&MemoryCluster) -> R) -> R {
        let cluster = self.cluster.read();
        read_comp_closure(&cluster)
    }

    pub fn write<R>(&self, write_closure: impl FnOnce(&mut MemoryCluster) -> R) -> R {
        let mut cluster = self.cluster.write();
        write_closure(&mut cluster)
    }
}
