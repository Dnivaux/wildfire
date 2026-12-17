use std::path::{Path, PathBuf};

/// Cache disque très simple : un fichier par ressource.
#[derive(Clone)]
pub struct Cache { dir: PathBuf }

impl Cache {
    pub fn new(dir: impl Into<PathBuf>) -> std::io::Result<Cache> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(Cache { dir })
    }
    pub fn dir(&self) -> &Path { &self.dir }
    pub fn read(&self, name: &str) -> Option<Vec<u8>> { std::fs::read(self.dir.join(name)).ok() }
    pub fn write(&self, name: &str, bytes: &[u8]) -> std::io::Result<()> {
        let tmp = self.dir.join(format!("{name}.part"));
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(tmp, self.dir.join(name))
    }
}
