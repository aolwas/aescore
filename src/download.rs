//! Model download CLI: `aescore models download [filter]`.

use anyhow::Result;

pub fn run(filter: Option<&str>) -> Result<()> {
    crate::models::download_models(filter)
}
