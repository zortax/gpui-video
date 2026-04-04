use std::path::PathBuf;

use url::Url;

#[derive(Debug, Clone)]
pub enum VideoSource {
    File(PathBuf),
    Uri(Url),
}

impl VideoSource {
    pub(crate) fn to_uri(&self) -> String {
        match self {
            Self::File(path) => format!("file://{}", path.display()),
            Self::Uri(url) => url.to_string(),
        }
    }
}
