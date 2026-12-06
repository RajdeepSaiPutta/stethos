//! The session token between the shell and the sidecar.
//!
//! The sidecar listens on the loopback.  Every program on the machine,
//! and every page of every browser the clinician has open, can reach
//! that port.  A page on the internet may even send a request to
//! `http://127.0.0.1:8765`, and the browser will not stop it.
//!
//! The answer is a random secret that the shell and the sidecar share
//! and that every request has to carry.  The secret lives in a file in
//! the data directory of the app, readable by its owner only, and the
//! sidecar refuses every request that does not carry it.
//!
//! The file is the single source of truth.  The shell reads it, or
//! makes it when it is not there yet, and hands the token to the
//! sidecar it starts.  The sidecar reads the same file when it was not
//! given a token in the environment.  The browser preview of the app
//! reads it through the dev server, which is the one case in which the
//! front end talks to the sidecar directly.
//!
//! The token is not a password and not a login.  It binds a local HTTP
//! port to the process that owns it; it does not replace the account of
//! the operating system, the permissions of the data directory or the
//! audit trail.

use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tauri::{AppHandle, Manager};

/// The header every request to the sidecar has to carry.
pub const TOKEN_HEADER: &str = "x-stethos-session";

/// The bytes of randomness in a token.
const TOKEN_BYTES: usize = 32;

static TOKEN: OnceLock<String> = OnceLock::new();
static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

/// The file of the token.
pub fn token_path(app: &AppHandle) -> Result<PathBuf> {
    let directory = app
        .path()
        .app_data_dir()
        .map_err(|e| anyhow!("the data directory of the app is not known: {}", e))?;
    Ok(directory.join("session-token"))
}

/// The token of this session.
pub fn token() -> Result<String> {
    TOKEN
        .get()
        .cloned()
        .ok_or_else(|| anyhow!("the session token is not ready yet"))
}

/// The HTTP client of the sidecar, with the token already in it.
pub fn client() -> Result<&'static reqwest::Client> {
    CLIENT
        .get()
        .ok_or_else(|| anyhow!("the session client is not ready yet"))
}

/// Read the token of the file, or make one.
fn read_or_create(path: &Path) -> Result<String> {
    if let Ok(text) = std::fs::read_to_string(path) {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }

    let token = random_token()?;
    match create_private(path, &token) {
        Ok(()) => Ok(token),
        // Somebody else made the file first: read what they wrote, so
        // that the shell and the sidecar agree on one secret.
        Err(_) => {
            let text = std::fs::read_to_string(path)?;
            let trimmed = text.trim().to_string();
            if trimmed.is_empty() {
                write_private(path, &token)?;
                Ok(token)
            } else {
                Ok(trimmed)
            }
        }
    }
}

/// A token of the system randomness of the machine.
fn random_token() -> Result<String> {
    let mut bytes = [0u8; TOKEN_BYTES];
    getrandom::fill(&mut bytes)
        .map_err(|e| anyhow!("the machine gave no randomness for the token: {}", e))?;
    Ok(bytes.iter().map(|byte| format!("{:02x}", byte)).collect())
}

/// Write the file of the token so that only its owner can read it.
#[cfg(unix)]
fn create_private(path: &Path, contents: &str) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(contents.as_bytes())?;
    Ok(())
}

#[cfg(not(unix))]
fn create_private(path: &Path, contents: &str) -> Result<()> {
    // `write_all` is a method of the trait `std::io::Write`, and the
    // trait has to be in scope on every platform.  The branch for
    // Windows and the branch for Unix are compiled on different
    // machines, and a trait that one of them forgets is a build that
    // fails on the platform nobody built on.
    use std::io::Write;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(contents.as_bytes())?;
    Ok(())
}

/// Put a token into a file that exists.
fn write_private(path: &Path, contents: &str) -> Result<()> {
    std::fs::write(path, contents)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Read the token and build the client that carries it.
pub fn init(app: &AppHandle) -> Result<()> {
    let path = token_path(app)?;
    let token = read_or_create(&path)?;

    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::HeaderName::from_static(TOKEN_HEADER),
        reqwest::header::HeaderValue::from_str(&token)
            .map_err(|e| anyhow!("the token is not a valid header value: {}", e))?,
    );
    let client = reqwest::Client::builder()
        .default_headers(headers)
        .build()
        .map_err(|e| anyhow!("the HTTP client was not built: {}", e))?;

    let _ = TOKEN.set(token);
    let _ = CLIENT.set(client);
    Ok(())
}
