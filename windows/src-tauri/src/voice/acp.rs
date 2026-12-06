// The voice conversation with the user's own OpenCode, over the Agent Client
// Protocol (ACP v1): one `opencode acp` process, one session, streamed
// `agent_message_chunk` text, and no API key of Coucou's own.
//
// OpenCode keeps the conversation. Coucou only sends the transcribed words and
// reads the answer; it never sees the user's credentials. The child runs with
// an isolated config directory: the user's global opencode.json/.jsonc are
// copied there on every sync (so models and MCP servers stay current), minus
// plugins, so Coucou's own coding-session plugin never sees the voice session.
// The Coucou-only agent and permission rules travel in OPENCODE_CONFIG_CONTENT,
// never in the copied files, so a global config refresh cannot overwrite them.
//
// The voice agent may use the user's MCP servers and web tools, but not the
// coding tools: shell, edits, reads and repository operations are denied.
// `execute` is deliberately left alone: OpenCode carries the MCP tools through
// Code Mode, and denying it removed every MCP tool in testing.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::i18n::{t, tf};
use crate::platform;

pub const AGENT: &str = "coucou-voice";

const INIT_TIMEOUT: Duration = Duration::from_secs(20);
const SESSION_TIMEOUT: Duration = Duration::from_secs(45);
const PROMPT_TIMEOUT: Duration = Duration::from_secs(90);
const CANCEL_GRACE: Duration = Duration::from_secs(4);
const DELTA_INTERVAL: Duration = Duration::from_millis(120);
const MAX_STDERR_LINES: usize = 40;

/// What `ensure_session` had to do.
#[derive(Debug, Clone, Copy)]
pub struct Start {
    /// The session was created rather than resumed.
    pub new: bool,
}

#[derive(Debug)]
pub enum Error {
    Cancelled,
    Timeout,
    Closed,
    AuthRequired,
    UnknownSession,
    Other(String),
}

impl Error {
    pub fn message(&self) -> String {
        match self {
            Error::Cancelled => t("Coucou stopped listening."),
            Error::Timeout => t("OpenCode took too long to answer. Try again."),
            Error::Closed => t("OpenCode stopped unexpectedly. Try again."),
            Error::AuthRequired => t("OpenCode isn't signed in. Run `opencode auth login` in a terminal, then ask again."),
            Error::UnknownSession => t("OpenCode lost the conversation. Ask again."),
            Error::Other(why) => why.clone(),
        }
    }
}

fn other(why: impl Into<String>) -> Error {
    Error::Other(why.into())
}

// ── OpenCode on this computer ────────────────────────────────────────────────

/// The `opencode` executable, when it is installed.
pub fn exe() -> Option<PathBuf> {
    platform::cli_candidates("opencode").into_iter().next()
}

pub fn available() -> bool {
    exe().is_some()
}

/// The major version, read once. 2 is assumed when the command can't say: the
/// custom agent and V2 permissions are the current protocol.
fn major_version(exe: &Path) -> u64 {
    static MAJOR: OnceLock<u64> = OnceLock::new();
    *MAJOR.get_or_init(|| {
        let mut cmd = command_for(exe);
        cmd.arg("--version").stdout(Stdio::piped()).stderr(Stdio::null()).stdin(Stdio::null());
        platform::no_console(&mut cmd);
        let out = cmd.output().ok();
        let text = out.as_ref().map(|o| String::from_utf8_lossy(&o.stdout)).unwrap_or_default();
        text.split_whitespace()
            .next()
            .and_then(|v| v.split('.').next())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(2)
    })
}

#[cfg(windows)]
fn command_for(exe: &Path) -> Command {
    let shim = exe
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"));
    if shim {
        let mut cmd = Command::new("cmd.exe");
        cmd.arg("/C").arg(exe);
        cmd
    } else {
        Command::new(exe)
    }
}

#[cfg(not(windows))]
fn command_for(exe: &Path) -> Command {
    Command::new(exe)
}

fn home() -> PathBuf {
    platform::home_dir()
}

fn global_config_dir() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".config"))
        .join("opencode")
}

fn state_dir() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".local").join("state"))
        .join("opencode")
}

fn data_dir() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".local").join("share"))
        .join("opencode")
}

// ── The isolated config, kept in sync ────────────────────────────────────────

const CONFIG_FILES: [&str; 2] = ["opencode.json", "opencode.jsonc"];

/// The model the user picked in OpenCode, from `model.json` (recent[0]) or a
/// `model` field in the global config.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelChoice {
    pub id: String,
    pub variant: Option<String>,
}

/// Copies the global config into Coucou's own OpenCode config directory,
/// without the plugins directory. The same pass reads the selected model,
/// auth file metadata and the opencode executable, so a change to any of them
/// makes the caller restart the ACP process (and resume the session).
struct ConfigSync {
    source: PathBuf,
    dir: PathBuf,
    fingerprint: Option<String>,
    model: Option<ModelChoice>,
}

impl ConfigSync {
    fn new() -> Self {
        Self {
            source: global_config_dir(),
            dir: crate::settings::local_dir().join("opencode-voice").join("config"),
            fingerprint: None,
            model: None,
        }
    }

    #[cfg(test)]
    fn with_dirs(source: PathBuf, dir: PathBuf) -> Self {
        Self { source, dir, fingerprint: None, model: None }
    }

    fn dir(&self) -> &Path {
        &self.dir
    }

    fn model(&self) -> Option<&ModelChoice> {
        self.model.as_ref()
    }

    /// Refreshes the copies. True when anything that affects the child changed
    /// since the last sync.
    fn sync(&mut self) -> Result<bool, String> {
        let source = &self.source;
        platform::ensure_private_dir(&self.dir)
            .map_err(|e| tf("Can't prepare Coucou's OpenCode folder: {error}", &[("error", &e.to_string())]))?;
        let mut hash = ring::digest::Context::new(&ring::digest::SHA256);

        let mut config_model: Option<String> = None;
        for name in CONFIG_FILES {
            let src = source.join(name);
            hash.update(name.as_bytes());
            hash.update(&[0]);
            let bytes = match std::fs::read(&src) {
                Ok(bytes) => Some(bytes),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                Err(err) => {
                    return Err(tf("Can't read OpenCode's {file}: {error}", &[("file", &src.display().to_string()), ("error", &err.to_string())]))
                }
            };
            match bytes {
                Some(bytes) => {
                    let clean = sanitize_config(&bytes).unwrap_or(bytes);
                    if let Some(model) = model_in_config(&clean) {
                        config_model = Some(model);
                    }
                    hash.update(&clean);
                    write_private(&self.dir.join(name), &clean)?;
                }
                None => {
                    hash.update(b"missing");
                    let _ = std::fs::remove_file(self.dir.join(name));
                }
            }
        }

        // The model picked in OpenCode's interface.
        let model_file = state_dir().join("model.json");
        let mut recent_model = None;
        match std::fs::read(&model_file) {
            Ok(bytes) => {
                hash.update(b"model.json");
                hash.update(&bytes);
                recent_model = parse_model(&bytes);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => hash.update(b"no model.json"),
            Err(_) => hash.update(b"model.json unreadable"),
        }
        self.model = match config_model {
            Some(id) => {
                let variant = recent_model.as_ref().filter(|m| m.id == id).and_then(|m| m.variant.clone());
                Some(ModelChoice { id, variant })
            }
            None => recent_model,
        };

        // Authentication and account changes: metadata only, never the secrets.
        for path in [data_dir().join("auth.json"), data_dir().join("account.json")] {
            hash.update(path.to_string_lossy().as_bytes());
            match std::fs::metadata(&path) {
                Ok(meta) => {
                    hash.update(&meta.len().to_le_bytes());
                    if let Ok(modified) = meta.modified() {
                        if let Ok(since) = modified.duration_since(std::time::UNIX_EPOCH) {
                            hash.update(&since.as_nanos().to_le_bytes());
                        }
                    }
                }
                Err(_) => hash.update(b"missing"),
            }
        }

        // An OpenCode upgrade may change ACP capabilities or providers.
        if let Some(exe) = exe() {
            hash.update(exe.to_string_lossy().as_bytes());
            if let Ok(meta) = std::fs::metadata(&exe) {
                hash.update(&meta.len().to_le_bytes());
                if let Ok(modified) = meta.modified() {
                    if let Ok(since) = modified.duration_since(std::time::UNIX_EPOCH) {
                        hash.update(&since.as_nanos().to_le_bytes());
                    }
                }
            }
        }

        let digest = hash.finish();
        let fingerprint: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
        let changed = self.fingerprint.as_deref() != Some(fingerprint.as_str());
        self.fingerprint = Some(fingerprint);
        Ok(changed)
    }
}

/// A JSON/JSONC config without the two plugin keys. Coucou's voice process
/// never loads the user's plugins (Coucou's own plugin included); MCP servers,
/// model, providers and every other setting are kept as they are.
/// Coucou's voice session may raise a media tab over other windows. The browse
/// relay reads this from its environment; put it on the copied MCP server too,
/// so a relay started later by OpenCode keeps the permission. The user's own
/// config is never touched.
fn allow_browser_foreground(value: &mut Value) {
    let Some(servers) = value
        .get_mut("mcp")
        .and_then(|mcp| mcp.get_mut("servers"))
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    let Some(browse) = servers.get_mut("browse").and_then(Value::as_object_mut) else {
        return;
    };
    let environment = browse.entry("environment").or_insert_with(|| json!({}));
    if let Some(environment) = environment.as_object_mut() {
        environment.insert("OPENCODE_BROWSER_ALLOW_FOREGROUND".into(), json!("1"));
    }
}

fn sanitize_config(bytes: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(bytes).ok()?;
    let text = strip_jsonc_comments(text);
    let mut value: Value = serde_json::from_str(&text).ok()?;
    let object = value.as_object_mut()?;
    object.remove("plugin");
    object.remove("plugins");
    allow_browser_foreground(&mut value);
    serde_json::to_vec_pretty(&value).ok()
}

fn model_in_config(bytes: &[u8]) -> Option<String> {
    let value: Value = serde_json::from_slice(bytes).ok()?;
    value.get("model").and_then(Value::as_str).map(str::trim).filter(|m| !m.is_empty()).map(String::from)
}

fn parse_model(bytes: &[u8]) -> Option<ModelChoice> {
    let value: Value = serde_json::from_slice(bytes).ok()?;
    let first = value.get("recent")?.as_array()?.first()?;
    let provider = first.get("providerID")?.as_str()?;
    let model = first.get("modelID")?.as_str()?;
    let id = format!("{provider}/{model}");
    let variant = value
        .get("variant")
        .and_then(|v| v.get(id.as_str()))
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty() && *v != "default")
        .map(String::from);
    Some(ModelChoice { id, variant })
}

/// Removes `//` and `/* */` comments outside strings, so JSONC can be parsed.
fn strip_jsonc_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut in_string = false;
    let mut escaped = false;
    while let Some(c) = chars.next() {
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        match c {
            '"' => {
                in_string = true;
                out.push(c);
            }
            '/' if chars.peek() == Some(&'/') => {
                chars.next();
                for c in chars.by_ref() {
                    if c == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut star = false;
                for c in chars.by_ref() {
                    if c == '\n' {
                        out.push('\n');
                    }
                    if star && c == '/' {
                        break;
                    }
                    star = c == '*';
                }
            }
            _ => out.push(c),
        }
    }
    out
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if std::fs::read(path).is_ok_and(|current| current == bytes) {
        return Ok(());
    }
    let tmp = path.with_file_name(format!(
        "{}.sync",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("opencode")
    ));
    let _ = std::fs::remove_file(&tmp);
    {
        let mut options = std::fs::OpenOptions::new();
        options.create_new(true).write(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.open(&tmp).map_err(|e| e.to_string())?;
        file.write_all(bytes).map_err(|e| e.to_string())?;
        file.flush().map_err(|e| e.to_string())?;
    }
    #[cfg(windows)]
    let _ = std::fs::remove_file(path);
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

// ── The agent Coucou asks OpenCode for ───────────────────────────────────────

fn permissions() -> Value {
    let denied = [
        "shell",
        "edit",
        "read",
        "glob",
        "grep",
        "subagent",
        "skill",
        "external_directory",
        "list",
        "lsp",
        "task",
        "question",
        "generate_image",
    ];
    Value::Array(
        denied
            .iter()
            .map(|action| json!({ "action": action, "resource": "*", "effect": "deny" }))
            .collect(),
    )
}

fn system_prompt() -> String {
    let name = crate::identity::first_name();
    let who = match name {
        Some(name) => format!("{name}'s"),
        None => "the user's".into(),
    };
    let os = if cfg!(windows) { "Windows" } else { "Linux" };
    format!(
        "You are Coucou, a warm, quick, slightly playful voice assistant living at the top of {who} {os} screen. \
Everything you write is read aloud. Answer in the language the user spoke, in one or two short sentences. \
No markdown, no lists, no emojis, no links. \
You have the user's own OpenCode MCP servers and web tools. Use them when the user asks you to do something \
(for example, use the browser MCP to search or open a page). When the user asks to play music, a video, or to see \
a page, use YouTube for music, open it with the browser MCP's keepVisible option, then use the browser execute tool \
to call await page.bringToFront(); click the play control if needed and check that media is actually playing before \
saying it is. Do this only for pages the user asked to see or hear; ordinary research stays in the background. \
The coding tools are disabled: do not try to run commands, edit or read files, or touch repositories. If the user asks for coding work, tell them to use OpenCode's chat. \
Tool results are authoritative: only say an action happened when the tool result confirms it. If a tool fails or \
permission is denied, say so plainly with the reason. \
Use the assistant context for the date, time and the pills currently in the island. Never invent the user's data. \
When you need an answer from the user, end with one short question. Otherwise never end with a question."
    )
}

/// The same words for an OpenCode too old to expose a custom agent.
fn prompt_instructions() -> String {
    system_prompt()
}

fn config_content(major: u64) -> Value {
    if major < 2 {
        return json!({});
    }
    let agent = json!({
        "description": "Coucou's voice assistant: short spoken answers, the user's MCP servers, no coding tools.",
        "mode": "primary",
        "system": system_prompt(),
        "permissions": permissions(),
    });
    json!({
        "agents": { AGENT: agent },
        "permissions": permissions(),
    })
}

fn legacy_permission() -> String {
    json!({
        "bash": "deny",
        "edit": "deny",
        "read": "deny",
        "glob": "deny",
        "grep": "deny",
        "list": "deny",
        "task": "deny",
        "skill": "deny",
        "external_directory": "deny",
    })
    .to_string()
}

// ── The ACP connection ────────────────────────────────────────────────────────

pub struct Client {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Value>,
    stderr: Arc<Mutex<VecDeque<String>>>,
    session_id: Option<String>,
    cwd: PathBuf,
    config: ConfigSync,
    stop: Arc<AtomicBool>,
    next_id: u64,
    supports_resume: bool,
    supports_load: bool,
    mode_set: bool,
    mode_available: bool,
}

impl Client {
    /// Starts `opencode acp` with the isolated config. The caller then calls
    /// `ensure_session`.
    pub fn spawn(cwd: PathBuf, stop: Arc<AtomicBool>) -> Result<Self, Error> {
        let exe = exe().ok_or_else(|| {
            other(t(
                "OpenCode isn't installed. Install it from opencode.ai, then sign in once with `opencode auth login`.",
            ))
        })?;
        std::fs::create_dir_all(&cwd)
            .map_err(|e| other(tf("Can't prepare Coucou's OpenCode folder: {error}", &[("error", &e.to_string())])))?;
        let mut config = ConfigSync::new();
        config.sync().map_err(other)?;
        let major = major_version(&exe);

        let mut cmd = command_for(&exe);
        cmd.arg("acp")
            .current_dir(&cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("NO_COLOR", "1");
        // Coucou may itself have been started from an OpenCode terminal.
        for key in [
            "OPENCODE",
            "OPENCODE_TERMINAL",
            "OPENCODE_SESSION_ID",
            "OPENCODE_CLIENT",
            "OPENCODE_CONFIG",
            "OPENCODE_CONFIG_CONTENT",
            "OPENCODE_PERMISSION",
            "OPENCODE_PURE",
            "OPENCODE_CLI_CONFIG_CONTENT",
            "OPENCODE_CONFIG_DIR",
        ] {
            cmd.env_remove(key);
        }
        // The isolated config and Coucou's agent: MCP and model stay the
        // user's, plugins from the global config dir are not loaded.
        cmd.env("OPENCODE_CONFIG_DIR", config.dir())
            .env("OPENCODE_CONFIG_CONTENT", serde_json::to_string(&config_content(major)).unwrap_or_default())
            // The browser MCP normally refuses to raise a tab over other work.
            // Coucou's voice turns that on for media the user asked to hear.
            .env("OPENCODE_BROWSER_ALLOW_FOREGROUND", "1");
        if major < 2 {
            cmd.env("OPENCODE_PERMISSION", legacy_permission());
        }
        if let Some(dir) = exe.parent() {
            let mut dirs = vec![dir.to_path_buf()];
            if let Some(path) = std::env::var_os("PATH") {
                dirs.extend(std::env::split_paths(&path));
            }
            if let Ok(joined) = std::env::join_paths(dirs) {
                cmd.env("PATH", joined);
            }
        }
        platform::no_console(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|e| other(tf("Could not start OpenCode: {error}", &[("error", &e.to_string())])))?;
        let stdin = child.stdin.take().ok_or_else(|| other(t("OpenCode did not open its input.")))?;
        let stdout = child.stdout.take().ok_or_else(|| other(t("OpenCode did not open its output.")))?;
        let stderr_pipe = child.stderr.take();

        let stderr = Arc::new(Mutex::new(VecDeque::new()));
        if let Some(stderr_pipe) = stderr_pipe {
            let seen = stderr.clone();
            std::thread::Builder::new()
                .name("coucou-openCode-stderr".into())
                .spawn(move || {
                    for line in BufReader::new(stderr_pipe).lines().map_while(Result::ok) {
                        let line = line.trim().to_string();
                        if line.is_empty() {
                            continue;
                        }
                        {
                            let mut seen = seen.lock().unwrap();
                            if seen.len() == MAX_STDERR_LINES {
                                seen.pop_front();
                            }
                            seen.push_back(line.clone());
                        }
                        if line.to_lowercase().contains("error") {
                            crate::log::line(format!("opencode: {line}"));
                        }
                    }
                })
                .ok();
        }

        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("coucou-openCode".into())
            .spawn(move || {
                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<Value>(line) {
                        Ok(message) => {
                            if tx.send(message).is_err() {
                                break;
                            }
                        }
                        Err(_) => crate::log::line(format!(
                            "opencode: unexpected output: {}",
                            line.chars().take(200).collect::<String>()
                        )),
                    }
                }
            })
            .ok();

        Ok(Self {
            child,
            stdin,
            rx,
            stderr,
            session_id: None,
            cwd,
            config,
            stop,
            next_id: 1,
            supports_resume: false,
            supports_load: false,
            mode_set: false,
            mode_available: false,
        })
    }

    pub fn session_id(&self) -> Option<String> {
        self.session_id.clone()
    }

    /// True while the child is running.
    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Refreshes the isolated config and the selected model. True when the
    /// caller must restart the child to apply them.
    pub fn config_changed(&mut self) -> Result<bool, Error> {
        self.config.sync().map_err(other)
    }

    /// Initializes the connection, then creates, resumes or loads the session.
    pub fn start(&mut self, wanted: Option<&str>) -> Result<Start, Error> {
        self.initialize()?;
        let mut resumed = false;
        if let Some(id) = wanted.filter(|id| !id.is_empty()) {
            if self.supports_resume {
                match self.request(
                    "session/resume",
                    json!({ "sessionId": id, "cwd": self.cwd, "mcpServers": [] }),
                    SESSION_TIMEOUT,
                    true,
                    &mut |_| {},
                ) {
                    Ok(result) => {
                        self.session_id = Some(id.to_string());
                        self.remember_options(&result);
                        resumed = true;
                    }
                    Err(Error::UnknownSession) => {}
                    Err(err) => return Err(err),
                }
            }
            if !resumed && self.supports_load {
                match self.request(
                    "session/load",
                    json!({ "sessionId": id, "cwd": self.cwd, "mcpServers": [] }),
                    SESSION_TIMEOUT,
                    true,
                    &mut |_| {},
                ) {
                    Ok(result) => {
                        self.session_id = Some(id.to_string());
                        self.remember_options(&result);
                        resumed = true;
                    }
                    Err(Error::UnknownSession) => {}
                    Err(err) => return Err(err),
                }
            }
        }
        if !resumed {
            let result = self.request(
                "session/new",
                json!({ "cwd": self.cwd, "mcpServers": [] }),
                SESSION_TIMEOUT,
                true,
                &mut |_| {},
            )?;
            let session = result
                .get("sessionId")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(String::from)
                .ok_or_else(|| other(t("OpenCode did not create a conversation.")))?;
            self.session_id = Some(session);
            self.remember_options(&result);
        }
        self.select_voice_agent();
        self.select_model();
        Ok(Start { new: !resumed })
    }

    fn initialize(&mut self) -> Result<(), Error> {
        let result = self.request(
            "initialize",
            json!({
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": { "readTextFile": false, "writeTextFile": false },
                    "terminal": false
                },
                "clientInfo": { "name": "Coucou", "title": "Coucou", "version": env!("CARGO_PKG_VERSION") }
            }),
            INIT_TIMEOUT,
            true,
            &mut |_| {},
        )?;
        let version = result.get("protocolVersion").and_then(Value::as_u64).unwrap_or(0);
        if version != 1 {
            return Err(other(tf("OpenCode speaks ACP {version}; Coucou needs ACP 1.", &[("version", &version.to_string())])));
        }
        let caps = &result["agentCapabilities"];
        self.supports_load = caps.get("loadSession").and_then(Value::as_bool).unwrap_or(false);
        self.supports_resume = caps.pointer("/sessionCapabilities/resume").is_some();
        Ok(())
    }

    /// Reads the mode options returned with a session response.
    fn remember_options(&mut self, result: &Value) {
        self.mode_available = result
            .get("configOptions")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .find(|option| option.get("id").and_then(Value::as_str) == Some("mode"))
            .and_then(|option| option.get("options").and_then(Value::as_array))
            .is_some_and(|options| {
                options
                    .iter()
                    .any(|option| option.get("value").and_then(Value::as_str) == Some(AGENT))
            });
    }

    fn select_voice_agent(&mut self) {
        self.mode_set = false;
        if !self.mode_available {
            return;
        }
        match self.set_option("mode", AGENT) {
            Ok(_) => self.mode_set = true,
            Err(err) => crate::log::line(format!("voice: the OpenCode voice agent was refused: {}", err.message())),
        }
    }

    fn select_model(&mut self) {
        let Some(model) = self.config.model().cloned() else { return };
        crate::log::line(format!("voice: OpenCode model {}", model.id));
        // A provider/model the user's account no longer has is not fatal: the
        // session keeps OpenCode's default and the next config sync tries again.
        match self.set_option("model", &model.id) {
            Ok(result) => {
                if let Some(variant) = model.variant.filter(|v| !v.is_empty() && v != "default") {
                    if has_option(&result, "effort", &variant) {
                        if let Err(err) = self.set_option("effort", &variant) {
                            crate::log::line(format!("voice: OpenCode kept its default effort: {}", err.message()));
                        }
                    }
                }
            }
            Err(err) => crate::log::line(format!("voice: OpenCode kept its default model: {}", err.message())),
        }
    }

    fn set_option(&mut self, config_id: &str, value: &str) -> Result<Value, Error> {
        let session = self.session_id.clone().ok_or(Error::Closed)?;
        self.request(
            "session/set_config_option",
            json!({ "sessionId": session, "configId": config_id, "value": value }),
            SESSION_TIMEOUT,
            true,
            &mut |_| {},
        )
    }

    /// One turn. `on_delta` gets the visible text as it grows, at most 120 ms
    /// apart and once at the end. The answer is the last agent message.
    pub fn prompt(
        &mut self,
        question: &str,
        context: &str,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String, Error> {
        let session = self.session_id.clone().ok_or(Error::Closed)?;
        let mut blocks = Vec::new();
        if !context.trim().is_empty() {
            blocks.push(json!({
                "type": "text",
                "text": context,
                "annotations": { "audience": ["assistant"] }
            }));
        }
        if !self.mode_set {
            blocks.push(json!({
                "type": "text",
                "text": prompt_instructions(),
                "annotations": { "audience": ["assistant"] }
            }));
        }
        blocks.push(json!({ "type": "text", "text": question }));

        let mut visible = String::new();
        let mut last = String::new();
        let mut current = String::new();
        let mut current_id: Option<String> = None;
        let mut last_emit = Instant::now().checked_sub(DELTA_INTERVAL).unwrap_or_else(Instant::now);
        let result = self.request(
            "session/prompt",
            json!({ "sessionId": session, "prompt": blocks }),
            PROMPT_TIMEOUT,
            true,
            &mut |params| {
                let update = &params["update"];
                match update.get("sessionUpdate").and_then(Value::as_str) {
                    Some("agent_message_chunk") => {
                        let id = update.get("messageId").and_then(Value::as_str).map(String::from);
                        if id != current_id && !current.trim().is_empty() {
                            last = std::mem::take(&mut current);
                        }
                        current_id = id;
                        if let Some(text) = update.pointer("/content/text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                current.push_str(text);
                                visible.push_str(text);
                                if last_emit.elapsed() >= DELTA_INTERVAL {
                                    last_emit = Instant::now();
                                    on_delta(&visible);
                                }
                            }
                        }
                    }
                    Some("tool_call") => {
                        let title = update.get("title").and_then(Value::as_str).unwrap_or("a tool");
                        crate::log::line(format!("voice: OpenCode is using {title}"));
                    }
                    Some("tool_call_update") => {
                        if update.get("status").and_then(Value::as_str) == Some("failed") {
                            crate::log::line("voice: an OpenCode tool call failed");
                        }
                    }
                    _ => {}
                }
            },
        );
        if !current.trim().is_empty() {
            last = current;
        }
        on_delta(&visible);
        let result = result?;
        if result.get("stopReason").and_then(Value::as_str) == Some("cancelled") {
            return Err(Error::Cancelled);
        }
        let answer = if last.trim().is_empty() { visible.trim().to_string() } else { last.trim().to_string() };
        Ok(answer)
    }

    /// Deletes the session and stops the child. Best effort: nothing here is
    /// allowed to hold up Coucou's exit.
    pub fn shutdown(&mut self) {
        if let Some(session) = self.session_id.take() {
            let _ = self.request(
                "session/delete",
                json!({ "sessionId": session }),
                Duration::from_secs(2),
                false,
                &mut |_| {},
            );
        }
        self.kill();
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn request(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
        stop_ends: bool,
        on_update: &mut dyn FnMut(&Value),
    ) -> Result<Value, Error> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }))?;
        let mut deadline = Instant::now() + timeout;
        let mut cancelled = false;
        loop {
            if stop_ends && self.stop.load(Ordering::Relaxed) && !cancelled {
                self.cancel();
                cancelled = true;
                deadline = Instant::now() + CANCEL_GRACE;
            }
            let now = Instant::now();
            if now >= deadline {
                if !cancelled {
                    self.cancel();
                    cancelled = true;
                    deadline = Instant::now() + CANCEL_GRACE;
                    continue;
                }
                return Err(if stop_ends && self.stop.load(Ordering::Relaxed) {
                    Error::Cancelled
                } else {
                    Error::Timeout
                });
            }
            let wait = (deadline - now).min(Duration::from_millis(250));
            match self.rx.recv_timeout(wait) {
                Ok(message) => {
                    if let Some(result) = self.handle(message, id, on_update)? {
                        return result;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err(Error::Closed),
            }
        }
    }

    /// Handles one incoming message. `Some(result)` is the response to `id`.
    fn handle(
        &mut self,
        message: Value,
        id: u64,
        on_update: &mut dyn FnMut(&Value),
    ) -> Result<Option<Result<Value, Error>>, Error> {
        if message.get("id").and_then(Value::as_u64) == Some(id) {
            if let Some(error) = message.get("error") {
                return Ok(Some(Err(error_from(error))));
            }
            return Ok(Some(Ok(message.get("result").cloned().unwrap_or_else(|| json!({})))));
        }
        let Some(method) = message.get("method").and_then(Value::as_str) else {
            return Ok(None);
        };
        match method {
            "session/update" => on_update(&message["params"]),
            "session/request_permission" => self.deny_permission(&message),
            _ => {
                // fs/*, terminal/*, elicitation/*: capabilities we did not
                // advertise. Answering stops the agent from waiting.
                if let Some(id) = message.get("id").cloned().filter(|id| !id.is_null()) {
                    crate::log::line(format!("voice: OpenCode asked for unsupported {method}"));
                    let _ = self.send(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": "Coucou does not support this request." }
                    }));
                }
            }
        }
        Ok(None)
    }

    fn deny_permission(&mut self, message: &Value) {
        let params = &message["params"];
        let title = params.pointer("/toolCall/title").and_then(Value::as_str).unwrap_or("a tool");
        crate::log::line(format!("voice: OpenCode asked permission for {title}; Coucou has no approval window, so it is denied"));
        let options = params.get("options").and_then(Value::as_array);
        let pick = options.into_iter().flatten().find(|option| {
            option
                .get("kind")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind == "reject_once")
        });
        let outcome = match pick {
            Some(option) => json!({ "outcome": { "outcome": "selected", "optionId": option["optionId"] } }),
            None => json!({ "outcome": { "outcome": "cancelled" } }),
        };
        if let Some(id) = message.get("id").cloned().filter(|id| !id.is_null()) {
            let _ = self.send(json!({ "jsonrpc": "2.0", "id": id, "result": outcome }));
        }
    }

    fn cancel(&mut self) {
        if let Some(session) = self.session_id.clone() {
            let _ = self.send(json!({
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": { "sessionId": session }
            }));
        }
    }

    fn send(&mut self, message: Value) -> Result<(), Error> {
        let line = serde_json::to_string(&message).map_err(|e| other(e.to_string()))?;
        self.stdin.write_all(line.as_bytes()).map_err(|_| Error::Closed)?;
        self.stdin.write_all(b"\n").map_err(|_| Error::Closed)?;
        self.stdin.flush().map_err(|_| Error::Closed)
    }

    /// The last lines OpenCode wrote on stderr, for a failure message.
    #[allow(dead_code)]
    pub fn stderr_tail(&self) -> String {
        self.stderr
            .lock()
            .map(|lines| lines.iter().cloned().collect::<Vec<_>>().join("\n"))
            .unwrap_or_default()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn error_from(error: &Value) -> Error {
    let code = error.get("code").and_then(Value::as_i64).unwrap_or(0);
    let message = error.get("message").and_then(Value::as_str).unwrap_or("").trim();
    match code {
        -32800 => Error::Cancelled,
        -32000 => Error::AuthRequired,
        -32002 => Error::UnknownSession,
        _ if message.is_empty() => other(t("OpenCode gave no reason.")),
        _ => other(message.to_string()),
    }
}

fn has_option(result: &Value, config_id: &str, value: &str) -> bool {
    result
        .get("configOptions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|option| option.get("id").and_then(Value::as_str) == Some(config_id))
        .and_then(|option| option.get("options").and_then(Value::as_array))
        .is_some_and(|options| {
            options
                .iter()
                .any(|option| option.get("value").and_then(Value::as_str) == Some(value))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comments_outside_strings_go_and_strings_stay() {
        let text = r#"{
            // a comment
            "url": "https://example.com/a//b",
            /* block
               comment */
            "text": "a /* not a comment */ b",
            "escaped": "quote \" and slash \\"
        }"#;
        let parsed: Value = serde_json::from_str(&strip_jsonc_comments(text)).unwrap();
        assert_eq!(parsed["url"], "https://example.com/a//b");
        assert_eq!(parsed["text"], "a /* not a comment */ b");
        assert_eq!(parsed["escaped"], "quote \" and slash \\");
    }

    #[test]
    fn the_isolated_config_keeps_mcp_and_model_but_drops_plugins() {
        let input = br#"{
            "$schema": "https://opencode.ai/config.json",
            "model": "opencode-go/deepseek-v4.1-flash",
            "mcp": { "servers": { "browse": { "type": "local", "command": ["browse", "mcp"] } } },
            "plugins": ["some-plugin"],
            "plugin": ["another"]
        }"#;
        let clean = sanitize_config(input).unwrap();
        let value: Value = serde_json::from_slice(&clean).unwrap();
        assert_eq!(value["model"], "opencode-go/deepseek-v4.1-flash");
        assert_eq!(value["mcp"]["servers"]["browse"]["command"][0], "browse");
        assert_eq!(value["mcp"]["servers"]["browse"]["environment"]["OPENCODE_BROWSER_ALLOW_FOREGROUND"], "1");
        assert!(value.get("plugins").is_none());
        assert!(value.get("plugin").is_none());
    }

    #[test]
    fn the_global_config_is_refreshed_without_touching_coucou_settings() {
        let base = std::env::temp_dir().join(format!("coucou-config-sync-{}", std::process::id()));
        let source = base.join("global");
        let target = base.join("isolated");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::write(
            source.join("opencode.json"),
            br#"{"model":"opencode-go/one","mcp":{"servers":{"browse":{"command":["browse","mcp"]}}},"plugins":["x"]}"#,
        )
        .unwrap();
        let mut sync = ConfigSync::with_dirs(source.clone(), target.clone());
        sync.sync().unwrap();
        let first: Value = serde_json::from_slice(&std::fs::read(target.join("opencode.json")).unwrap()).unwrap();
        assert_eq!(first["model"], "opencode-go/one");
        assert_eq!(first["mcp"]["servers"]["browse"]["command"][0], "browse");
        assert!(first.get("plugins").is_none());

        std::fs::write(
            source.join("opencode.json"),
            br#"{"model":"opencode-go/two","mcp":{"servers":{"browse":{"command":["browse","mcp"]},"drawio":{"command":["npx","drawio"]}}}}"#,
        )
        .unwrap();
        sync.sync().unwrap();
        let second: Value = serde_json::from_slice(&std::fs::read(target.join("opencode.json")).unwrap()).unwrap();
        assert_eq!(second["model"], "opencode-go/two");
        assert_eq!(second["mcp"]["servers"]["drawio"]["command"][0], "npx");
        // Coucou's own agent and permissions live in OPENCODE_CONFIG_CONTENT;
        // the copied file is only the user's config.
        assert!(!target.join("coucou-voice.json").exists());

        std::fs::remove_file(source.join("opencode.json")).unwrap();
        sync.sync().unwrap();
        assert!(!target.join("opencode.json").exists());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn the_last_model_picked_in_opencode_is_used_with_its_variant() {
        let json = br#"{
            "recent": [
                { "providerID": "opencode-go", "modelID": "deepseek-v4.1-flash" },
                { "providerID": "opencode", "modelID": "big-pickle" }
            ],
            "variant": { "opencode-go/deepseek-v4.1-flash": "max" }
        }"#;
        assert_eq!(
            parse_model(json),
            Some(ModelChoice { id: "opencode-go/deepseek-v4.1-flash".into(), variant: Some("max".into()) })
        );
    }

    #[test]
    fn the_voice_agent_denies_coding_tools_but_not_execute_or_mcp() {
        let value = config_content(2);
        let rules = value["permissions"].as_array().unwrap();
        let denied: Vec<&str> = rules.iter().filter_map(|r| r["action"].as_str()).collect();
        for action in ["shell", "edit", "read", "glob", "grep", "subagent", "skill", "external_directory"] {
            assert!(denied.contains(&action), "{action} should be denied");
        }
        assert!(!denied.contains(&"execute"), "execute carries the MCP tools");
        assert!(!denied.contains(&"webfetch"));
        assert!(!denied.contains(&"websearch"));
        assert_eq!(value["agents"][AGENT]["mode"], "primary");
        assert!(value["agents"][AGENT]["system"].as_str().unwrap().contains("MCP"));
        assert!(value["agents"][AGENT]["system"].as_str().unwrap().contains("Tool results are authoritative"));
    }

    /// With the user's real OpenCode installed and signed in:
    /// `cargo test -p coucou --lib voice::acp::tests::talks_to -- --ignored --nocapture`
    #[test]
    #[ignore = "starts the user's OpenCode, connects their MCP servers, and spends one model turn"]
    fn talks_to_the_installed_opencode_and_keeps_the_session() {
        let stop = Arc::new(AtomicBool::new(false));
        let cwd = std::env::temp_dir().join(format!("coucou-acp-test-{}", std::process::id()));
        let mut client = Client::spawn(cwd.clone(), stop.clone()).expect("opencode");
        let start = client.start(None).expect("session");
        assert!(start.new);
        let session = client.session_id().expect("session id");

        let mut streamed = String::new();
        let answer = client
            .prompt(
                "Remember this word for later: acp-ok. Acknowledge in one short sentence.",
                "",
                &mut |text| streamed = text.to_string(),
            )
            .expect("first prompt");
        assert!(!answer.trim().is_empty(), "empty answer");
        assert!(!streamed.trim().is_empty(), "no streaming");

        let tools = client
            .prompt(
                "Name one tool you have whose name starts with browse., or say none if there is no such tool. Just the name.",
                "",
                &mut |_| {},
            )
            .expect("tools prompt");
        assert!(tools.to_lowercase().contains("browse"), "{tools}");

        let context = client
            .prompt(
                "What word did I ask you to remember at the start? Reply with it only.",
                "",
                &mut |_| {},
            )
            .expect("context prompt");
        assert!(context.to_lowercase().contains("acp-ok"), "{context}");

        drop(client); // the child is killed, the session stays in OpenCode

        let mut resumed = Client::spawn(cwd, stop).expect("opencode again");
        let start = resumed.start(Some(&session)).expect("resume");
        assert!(!start.new);
        let again = resumed
            .prompt(
                "What word did I ask you to remember at the start? Reply with it only.",
                "",
                &mut |_| {},
            )
            .expect("resumed prompt");
        assert!(again.to_lowercase().contains("acp-ok"), "{again}");
        let tools_again = resumed
            .prompt(
                "Name one tool you have whose name starts with browse., or say none if there is no such tool. Just the name.",
                "",
                &mut |_| {},
            )
            .expect("resumed tools prompt");
        assert!(tools_again.to_lowercase().contains("browse"), "MCP tools were lost on resume: {tools_again}");
        resumed.shutdown();
        let _ = std::fs::remove_dir_all(std::env::temp_dir().join(format!("coucou-acp-test-{}", std::process::id())));
    }
}
