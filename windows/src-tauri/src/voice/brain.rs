// « OK Coucou »'s brain, on the user's own OpenCode. The conversation lives in
// one persistent ACP session (acp.rs); Coucou only sends what Parakeet heard
// and reads the streamed answer. No Claude key is involved.
//
// The session is resumed after a crash. If OpenCode has forgotten it, the few
// earlier turns kept here are sent as context to the replacement session, so a
// short conversation is not lost.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde_json::json;
use tauri::AppHandle;

use super::acp::{self, Client};
use crate::i18n::t;

const HISTORY_TURNS: usize = 4;
const HISTORY_CHARS: usize = 2_000;

pub struct Brain {
    client: Option<Client>,
    /// The ACP session to resume after a crash or a config reload.
    session: Option<String>,
    /// The last question/answer pairs, only used if OpenCode loses the session.
    history: VecDeque<(String, String)>,
    cwd: PathBuf,
    stop: Arc<AtomicBool>,
    /// The current session was created, not resumed: send the fallback history.
    fresh: bool,
}

pub struct Reply {
    pub text: String,
}

impl Brain {
    pub fn new(stop: Arc<AtomicBool>) -> Self {
        Self {
            client: None,
            session: None,
            history: VecDeque::new(),
            cwd: crate::settings::local_dir().join("opencode-voice").join("cwd"),
            stop,
            fresh: true,
        }
    }

    /// Sends one transcribed question to OpenCode. `on_partial` receives the
    /// visible answer as it grows, so the pill can follow along.
    pub fn respond(
        &mut self,
        app: &AppHandle,
        transcript: &str,
        on_partial: &mut dyn FnMut(&str),
    ) -> Result<Reply, String> {
        let question = transcript.trim();
        if question.is_empty() {
            return Err(t("Coucou heard nothing."));
        }
        let pills = super::ask_island(app, "pills", json!({ "action": "list" })).unwrap_or_default();
        let context = context(&pills, self.fresh, &self.history);
        let mut retried = false;
        loop {
            let client = self.ensure_client()?;
            match client.prompt(question, &context, on_partial) {
                Ok(text) => {
                    let text = spoken_text(&text);
                    if text.is_empty() {
                        return Err(t("OpenCode didn't answer."));
                    }
                    self.remember(question, &text);
                    self.fresh = false;
                    return Ok(Reply { text });
                }
                Err(acp::Error::UnknownSession) if !retried => {
                    crate::log::line("voice: OpenCode lost the session; starting a new one");
                    retried = true;
                    self.session = None;
                    self.client = None;
                    self.fresh = true;
                    continue;
                }
                Err(acp::Error::Cancelled) => return Err(acp::Error::Cancelled.message()),
                Err(err) => {
                    let message = err.message();
                    if matches!(err, acp::Error::Closed | acp::Error::Timeout) {
                        self.client = None;
                    }
                    return Err(message);
                }
            }
        }
    }

    /// The live client, resumed if it died, restarted if the global OpenCode
    /// config changed. A restart resumes the same ACP session.
    fn ensure_client(&mut self) -> Result<&mut Client, String> {
        let mut restart = false;
        let mut usable = false;
        if let Some(client) = self.client.as_mut() {
            if client.alive() {
                match client.config_changed() {
                    Ok(true) => {
                        crate::log::line("voice: OpenCode configuration changed; reconnecting");
                        restart = true;
                    }
                    Ok(false) => usable = true,
                    Err(err) => return Err(err.message()),
                }
            } else {
                restart = true;
            }
        }
        if !usable {
            if restart || self.client.is_some() {
                self.client = None;
            }
            let mut client = Client::spawn(self.cwd.clone(), self.stop.clone()).map_err(|e| e.message())?;
            let start = client.start(self.session.as_deref()).map_err(|e| e.message())?;
            self.session = client.session_id();
            self.fresh = start.new;
            self.client = Some(client);
        }
        Ok(self.client.as_mut().expect("the client is there"))
    }

    fn remember(&mut self, question: &str, answer: &str) {
        self.history.push_back((question.to_string(), answer.to_string()));
        while self.history.len() > HISTORY_TURNS {
            self.history.pop_front();
        }
        while self.history.iter().map(|(q, a)| q.len() + a.len()).sum::<usize>() > HISTORY_CHARS {
            if self.history.len() <= 1 {
                break;
            }
            self.history.pop_front();
        }
    }
}

impl Drop for Brain {
    fn drop(&mut self) {
        if let Some(client) = &mut self.client {
            client.shutdown();
        }
    }
}

/// The date, time, pills and (only for a replacement session) the earlier
/// turns. Sent as assistant-only context so it never enters the user's message.
fn context(pills: &str, fresh: bool, history: &VecDeque<(String, String)>) -> String {
    let t = crate::platform::local_time();
    let os = if cfg!(windows) { "Windows" } else { "Linux" };
    let mut out = format!(
        "It is {:04}-{:02}-{:02} {:02}:{:02} on the user's {os} computer. The island currently shows: {}.",
        t.year,
        t.month,
        t.day,
        t.hour,
        t.minute,
        if pills.trim().is_empty() { "nothing" } else { pills.trim() }
    );
    if fresh && !history.is_empty() {
        out.push_str("\nThe conversation so far (Coucou's earlier answers):");
        for (question, answer) in history {
            out.push_str(&format!("\nUser: {question}\nCoucou: {answer}"));
        }
    }
    out
}

/// What Coucou says aloud: markdown and citations left out.
pub fn spoken_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut skip = 0;
    for c in text.chars() {
        match c {
            '[' => skip += 1,
            ']' if skip > 0 => skip -= 1,
            '*' | '#' | '`' | '_' if skip == 0 => {}
            _ if skip == 0 => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_and_citations_are_not_read_aloud() {
        assert_eq!(spoken_text("**Done** — Stripe [1] is in the island."), "Done — Stripe is in the island.");
        assert_eq!(spoken_text("  Il fait  20 °C à Bordeaux. "), "Il fait 20 °C à Bordeaux.");
    }

    #[test]
    fn older_turns_ride_only_with_a_replacement_session() {
        let mut history = VecDeque::new();
        history.push_back(("Remember 42.".into(), "I will.".into()));
        let resumed = context("GitHub", false, &history);
        assert!(resumed.contains("It is"));
        assert!(!resumed.contains("Remember 42"));
        let replacement = context("GitHub", true, &history);
        assert!(replacement.contains("Remember 42."));
        assert!(replacement.contains("Coucou: I will."));
    }
}
