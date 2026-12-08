// « OK Coucou » on Windows and Linux: say it, then ask anything. Port of the
// Mac's Voice/ (VoiceEngine.swift and its friends).
//
// While it is on, the microphone is open and a cheap energy detector cuts what
// you say into stretches; only a stretch of speech goes to Parakeet, on this
// computer, and only a stretch that starts with « OK Coucou » goes further:
// « Hey » on its own also wakes it. What you said after the wake word goes to
// the user's own OpenCode over ACP (acp.rs),
// never the audio. Mochi shows it all in the pill at the bottom of the screen —
// listening, thinking as the answer streams in, then speaking it with Kokoro,
// the system's voice, or ElevenLabs with the user's key. Tunisian Arabic
// answers stay as text in the island.
//
// It stops listening while you dictate, while a call is recorded and while it
// speaks itself.

pub mod acp;
pub mod brain;
pub mod wake;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter};

use crate::flow::pill;
use crate::speech::{self, audio};

/// What the pill shows of a conversation.
#[derive(Debug, Clone, Serialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct VoiceView {
    /// "listening", "thinking", "speaking".
    pub phase: String,
    /// What you said (after « OK Coucou »).
    pub heard: String,
    /// Coucou's answer.
    pub answer: String,
}

struct Running {
    stop: Arc<AtomicBool>,
    /// The listening thread tells us it has stopped, so quitting can wait for
    /// the OpenCode child to be closed rather than leaving it behind.
    done: mpsc::Receiver<()>,
}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

/// Rust waits on these for the island's answers and the end of speech.
fn pending() -> &'static Mutex<HashMap<u64, mpsc::Sender<String>>> {
    static P: OnceLock<Mutex<HashMap<u64, mpsc::Sender<String>>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Whether « OK Coucou » can run: the English voice model and the user's
/// OpenCode. No API key of Coucou's own is involved.
pub fn requirements_met() -> bool {
    speech::is_ready() && acp::available()
}

/// Starts or stops listening to follow the preference.
pub fn sync(app: &AppHandle) {
    let wanted = crate::flow::get(app).is_some_and(|f| f.store.lock().unwrap().prefs.voice);
    let mut running = RUNNING.lock().unwrap();
    match (wanted && requirements_met(), running.is_some()) {
        (true, false) => {
            let stop = Arc::new(AtomicBool::new(false));
            let app2 = app.clone();
            let stop2 = stop.clone();
            let (done, finished) = mpsc::channel();
            std::thread::Builder::new()
                .name("coucou-voice".into())
                .spawn(move || {
                    run(app2, stop2);
                    let _ = done.send(());
                })
                .ok();
            *running = Some(Running { stop, done: finished });
            speech::preload();
            speech::preload_tts();
            crate::log::line("voice: « OK Coucou » listening");
        }
        (false, true) => {
            if let Some(r) = running.take() {
                r.stop.store(true, Ordering::Relaxed);
            }
            let dictation = crate::flow::get(app).is_some_and(|f| f.store.lock().unwrap().prefs.enabled);
            if !dictation && !crate::notes::is_recording(app) {
                speech::unload();
            }
            speech::shutdown_tts();
            crate::log::line("voice: « OK Coucou » off");
        }
        _ => {}
    }
}

/// Stops listening and waits (briefly) for the OpenCode child to be closed.
/// Called when Coucou quits.
pub fn shutdown() {
    let running = RUNNING.lock().unwrap().take();
    if let Some(running) = running {
        running.stop.store(true, Ordering::Relaxed);
        // A prompt that is in flight gets CANCEL_GRACE to end; quitting waits
        // for it rather than leaving OpenCode behind.
        let _ = running.done.recv_timeout(Duration::from_secs(6));
    }
    speech::shutdown_tts();
}

/// « OK Coucou » is listening (the voice model stays loaded).
pub fn is_listening() -> bool {
    RUNNING.lock().unwrap().is_some()
}

/// Starts again on another microphone.
pub fn restart(app: &AppHandle) {
    match RUNNING.lock().unwrap().take() {
        Some(running) => {
            running.stop.store(true, Ordering::Relaxed);
            let app = app.clone();
            // Do not hold the settings window for a prompt that is ending:
            // wait for the old thread, then start the new one.
            std::thread::Builder::new()
                .name("coucou-voice-restart".into())
                .spawn(move || {
                    let _ = running.done.recv_timeout(Duration::from_secs(6));
                    sync(&app);
                })
                .ok();
        }
        None => sync(app),
    }
}

/// The voice conversation lives in the top island, not in the dictation pill.
fn show(app: &AppHandle, view: Option<VoiceView>) {
    let _ = app.emit_to(crate::island::WINDOW_LABEL, "voice-view", view);
}

enum Mode {
    /// Waiting for « OK Coucou ».
    Wake,
    /// Heard « OK Coucou » alone: what comes next is the question.
    Command { text: String, until: Instant },
    /// Coucou answered: the next turn comes without « OK Coucou ».
    FollowUp { until: Instant },
}

/// How long Coucou keeps listening after the last thing said.
const CONVERSATION_IDLE: Duration = Duration::from_secs(15);
/// Silence that ends a question: 60 frames of 30 ms, so a breath does not
/// cut a long sentence in two.
const QUESTION_HANGOVER: usize = 60;

/// The browse relay refuses `page.bringToFront` unless it was started with
/// this environment variable. Restart it once with the permission; browse
/// keeps its tabs open across a restart. The user asked for media tabs to come
/// to the front, and only the voice prompt calls bringToFront.
fn prepare_browser_foreground() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    let Some(browse) = crate::platform::cli_candidates("browse").into_iter().next() else { return };
    let mut cmd = std::process::Command::new(browse);
    cmd.arg("restart")
        .env("OPENCODE_BROWSER_ALLOW_FOREGROUND", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
    crate::platform::no_console(&mut cmd);
    match cmd.output() {
        Ok(out) if out.status.success() => crate::log::line("voice: browser tabs may come to the front"),
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            crate::log::line(format!("voice: browser relay restart failed: {err}"));
        }
        Err(err) => crate::log::line(format!("voice: browser relay restart failed: {err}")),
    }
}

fn run(app: AppHandle, stop: Arc<AtomicBool>) {
    let mic = crate::flow::get(&app).map(|f| f.store.lock().unwrap().prefs.mic.clone()).unwrap_or_default();
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let capture = audio::Capture::start(audio::Source::Mic(if mic.is_empty() { None } else { Some(mic) }), move |s| {
        let _ = tx.send(s.to_vec());
    });
    let mut capture = match capture {
        Ok(c) => c,
        Err(err) => {
            crate::log::line(format!("voice: microphone: {err}"));
            *RUNNING.lock().unwrap() = None;
            return;
        }
    };
    prepare_browser_foreground();
    let mut vad = wake::Vad::default();
    let mut mode = Mode::Wake;
    let mut brain = brain::Brain::new(stop.clone());
    let mut hide_at: Option<Instant> = None;
    let mut followup_speech = false;
    // Silence for the question that follows « OK Coucou » (flow/hush.rs).
    let mut hush: Option<crate::flow::hush::Guard> = None;
    let quiet = || crate::flow::get(&app).is_some_and(|f| f.store.lock().unwrap().prefs.mute_others);
    while !stop.load(Ordering::Relaxed) {
        // Listening for a question or an answer: the other apps are quiet.
        // In follow-up, only while a question is actually being heard, so the
        // music Coucou just started is not muted during the idle window.
        let asking = matches!(mode, Mode::Command { .. })
            || (matches!(mode, Mode::FollowUp { .. }) && vad.in_speech());
        if asking && hush.is_none() {
            hush = crate::flow::hush::hush(quiet());
        } else if !asking {
            hush = None;
        }
        let chunk = match rx.recv_timeout(Duration::from_millis(300)) {
            Ok(c) => Some(c),
            Err(mpsc::RecvTimeoutError::Timeout) => None,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let now = Instant::now();
        // Keep the follow-up window open while there is speech, and note it
        // when a new burst starts (useful in the log when testing a device).
        let speaking_now = vad.in_speech();
        if matches!(mode, Mode::FollowUp { .. }) && speaking_now && !followup_speech {
            crate::log::line("voice: follow-up hears speech");
        }
        followup_speech = speaking_now;
        // An error message goes away after a while.
        if hide_at.is_some_and(|t| now > t) {
            hide_at = None;
            show(&app, None);
        }
        // Never close while the user is talking: while speech is present, push
        // the 15 s idle deadline forward. Only silence starts the countdown.
        if let Mode::Command { until, .. } | Mode::FollowUp { until } = &mut mode {
            if vad.in_speech() {
                *until = now + CONVERSATION_IDLE;
            }
        }
        let expired = !vad.in_speech()
            && match &mode {
                Mode::Command { until, .. } | Mode::FollowUp { until } => now > *until,
                Mode::Wake => false,
            };
        if expired {
            crate::log::line("voice: follow-up ended after 15 s of silence");
            mode = Mode::Wake;
            vad.hangover = 25;
            followup_speech = false;
            hide_at = None;
            show(&app, None);
        }
        // Dictation and calls have the microphone: Coucou doesn't listen meanwhile.
        if pill::dictating(&app) || crate::notes::is_recording(&app) {
            vad.reset();
            continue;
        }
        let Some(chunk) = chunk else { continue };
        for segment in vad.feed(&chunk) {
            if segment.len() < speech::SAMPLE_RATE as usize * 35 / 100 {
                continue;
            }
            let Some(heard) = speech::transcribe(&segment).map(|t| t.text.trim().to_string()) else { continue };
            if heard.is_empty() {
                continue;
            }
            let question = match &mut mode {
                Mode::Wake => match wake::after_wake(&heard) {
                    Some(rest) => {
                        crate::log::line("voice: wake word heard");
                        hide_at = None;
                        if crate::flow::text::word_count(&rest) >= 2 {
                            Some(rest)
                        } else {
                            show(&app, Some(VoiceView { phase: "listening".into(), heard: rest.clone(), answer: String::new() }));
                            mode = Mode::Command { text: rest, until: now + CONVERSATION_IDLE };
                            // A question may come with pauses in it.
                            vad.hangover = QUESTION_HANGOVER;
                            None
                        }
                    }
                    None => None,
                },
                Mode::Command { text, .. } => {
                    let full = format!("{text} {heard}").trim().to_string();
                    Some(full)
                }
                Mode::FollowUp { .. } => Some(heard),
            };
            let Some(question) = question else { continue };
            mode = Mode::Wake;
            vad.hangover = 25;
            hide_at = None;
            show(&app, Some(VoiceView { phase: "thinking".into(), heard: question.clone(), answer: String::new() }));
            // OpenCode's answer grows in the pill while it writes. With the
            // local voice, speak each finished sentence immediately instead of
            // waiting for the whole answer.
            let output = crate::flow::get(&app)
                .map(|f| f.store.lock().unwrap().prefs.voice_output.clone())
                .unwrap_or_else(|| "system".into());
            let mut speech = if output == "system" { SpeechStream::start(&app) } else { None };
            let mut buffer = SpeechBuffer::default();
            let mut fed = String::new();
            let mut speech_started = false;
            let mut streamed = String::new();
            let reply = brain.respond(&app, &question, &mut |text| {
                if text != streamed {
                    streamed = text.to_string();
                    show(&app, Some(VoiceView {
                        phase: if speech_started { "speaking" } else { "thinking" }.into(),
                        heard: question.clone(),
                        answer: text.to_string(),
                    }));
                }
                if let Some(s) = &speech {
                    if text.starts_with(&fed) && text.len() > fed.len() {
                        for segment in buffer.push(&text[fed.len()..]) {
                            if !has_arabic(&segment) {
                                s.say(segment);
                                speech_started = true;
                            }
                        }
                        fed = text.to_string();
                    }
                }
            });
            let reply = match reply {
                Ok(reply) => reply,
                Err(err) => {
                    finish_speech(speech.take(), &mut buffer, &fed, "");
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    crate::log::line(format!("voice: {err}"));
                    show(&app, Some(VoiceView { phase: "speaking".into(), heard: question, answer: err.clone() }));
                    vad.reset();
                    hide_at = None;
                    mode = Mode::FollowUp { until: Instant::now() + CONVERSATION_IDLE };
                    vad.hangover = QUESTION_HANGOVER;
                    show(&app, Some(VoiceView { phase: "listening".into(), heard: String::new(), answer: err }));
                    continue;
                }
            };
            let answer = reply.text;
            if answer.is_empty() {
                finish_speech(speech.take(), &mut buffer, &fed, "");
                let message = crate::i18n::t("OpenCode didn't answer.");
                show(&app, Some(VoiceView {
                    phase: "speaking".into(),
                    heard: question,
                    answer: message.clone(),
                }));
                vad.reset();
                hide_at = None;
                mode = Mode::FollowUp { until: Instant::now() + CONVERSATION_IDLE };
                vad.hangover = QUESTION_HANGOVER;
                show(&app, Some(VoiceView { phase: "listening".into(), heard: String::new(), answer: message }));
                continue;
            }
            show(&app, Some(VoiceView { phase: "speaking".into(), heard: question.clone(), answer: answer.clone() }));
            if speech.is_some() {
                finish_speech(speech.take(), &mut buffer, &fed, &answer);
            } else {
                speak(&app, &answer);
            }
            vad.reset();
            // Drop what the microphone heard of Coucou's own voice.
            while rx.try_recv().is_ok() {}
            mode = Mode::FollowUp { until: Instant::now() + CONVERSATION_IDLE };
            vad.hangover = QUESTION_HANGOVER;
            hide_at = None;
            crate::log::line("voice: listening for a follow-up");
            show(&app, Some(VoiceView { phase: "listening".into(), heard: String::new(), answer }));
        }
    }
    capture.stop();
    show(&app, None);
}

// ── Speaking ──────────────────────────────────────────────────────────────────

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct Say {
    id: u64,
    text: String,
    lang: Option<&'static str>,
    /// ElevenLabs' MP3 or Kokoro's WAV, base64.
    audio: Option<String>,
    /// "audio/mpeg" for ElevenLabs, "audio/wav" for Kokoro.
    mime: Option<&'static str>,
    gender: String,
}

/// Arabic answers are shown in the island and read by the user; the English
/// voice must not try to pronounce them.
fn has_arabic(text: &str) -> bool {
    text.chars().any(|c| matches!(c as u32, 0x0600..=0x06ff | 0x0750..=0x077f | 0x08a0..=0x08ff | 0xfb50..=0xfdff | 0xfe70..=0xfeff))
}

/// Splits the streaming answer at sentence boundaries, so the first sentence
/// can be spoken while OpenCode is still writing.
#[derive(Default)]
struct SpeechBuffer {
    text: String,
}

impl SpeechBuffer {
    fn push(&mut self, chunk: &str) -> Vec<String> {
        self.text.push_str(chunk);
        self.take(false)
    }

    fn flush(&mut self) -> Vec<String> {
        self.take(true)
    }

    fn take(&mut self, flush: bool) -> Vec<String> {
        let mut out = Vec::new();
        loop {
            let Some(end) = self.next_end(flush) else { break };
            let raw: String = self.text.drain(..end).collect();
            let clean = brain::spoken_text(&raw);
            if !clean.is_empty() {
                out.push(clean);
            }
        }
        out
    }

    fn next_end(&self, flush: bool) -> Option<usize> {
        let mut boundary = None;
        let mut chars = 0;
        for (i, c) in self.text.char_indices() {
            chars += 1;
            if matches!(c, '.' | '!' | '?' | '؛' | '؟' | '\n') {
                let after = self.text[i + c.len_utf8()..].chars().next();
                if chars >= 5 && after.map_or(true, char::is_whitespace) {
                    boundary = Some(i + c.len_utf8());
                    break;
                }
            }
            if chars >= 220 {
                boundary = self.text[..i].rfind(char::is_whitespace).map(|space| space + 1).or(Some(i));
                break;
            }
        }
        if boundary.is_some() {
            return boundary;
        }
        (flush && !self.text.trim().is_empty()).then_some(self.text.len())
    }
}

struct SpeechStream {
    tx: Option<mpsc::Sender<String>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl SpeechStream {
    fn start(app: &AppHandle) -> Option<Self> {
        let (tx, rx) = mpsc::channel::<String>();
        let app = app.clone();
        let worker = match std::thread::Builder::new().name("coucou-speech".into()).spawn(move || {
            while let Ok(text) = rx.recv() {
                if !text.trim().is_empty() {
                    speak(&app, &text);
                }
            }
        }) {
            Ok(worker) => worker,
            Err(err) => {
                crate::log::line(format!("voice: could not start speech: {err}"));
                return None;
            }
        };
        Some(Self { tx: Some(tx), worker: Some(worker) })
    }

    fn say(&self, text: String) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(text);
        }
    }

    fn finish(mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn finish_speech(speech: Option<SpeechStream>, buffer: &mut SpeechBuffer, fed: &str, answer: &str) {
    let Some(speech) = speech else { return };
    if !answer.is_empty() && answer.starts_with(fed) && answer.len() > fed.len() {
        for segment in buffer.push(&answer[fed.len()..]) {
            if !has_arabic(&segment) {
                speech.say(segment);
            }
        }
    }
    for segment in buffer.flush() {
        if !has_arabic(&segment) {
            speech.say(segment);
        }
    }
    speech.finish();
}

/// Says `text` and returns once it is said (or after a sensible time).
fn speak(app: &AppHandle, text: &str) {
    let (output, gender) = crate::flow::get(app)
        .map(|f| {
            let p = &f.store.lock().unwrap().prefs;
            (p.voice_output.clone(), p.voice_gender.clone())
        })
        .unwrap_or_else(|| ("system".into(), "female".into()));
    if output == "off" {
        std::thread::sleep(Duration::from_millis(1500));
        return;
    }
    if has_arabic(text) {
        crate::log::line("voice: Arabic answer, text only");
        return;
    }
    let lang = wake::speech_lang(text);
    let cloud = if output == "elevenlabs" {
        elevenlabs(text, &gender).map(|mp3| (base64(&mp3), Some("audio/mpeg")))
    } else {
        None
    };
    // Kokoro is English only; French is left to the system voice.
    let local = if cloud.is_none() && lang.is_none() {
        crate::speech::tts_say(text).map(|wav| (base64(&wav), Some("audio/wav")))
    } else {
        None
    };
    let (audio, mime) = cloud.or(local).map_or((None, None), |(audio, mime)| {
        crate::log::line(format!("voice: speaking with {}", if mime == Some("audio/wav") { "Kokoro" } else { "ElevenLabs" }));
        (Some(audio), mime)
    });
    if audio.is_none() {
        crate::log::line("voice: no audio, using the system voice");
    }
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let (tx, rx) = mpsc::channel();
    pending().lock().unwrap().insert(id, tx);
    let _ = app.emit_to(crate::island::WINDOW_LABEL, "voice-say", Say { id, text: text.into(), lang, audio, mime, gender });
    let words = crate::flow::text::word_count(text) as u64;
    let _ = rx.recv_timeout(Duration::from_millis(4000 + words * 600));
    pending().lock().unwrap().remove(&id);
}

/// The pill says it has finished speaking (`id`), or the island answers a question.
#[tauri::command]
pub fn voice_done(id: u64, text: Option<String>) {
    if let Some(tx) = pending().lock().unwrap().remove(&id) {
        let _ = tx.send(text.unwrap_or_default());
    }
}

/// Where the webview has no voice (WebKitGTK often): speech-dispatcher or
/// espeak-ng, when installed.
#[tauri::command]
pub async fn voice_say_native(text: String, lang: Option<String>) -> bool {
    tauri::async_runtime::spawn_blocking(move || {
        #[cfg(target_os = "linux")]
        {
            let lang = lang.unwrap_or_default();
            let short = lang.split('-').next().unwrap_or("").to_string();
            if let Some(spd) = crate::platform::find_on_path("spd-say") {
                let mut cmd = std::process::Command::new(spd);
                cmd.arg("-w");
                if !short.is_empty() {
                    cmd.args(["-l", &short]);
                }
                return cmd.arg(&text).status().is_ok_and(|s| s.success());
            }
            if let Some(espeak) = crate::platform::find_on_path("espeak-ng") {
                let mut cmd = std::process::Command::new(espeak);
                if !short.is_empty() {
                    cmd.args(["-v", &short]);
                }
                return cmd.arg(&text).status().is_ok_and(|s| s.success());
            }
            false
        }
        #[cfg(windows)]
        {
            let _ = (text, lang);
            false
        }
    })
    .await
    .unwrap_or(false)
}

/// ElevenLabs' MP3 for `text`, with the user's key; None and the system voice speaks.
fn elevenlabs(text: &str, gender: &str) -> Option<Vec<u8>> {
    let key = crate::secrets::get("elevenlabs-api-key")?;
    tauri::async_runtime::block_on(async {
        let client = reqwest::Client::builder().timeout(Duration::from_secs(10)).build().ok()?;
        let voices: Value = client.get("https://api.elevenlabs.io/v1/voices").header("xi-api-key", &key).send().await.ok()?.json().await.ok()?;
        let voice = pick_voice(voices["voices"].as_array()?, gender)?;
        let response = client
            .post(format!("https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128"))
            .header("xi-api-key", &key)
            .header("accept", "audio/mpeg")
            .json(&json!({ "text": text, "model_id": "eleven_flash_v2_5" }))
            .send()
            .await
            .ok()?;
        if !response.status().is_success() {
            crate::log::line(format!("voice: ElevenLabs {}", response.status()));
            return None;
        }
        Some(response.bytes().await.ok()?.to_vec())
    })
}

/// First English voice of the gender (a young one first for a man); else any
/// voice of the gender; else the first one. Same choice as the Mac.
pub fn pick_voice(voices: &[Value], gender: &str) -> Option<String> {
    let label = |v: &Value, k: &str| v["labels"][k].as_str().unwrap_or("").to_lowercase();
    let english = |v: &Value| {
        let lang = label(v, "language");
        if !lang.is_empty() {
            return lang.starts_with("en");
        }
        let accent = label(v, "accent");
        accent.is_empty() || ["american", "british", "australian", "irish", "english", "us", "uk"].iter().any(|a| accent.contains(a))
    };
    let of_gender: Vec<&Value> = voices.iter().filter(|v| label(v, "gender") == gender).collect();
    let english_ones: Vec<&&Value> = of_gender.iter().filter(|v| english(v)).collect();
    let young = if gender == "male" { english_ones.iter().find(|v| label(v, "age").contains("young")).copied() } else { None };
    let v = young.or_else(|| english_ones.first().copied()).copied().or_else(|| of_gender.first().copied()).or_else(|| voices.first())?;
    v["voice_id"].as_str().map(String::from)
}

fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

// ── The island ────────────────────────────────────────────────────────────────

/// Asks the island what it knows (the pills shown now) and waits for its answer.
pub fn ask_island(app: &AppHandle, kind: &str, input: Value) -> Option<String> {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let (tx, rx) = mpsc::channel();
    pending().lock().unwrap().insert(id, tx);
    let _ = app.emit_to(crate::island::WINDOW_LABEL, "voice-ask", json!({ "id": id, "kind": kind, "input": input }));
    let answer = rx.recv_timeout(Duration::from_secs(5)).ok();
    pending().lock().unwrap().remove(&id);
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(base64(b"Man"), "TWFu");
        assert_eq!(base64(b"Ma"), "TWE=");
        assert_eq!(base64(b"M"), "TQ==");
        assert_eq!(base64(b""), "");
    }

    #[test]
    fn the_voice_is_picked_like_on_the_mac() {
        let voices: Vec<Value> = serde_json::from_str(r#"[
            {"voice_id":"a","labels":{"gender":"male","accent":"american","age":"middle aged"}},
            {"voice_id":"b","labels":{"gender":"male","accent":"british","age":"young"}},
            {"voice_id":"c","labels":{"gender":"female","accent":"american"}},
            {"voice_id":"d","labels":{"gender":"female","language":"fr"}}
        ]"#).unwrap();
        assert_eq!(pick_voice(&voices, "male").as_deref(), Some("b"));
        assert_eq!(pick_voice(&voices, "female").as_deref(), Some("c"));
        assert_eq!(pick_voice(&[], "female"), None);
    }

    #[test]
    fn arabic_answers_are_left_as_text() {
        assert!(!has_arabic("The capital of France is Paris."));
        assert!(has_arabic("عسلامة، شنوة حوالك؟"));
        assert!(has_arabic("Tunisie تونس"));
    }

    #[test]
    fn sentences_are_said_while_the_answer_is_still_writing() {
        let mut buffer = SpeechBuffer::default();
        assert_eq!(buffer.push("The capital of France is Paris. The city"), vec!["The capital of France is Paris."]);
        assert_eq!(buffer.flush(), vec!["The city"]);
    }
}

/// With the models downloaded: `COUCOU_TEST_WAKE_WAV=… cargo test -- --ignored wake_in`.
#[cfg(test)]
mod with_models {
    #[test]
    #[ignore]
    fn hears_the_wake_phrase_in_a_recording() {
        let path = std::env::var("COUCOU_TEST_WAKE_WAV").expect("COUCOU_TEST_WAKE_WAV");
        let bytes = std::fs::read(&path).unwrap();
        let rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let pcm = crate::speech::audio::read_wav(std::path::Path::new(&path)).unwrap();
        let mut r = crate::speech::audio::Resampler::new(rate);
        let mut samples = Vec::new();
        r.process(&pcm, &mut samples);
        // A recording usually ends a moment after the last word; the VAD needs
        // that silence to hand the stretch over.
        samples.resize(samples.len() + crate::speech::SAMPLE_RATE as usize, 0.0);
        let mut vad = super::wake::Vad::default();
        let mut heard = Vec::new();
        for chunk in samples.chunks(1600) {
            for segment in vad.feed(chunk) {
                let text = crate::speech::transcribe(&segment).expect("models").text;
                println!("segment {:.2} s: {text}", segment.len() as f32 / 16_000.0);
                heard.push(super::wake::after_wake(&text));
            }
        }
        println!("{heard:?}");
        assert!(heard.iter().any(|h| h.as_deref().is_some_and(|q| !q.is_empty())));
    }
}
