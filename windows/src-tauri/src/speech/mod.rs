// Speech to text on this computer: NVIDIA's Parakeet TDT 0.6B v2 (English
// only) through sherpa-onnx, and the small models that tell the voices of a
// call apart. The Mac has its own Parakeet engine (ParakeetEngine.swift).
//
// Nothing is downloaded until the user clicks Download in Coucou → Settings.
// The files come from Hugging Face at a pinned revision, are checked against
// their SHA-256 and kept in %LOCALAPPDATA%\Coucou\Models (Windows) or
// ~/.local/share/coucou/Models (Linux). From then on everything runs offline.

pub mod audio;
pub mod vosk;

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::Serialize;
use sherpa_onnx::{
    GenerationConfig, OfflineRecognizer, OfflineRecognizerConfig, OfflineSpeakerDiarization,
    OfflineSpeakerDiarizationConfig, OfflineTransducerModelConfig, OfflineTts, OfflineTtsConfig,
    OfflineTtsKokoroModelConfig,
};
use tauri::{AppHandle, Emitter};

use crate::notes::builder::{TimedWord, Turn};

/// Every model works on 16 kHz mono.
pub const SAMPLE_RATE: u32 = 16_000;

/// Which on-device recognizer is selected ("parakeet" or "tunisian").
static STT_TUNISIAN: AtomicBool = AtomicBool::new(false);

pub fn set_stt(engine: &str) {
    STT_TUNISIAN.store(engine == "tunisian", Ordering::Relaxed);
}

pub fn stt_tunisian() -> bool {
    STT_TUNISIAN.load(Ordering::Relaxed)
}

struct ModelFile {
    name: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
}

/// A set of files downloaded together.
pub struct ModelSet {
    pub id: &'static str,
    files: &'static [ModelFile],
}

impl ModelSet {
    pub fn dir(&self) -> PathBuf {
        models_dir().join(self.id)
    }

    fn path(&self, name: &str) -> String {
        self.dir().join(name).to_string_lossy().to_string()
    }

    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Every file is there with its size (the hash was checked when it came in).
    pub fn is_present(&self) -> bool {
        self.files.iter().all(|f| std::fs::metadata(self.dir().join(f.name)).map(|m| m.len() == f.size).unwrap_or(false))
    }
}

/// Parakeet TDT 0.6B v2, int8: the English-only dictation and calls' words
/// (about 661 MB). The previous multilingual v3 set is only kept until this
/// one is fully downloaded, then deleted.
pub static PARAKEET: ModelSet = ModelSet {
    id: "parakeet-tdt-0.6b-v2-int8",
    files: &[
        ModelFile {
            name: "encoder.int8.onnx",
            url: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/84b478d541cdbf0c296a7ab5f1e20a6f8f998114/encoder.int8.onnx",
            size: 652_282_309,
            sha256: "92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b",
        },
        ModelFile {
            name: "decoder.int8.onnx",
            url: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/84b478d541cdbf0c296a7ab5f1e20a6f8f998114/decoder.int8.onnx",
            size: 7_257_753,
            sha256: "4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41",
        },
        ModelFile {
            name: "joiner.int8.onnx",
            url: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/84b478d541cdbf0c296a7ab5f1e20a6f8f998114/joiner.int8.onnx",
            size: 1_739_080,
            sha256: "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428",
        },
        ModelFile {
            name: "tokens.txt",
            url: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/84b478d541cdbf0c296a7ab5f1e20a6f8f998114/tokens.txt",
            size: 9_384,
            sha256: "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
        },
    ],
};

/// The multilingual model older Coucou builds downloaded. Never loaded; only
/// deleted once v2 is ready, or on the first launch that finds v2 present.
const LEGACY_PARAKEET_ID: &str = "parakeet-tdt-0.6b-v3-int8";

/// pyannote's segmentation and a speaker embedding model: who speaks when, in a
/// call (about 30 MB).
pub static DIARIZER: ModelSet = ModelSet {
    id: "diarizer",
    files: &[
        ModelFile {
            name: "segmentation.int8.onnx",
            url: "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/9403a6902bb58e3d5ae8c7e77c3422de279db2e0/model.int8.onnx",
            size: 1_540_506,
            sha256: "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
        },
        ModelFile {
            name: "embedding.onnx",
            url: "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/0743f301363dec56491a490f6d6cbc9d67f9a3bf/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            size: 28_281_164,
            sha256: "aa3cfc16963a10586a9393f5035d6d6b57e98d358b347f80c2a30bf4f00ceba2",
        },
    ],
};

/// The English voice of « Hey OpenCode »: Kokoro 82M, through the same
/// sherpa-onnx / ONNX Runtime CPU as Parakeet. It uses the system's
/// espeak-ng-data for phonemes, so only the model, voices and tokens are
/// downloaded (about 351 MB). The full-precision model is about twice as fast
/// as the int8 one on this CPU, and sounds better. Bella (sid 1) is the warm
/// female voice.
pub static TTS: ModelSet = ModelSet {
    id: "kokoro-en-v0_19",
    files: &[
        ModelFile {
            name: "model.onnx",
            url: "https://huggingface.co/darkmaniac7/tokforge-assets/resolve/main/kokoro-en-v0_19/model.onnx",
            size: 345_555_491,
            sha256: "10ff414106a038ce7e9e0126c6461e4dc8a86efaa89dc91d2009d69fe635e339",
        },
        ModelFile {
            name: "voices.bin",
            url: "https://huggingface.co/darkmaniac7/tokforge-assets/resolve/main/kokoro-en-v0_19/voices.bin",
            size: 5_755_904,
            sha256: "a372c67b056ef0b695c375d39b99630d23fb07ad4c8d87aa32a19a62fca523ad",
        },
        ModelFile {
            name: "tokens.txt",
            url: "https://huggingface.co/darkmaniac7/tokforge-assets/resolve/main/kokoro-en-v0_19/tokens.txt",
            size: 1_078,
            sha256: "4f31c71282d14af4e926cd12462078fe9d20d00c589e63fe2750a8f56d6d7f7b",
        },
    ],
};

/// Models older Coucou builds downloaded. They are not loaded any more, so
/// they are removed as soon as Coucou starts (or downloads Kokoro).
const LEGACY_TTS_IDS: &[&str] = &[
    "kitten-tts-mini-0.8",
    "vits-piper-en_US-lessac-medium",
    "kokoro-int8-en-v0_19",
];

/// espeak-ng's data directory, in the places distributions put it. Kokoro
/// needs it for phonemes; without it the natural voice falls back to the system
/// one.
pub fn espeak_data_dir() -> Option<PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let mut candidates = vec![
            PathBuf::from("/usr/share/espeak-ng-data"),
            PathBuf::from("/usr/lib/espeak-ng-data"),
            PathBuf::from("/usr/lib64/espeak-ng-data"),
        ];
        for root in ["/usr/lib", "/usr/lib64"] {
            if let Ok(entries) = std::fs::read_dir(root) {
                for entry in entries.flatten() {
                    candidates.push(entry.path().join("espeak-ng-data"));
                }
            }
        }
        candidates.into_iter().find(|path| path.is_dir())
    })
    .clone()
}

pub fn models_dir() -> PathBuf {
    crate::settings::local_dir().join("Models")
}

// ── Download state ────────────────────────────────────────────────────────────

/// What the Settings page shows about the models.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", tag = "state")]
pub enum ModelState {
    Missing,
    Downloading { fraction: f64 },
    Ready,
    Failed { error: String },
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelsStatus {
    pub parakeet: ModelState,
    pub tunisian: ModelState,
    pub tts: ModelState,
    /// Size of the Parakeet + diarizer download in MB.
    pub download_mb: u64,
    /// Size of the Tunisian Vosk download in MB.
    pub tunisian_mb: u64,
    /// Size of the natural voice download in MB.
    pub tts_mb: u64,
}

struct Downloads {
    running: bool,
    fraction: f64,
    error: Option<String>,
}

fn downloads() -> &'static Mutex<Downloads> {
    static D: OnceLock<Mutex<Downloads>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(Downloads { running: false, fraction: 0.0, error: None }))
}

fn tts_downloads() -> &'static Mutex<Downloads> {
    static D: OnceLock<Mutex<Downloads>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(Downloads { running: false, fraction: 0.0, error: None }))
}

fn tunisian_downloads() -> &'static Mutex<Downloads> {
    static D: OnceLock<Mutex<Downloads>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(Downloads { running: false, fraction: 0.0, error: None }))
}

/// Both sets count as one download: dictation and the Notetaker are ready together.
pub fn status() -> ModelsStatus {
    let d = downloads().lock().unwrap();
    let parakeet = if d.running {
        ModelState::Downloading { fraction: d.fraction }
    } else if PARAKEET.is_present() && DIARIZER.is_present() {
        ModelState::Ready
    } else if let Some(error) = &d.error {
        ModelState::Failed { error: error.clone() }
    } else {
        ModelState::Missing
    };
    let v = tunisian_downloads().lock().unwrap();
    let tunisian = if v.running {
        ModelState::Downloading { fraction: v.fraction }
    } else if vosk::ready() {
        ModelState::Ready
    } else if let Some(error) = &v.error {
        ModelState::Failed { error: error.clone() }
    } else {
        ModelState::Missing
    };
    let t = tts_downloads().lock().unwrap();
    let tts = if t.running {
        ModelState::Downloading { fraction: t.fraction }
    } else if TTS.is_present() && espeak_data_dir().is_some() {
        ModelState::Ready
    } else if let Some(error) = &t.error {
        ModelState::Failed { error: error.clone() }
    } else {
        ModelState::Missing
    };
    ModelsStatus {
        parakeet,
        tunisian,
        tts,
        download_mb: (PARAKEET.total_size() + DIARIZER.total_size()) / 1_000_000,
        tunisian_mb: vosk::download_size() / 1_000_000,
        tts_mb: TTS.total_size() / 1_000_000,
    }
}

pub fn is_ready() -> bool {
    if stt_tunisian() {
        vosk::ready()
    } else {
        PARAKEET.is_present()
    }
}

fn emit_status(app: &AppHandle) {
    let _ = app.emit("speech-models", status());
    crate::voice::sync(app);
}

/// Downloads what is missing, with the progress in `speech-models` events.
pub fn download(app: AppHandle) {
    {
        let mut d = downloads().lock().unwrap();
        if d.running {
            return;
        }
        d.running = true;
        d.fraction = 0.0;
        d.error = None;
    }
    emit_status(&app);
    tauri::async_runtime::spawn(async move {
        let result = download_all(&app).await;
        {
            let mut d = downloads().lock().unwrap();
            d.running = false;
            if let Err(err) = &result {
                d.error = Some(err.clone());
            }
        }
        match result {
            Ok(()) => {
                crate::log::line("speech models downloaded");
                remove_legacy_if_replaced();
                preload();
            }
            Err(err) => crate::log::line(format!("speech models download failed: {err}")),
        }
        emit_status(&app);
    });
}

/// Downloads the natural voice (TTS) alone, with progress in `speech-models`.
pub fn download_tts(app: AppHandle) {
    {
        let mut d = tts_downloads().lock().unwrap();
        if d.running {
            return;
        }
        d.running = true;
        d.fraction = 0.0;
        d.error = None;
    }
    emit_status(&app);
    tauri::async_runtime::spawn(async move {
        let result = download_tts_all(&app).await;
        {
            let mut d = tts_downloads().lock().unwrap();
            d.running = false;
            if let Err(err) = &result {
                d.error = Some(err.clone());
            }
        }
        match result {
            Ok(()) => {
                crate::log::line("natural voice downloaded");
                remove_removed_voices();
                preload_tts();
            }
            Err(err) => crate::log::line(format!("natural voice download failed: {err}")),
        }
        emit_status(&app);
    });
}

/// Downloads the Vosk Tunisian model and its runtime, then extracts both.
pub fn download_tunisian(app: AppHandle) {
    {
        let mut d = tunisian_downloads().lock().unwrap();
        if d.running {
            return;
        }
        d.running = true;
        d.fraction = 0.0;
        d.error = None;
    }
    emit_status(&app);
    tauri::async_runtime::spawn(async move {
        let result = download_vosk_all(&app).await;
        {
            let mut d = tunisian_downloads().lock().unwrap();
            d.running = false;
            if let Err(err) = &result {
                d.error = Some(err.clone());
            }
        }
        match result {
            Ok(()) => {
                crate::log::line("Tunisian Vosk model downloaded");
                if stt_tunisian() {
                    vosk::preload();
                }
            }
            Err(err) => crate::log::line(format!("Tunisian Vosk download failed: {err}")),
        }
        emit_status(&app);
    });
}

async fn download_vosk_all(app: &AppHandle) -> Result<(), String> {
    let total = vosk::download_size();
    let dir = models_dir().join(".vosk-download");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(120))
        .user_agent(concat!("Coucou/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| e.to_string())?;
    let mut done: u64 = 0;
    let mut last_emit = Instant::now();
    for (name, url, size, sha) in [
        (vosk::MODEL_ZIP_NAME, vosk::MODEL_ZIP_URL, vosk::MODEL_ZIP_SIZE, vosk::MODEL_ZIP_SHA),
        (vosk::RUNTIME_ZIP_NAME, vosk::RUNTIME_ZIP_URL, vosk::RUNTIME_ZIP_SIZE, vosk::RUNTIME_ZIP_SHA),
    ] {
        let path = dir.join(name);
        let part = dir.join(format!("{name}.part"));
        let mut response = client.get(url).send().await.map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("{name} — HTTP {}", response.status().as_u16()));
        }
        let mut out = std::fs::File::create(&part).map_err(|e| e.to_string())?;
        let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
        let mut got: u64 = 0;
        while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
            out.write_all(&chunk).map_err(|e| e.to_string())?;
            hash.update(&chunk);
            got += chunk.len() as u64;
            if got > size {
                break;
            }
            if last_emit.elapsed() > Duration::from_millis(250) {
                last_emit = Instant::now();
                tunisian_downloads().lock().unwrap().fraction = (done + got) as f64 / total as f64;
                emit_status(app);
            }
        }
        out.flush().map_err(|e| e.to_string())?;
        drop(out);
        let digest = hash.finish();
        let hex: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
        if got != size || hex != sha {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{name}: the file that came in is not the expected one"));
        }
        std::fs::rename(&part, &path).map_err(|e| e.to_string())?;
        done += size;
    }
    vosk::extract_model(&dir.join(vosk::MODEL_ZIP_NAME))?;
    vosk::extract_runtime(&dir.join(vosk::RUNTIME_ZIP_NAME))?;
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// Removes the optional Tunisian STT model and its Vosk runtime.
pub fn remove_tunisian(app: &AppHandle) {
    vosk::unload();
    let _ = std::fs::remove_dir_all(vosk::model_dir());
    let _ = std::fs::remove_dir_all(vosk::runtime_dir());
    tunisian_downloads().lock().unwrap().error = None;
    emit_status(app);
}

/// Deletes the old multilingual model once the English-only v2 set is ready.
/// Called at launch and after a successful download, never while v2 is missing:
/// an offline user keeps what still works until the replacement has arrived.
pub fn cleanup_legacy_model() {
    remove_legacy_if_replaced();
    remove_removed_voices();
}

/// Removes the voices from older builds. They are never loaded again.
fn remove_removed_voices() {
    for id in LEGACY_TTS_IDS {
        let dir = models_dir().join(id);
        if dir.is_dir() {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => crate::log::line(format!("speech: removed the old voice {id}")),
                Err(err) => crate::log::line(format!("speech: could not remove {id}: {err}")),
            }
        }
    }
}

fn remove_legacy_if_replaced() {
    if !PARAKEET.is_present() {
        return;
    }
    let legacy = models_dir().join(LEGACY_PARAKEET_ID);
    if legacy.is_dir() {
        match std::fs::remove_dir_all(&legacy) {
            Ok(()) => crate::log::line("speech: removed the multilingual Parakeet model"),
            Err(err) => crate::log::line(format!("speech: could not remove the multilingual Parakeet model: {err}")),
        }
    }
}

async fn download_all(app: &AppHandle) -> Result<(), String> {
    let total = PARAKEET.total_size() + DIARIZER.total_size();
    let mut done: u64 = 0;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .user_agent(concat!("Coucou/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| e.to_string())?;
    let mut last_emit = Instant::now();
    for set in [&PARAKEET, &DIARIZER] {
        let dir = set.dir();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        for file in set.files {
            let path = dir.join(file.name);
            if std::fs::metadata(&path).map(|m| m.len() == file.size).unwrap_or(false) {
                done += file.size;
                continue;
            }
            let part = dir.join(format!("{}.part", file.name));
            let mut response = client.get(file.url).send().await.map_err(|e| e.to_string())?;
            if !response.status().is_success() {
                return Err(format!("{} — HTTP {}", file.name, response.status().as_u16()));
            }
            let mut out = std::fs::File::create(&part).map_err(|e| e.to_string())?;
            let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
            let mut got: u64 = 0;
            while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
                out.write_all(&chunk).map_err(|e| e.to_string())?;
                hash.update(&chunk);
                got += chunk.len() as u64;
                if got > file.size {
                    break;
                }
                if last_emit.elapsed() > Duration::from_millis(250) {
                    last_emit = Instant::now();
                    downloads().lock().unwrap().fraction = (done + got) as f64 / total as f64;
                    emit_status(app);
                }
            }
            out.flush().map_err(|e| e.to_string())?;
            drop(out);
            let digest = hash.finish();
            let hex: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
            if got != file.size || hex != file.sha256 {
                let _ = std::fs::remove_file(&part);
                return Err(format!("{}: the file that came in is not the expected one", file.name));
            }
            std::fs::rename(&part, &path).map_err(|e| e.to_string())?;
            done += file.size;
        }
    }
    Ok(())
}

async fn download_tts_all(app: &AppHandle) -> Result<(), String> {
    let total = TTS.total_size();
    let mut done: u64 = 0;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .user_agent(concat!("Coucou/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| e.to_string())?;
    let mut last_emit = Instant::now();
    let dir = TTS.dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    for file in TTS.files {
        let path = dir.join(file.name);
        if std::fs::metadata(&path).map(|m| m.len() == file.size).unwrap_or(false) {
            done += file.size;
            continue;
        }
        let part = dir.join(format!("{}.part", file.name));
        let mut response = client.get(file.url).send().await.map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("{} — HTTP {}", file.name, response.status().as_u16()));
        }
        let mut out = std::fs::File::create(&part).map_err(|e| e.to_string())?;
        let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
        let mut got: u64 = 0;
        while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
            out.write_all(&chunk).map_err(|e| e.to_string())?;
            hash.update(&chunk);
            got += chunk.len() as u64;
            if got > file.size {
                break;
            }
            if last_emit.elapsed() > Duration::from_millis(250) {
                last_emit = Instant::now();
                tts_downloads().lock().unwrap().fraction = (done + got) as f64 / total as f64;
                emit_status(app);
            }
        }
        out.flush().map_err(|e| e.to_string())?;
        drop(out);
        let digest = hash.finish();
        let hex: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
        if got != file.size || hex != file.sha256 {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{}: the file that came in is not the expected one", file.name));
        }
        std::fs::rename(&part, &path).map_err(|e| e.to_string())?;
        done += file.size;
    }
    Ok(())
}

/// Deletes the models (Settings → Remove the models).
pub fn remove(app: &AppHandle) {
    unload();
    let _ = std::fs::remove_dir_all(PARAKEET.dir());
    let _ = std::fs::remove_dir_all(models_dir().join(LEGACY_PARAKEET_ID));
    let _ = std::fs::remove_dir_all(DIARIZER.dir());
    downloads().lock().unwrap().error = None;
    emit_status(app);
}

/// Deletes only the natural voice model and the voices from older builds.
pub fn remove_tts(app: &AppHandle) {
    unload_tts();
    let _ = std::fs::remove_dir_all(TTS.dir());
    for id in LEGACY_TTS_IDS {
        let _ = std::fs::remove_dir_all(models_dir().join(id));
    }
    tts_downloads().lock().unwrap().error = None;
    emit_status(app);
}

// ── Recognition ───────────────────────────────────────────────────────────────

fn recognizer_slot() -> &'static Mutex<Option<Arc<OfflineRecognizer>>> {
    static R: OnceLock<Mutex<Option<Arc<OfflineRecognizer>>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(None))
}

/// Serialises loading: two callers never load the 650 MB model twice.
fn load_lock() -> &'static Mutex<()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(()))
}

fn threads() -> i32 {
    std::thread::available_parallelism().map(|n| n.get().clamp(1, 4) as i32).unwrap_or(2)
}

/// The loaded recognizer, loading it on first use (about 2 s).
pub fn recognizer() -> Option<Arc<OfflineRecognizer>> {
    if let Some(r) = recognizer_slot().lock().unwrap().clone() {
        return Some(r);
    }
    if !PARAKEET.is_present() {
        return None;
    }
    let _guard = load_lock().lock().unwrap();
    if let Some(r) = recognizer_slot().lock().unwrap().clone() {
        return Some(r);
    }
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.transducer = OfflineTransducerModelConfig {
        encoder: Some(PARAKEET.path("encoder.int8.onnx")),
        decoder: Some(PARAKEET.path("decoder.int8.onnx")),
        joiner: Some(PARAKEET.path("joiner.int8.onnx")),
    };
    config.model_config.tokens = Some(PARAKEET.path("tokens.txt"));
    config.model_config.model_type = Some("nemo_transducer".into());
    config.model_config.num_threads = threads();
    let started = Instant::now();
    let r = OfflineRecognizer::create(&config).map(Arc::new);
    match &r {
        Some(_) => crate::log::line(format!("Parakeet loaded in {:?}", started.elapsed())),
        None => crate::log::line("Parakeet could not be loaded"),
    }
    *recognizer_slot().lock().unwrap() = r.clone();
    r
}

/// Loads the model in the background, so the first dictation is not slowed down.
pub fn preload() {
    if stt_tunisian() {
        vosk::preload();
        return;
    }
    if !PARAKEET.is_present() || recognizer_slot().lock().unwrap().is_some() {
        return;
    }
    std::thread::spawn(|| {
        let _ = recognizer();
    });
}

/// Frees the model's memory (dictation turned off, models removed).
pub fn unload() {
    *recognizer_slot().lock().unwrap() = None;
    vosk::unload();
}

// ── Natural voice (Kokoro 82M) ───────────────────────────────────────────────

fn tts_slot() -> &'static Mutex<Option<Arc<OfflineTts>>> {
    static T: OnceLock<Mutex<Option<Arc<OfflineTts>>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(None))
}

fn tts_ready() -> bool {
    TTS.is_present() && espeak_data_dir().is_some()
}

/// The loaded Kokoro voice, loading it on first use.
pub fn tts() -> Option<Arc<OfflineTts>> {
    if let Some(tts) = tts_slot().lock().unwrap().clone() {
        return Some(tts);
    }
    if !tts_ready() {
        return None;
    }
    let _guard = load_lock().lock().unwrap();
    if let Some(tts) = tts_slot().lock().unwrap().clone() {
        return Some(tts);
    }
    let data = espeak_data_dir()?;
    let mut config = OfflineTtsConfig::default();
    config.model.kokoro = OfflineTtsKokoroModelConfig {
        model: Some(TTS.path("model.onnx")),
        voices: Some(TTS.path("voices.bin")),
        tokens: Some(TTS.path("tokens.txt")),
        data_dir: Some(data.to_string_lossy().to_string()),
        length_scale: 1.0,
        ..Default::default()
    };
    config.model.num_threads = threads();
    config.model.provider = Some("cpu".into());
    let started = Instant::now();
    let tts = OfflineTts::create(&config).map(Arc::new);
    match &tts {
        Some(_) => crate::log::line(format!("Kokoro loaded in {:?}", started.elapsed())),
        None => crate::log::line("Kokoro could not be loaded"),
    }
    *tts_slot().lock().unwrap() = tts.clone();
    tts
}

pub fn preload_tts() {
    if !tts_ready() || tts_slot().lock().unwrap().is_some() {
        return;
    }
    std::thread::spawn(|| {
        let _ = tts();
    });
}

fn unload_tts() {
    *tts_slot().lock().unwrap() = None;
}

pub fn shutdown_tts() {
    unload_tts();
}

/// A WAV (16-bit PCM mono) of `text`, or None when the voice isn't ready.
pub fn tts_say(text: &str) -> Option<Vec<u8>> {
    let tts = tts()?;
    let audio = tts.generate_with_config(
        text,
        // Bella (expr-voice-2-f), the warm female voice.
        &GenerationConfig { sid: 1, speed: 1.0, ..Default::default() },
        None::<fn(&[f32], f32) -> bool>,
    )?;
    Some(wav16(audio.samples(), audio.sample_rate() as u32))
}

fn wav16(samples: &[f32], rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// What was said, and each word with its place in the audio.
#[derive(Debug, Clone, Default)]
pub struct Transcript {
    pub text: String,
    pub words: Vec<TimedWord>,
}

/// Longest stretch given to the model at once. Longer audio is cut where it is
/// quietest, near this length.
const MAX_CHUNK_SECONDS: f64 = 28.0;

/// Silence given to the model before and after each stretch, in samples.
///
/// A dictation starts the moment the key goes down: the microphone opens with
/// a little click and the first word is already under way. Half a second of
/// silence first, as a call always has, keeps the first phoneme from being
/// clipped and gives the English-only model a clean start.
const LEAD_SILENCE: usize = SAMPLE_RATE as usize / 2;
const TAIL_SILENCE: usize = SAMPLE_RATE as usize * 3 / 10;

/// `chunk` between the silences the model is given it with.
pub fn padded(chunk: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(LEAD_SILENCE + chunk.len() + TAIL_SILENCE);
    out.resize(LEAD_SILENCE, 0.0);
    out.extend_from_slice(chunk);
    out.resize(out.len() + TAIL_SILENCE, 0.0);
    out
}

/// Transcribes 16 kHz mono audio.
pub fn transcribe(samples: &[f32]) -> Option<Transcript> {
    if stt_tunisian() {
        return vosk::transcribe(samples);
    }
    let rec = recognizer()?;
    let mut out = Transcript::default();
    for (offset, chunk) in audio::split_for_model(samples, SAMPLE_RATE, MAX_CHUNK_SECONDS) {
        if chunk.len() < (SAMPLE_RATE as usize) / 4 {
            continue;
        }
        let stream = rec.create_stream();
        let audio = padded(chunk);
        stream.accept_waveform(SAMPLE_RATE as i32, &audio);
        rec.decode(&stream);
        let Some(result) = stream.get_result() else { continue };
        // The words' times count from the start of the silence: take it off.
        let start = (offset as f64 - LEAD_SILENCE as f64) / SAMPLE_RATE as f64;
        let mut words = words_from_tokens(&result.tokens, result.timestamps.as_deref().unwrap_or(&[]), start, audio.len() as f64 / SAMPLE_RATE as f64);
        // A word the model places a hair into the silence starts with the audio.
        let from = offset as f64 / SAMPLE_RATE as f64;
        for w in &mut words {
            w.start = w.start.max(from);
            w.end = w.end.max(w.start);
        }
        let text = result.text.trim();
        if !text.is_empty() {
            if !out.text.is_empty() {
                out.text.push(' ');
            }
            out.text.push_str(text);
        }
        out.words.extend(words);
    }
    Some(out)
}

/// Parakeet's tokens (" Ne", " vous", " dem", "ande", "z") → words with times.
/// A token starting with a space starts a word; a word ends where the next
/// token begins (or a moment after its last token, for the last word).
pub fn words_from_tokens(tokens: &[String], timestamps: &[f32], offset: f64, length: f64) -> Vec<TimedWord> {
    let mut out: Vec<TimedWord> = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        let at = offset + timestamps.get(i).copied().unwrap_or(0.0) as f64;
        let starts_word = token.starts_with(' ') || token.starts_with('▁') || out.is_empty();
        let piece = token.trim_start_matches([' ', '▁']);
        if starts_word {
            if let Some(last) = out.last_mut() {
                last.end = last.end.max(at);
            }
            if piece.is_empty() {
                continue;
            }
            out.push(TimedWord { text: piece.to_string(), start: at, end: at + 0.08 });
        } else if let Some(last) = out.last_mut() {
            last.text.push_str(piece);
            last.end = at + 0.08;
        }
    }
    if let Some(last) = out.last_mut() {
        last.end = (last.end + 0.25).min(offset + length).max(last.start);
    }
    out.retain(|w| !w.text.is_empty());
    out
}

// ── Who speaks when ───────────────────────────────────────────────────────────

/// The voices of a recording, as turns "0", "1"… Empty when it can't tell.
pub fn diarize(samples: &[f32]) -> Vec<Turn> {
    if !DIARIZER.is_present() || samples.len() < SAMPLE_RATE as usize * 2 {
        return Vec::new();
    }
    let mut config = OfflineSpeakerDiarizationConfig::default();
    config.segmentation.pyannote.model = Some(DIARIZER.path("segmentation.int8.onnx"));
    config.segmentation.num_threads = threads();
    config.embedding.model = Some(DIARIZER.path("embedding.onnx"));
    config.embedding.num_threads = threads();
    config.clustering.num_clusters = -1;
    // Higher than the default 0.5: a voice is not split in two over a call.
    config.clustering.threshold = 0.7;
    let Some(d) = OfflineSpeakerDiarization::create(&config) else {
        crate::log::line("diarizer could not be loaded");
        return Vec::new();
    };
    let Some(result) = d.process(samples) else { return Vec::new() };
    result
        .sort_by_start_time()
        .into_iter()
        .map(|s| Turn { speaker: s.speaker.to_string(), start: s.start as f64, end: s.end as f64 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn tokens_make_words_with_their_times() {
        let words = words_from_tokens(
            &toks(&[" Ne", " vous", " dem", "ande", "z", " pas", "."]),
            &[0.0, 0.16, 0.32, 0.4, 0.56, 0.72, 0.8],
            10.0,
            2.0,
        );
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Ne", "vous", "demandez", "pas."]);
        assert!((words[2].start - 10.32).abs() < 1e-6);
        assert!(words[2].end >= 10.72 - 1e-9);
        assert!(words[3].end <= 12.0);
    }

    #[test]
    fn the_downloads_add_up() {
        assert_eq!(PARAKEET.total_size(), 652_282_309 + 7_257_753 + 1_739_080 + 9_384);
        assert!(DIARIZER.total_size() < 40_000_000);
        assert_eq!(TTS.total_size(), 345_555_491 + 5_755_904 + 1_078);
        for set in [&PARAKEET, &DIARIZER, &TTS] {
            for f in set.files {
                assert_eq!(f.sha256.len(), 64, "{}", f.name);
                assert!(f.url.starts_with("https://huggingface.co/"), "{}", f.name);
            }
        }
    }
}

/// With the models downloaded: `COUCOU_TEST_WAV=… cargo test -- --ignored speech`.
#[cfg(test)]
mod with_models {
    use super::*;

    #[test]
    fn the_model_hears_silence_around_the_words() {
        let chunk = vec![0.5f32; 1000];
        let audio = super::padded(&chunk);
        assert_eq!(audio.len(), super::LEAD_SILENCE + 1000 + super::TAIL_SILENCE);
        assert!(audio[..super::LEAD_SILENCE].iter().all(|&s| s == 0.0));
        assert_eq!(&audio[super::LEAD_SILENCE..super::LEAD_SILENCE + 1000], &chunk[..]);
        assert!(audio[super::LEAD_SILENCE + 1000..].iter().all(|&s| s == 0.0));
    }

    /// With an English recording (16 kHz or any rate): `COUCOU_TEST_WAV=…`.
    /// With the Tunisian Vosk model extracted: decode the public sample.
    #[test]
    #[ignore]
    fn transcribes_a_tunisian_recording() {
        let path = std::env::var("COUCOU_TEST_VOSK_WAV").expect("COUCOU_TEST_VOSK_WAV");
        let samples = super::audio::read_wav(std::path::Path::new(&path)).expect("wav");
        let transcript = super::vosk::transcribe(&samples).expect("Vosk");
        println!("{}\n{:?}", transcript.text, transcript.words.iter().map(|w| (&w.text, w.start, w.end)).collect::<Vec<_>>());
        assert!(!transcript.text.is_empty());
        assert!(transcript.text.contains("بالدعم") || transcript.text.contains("تونس"));
    }

    /// With Kokoro downloaded: the natural voice synthesizes real audio.
    #[test]
    #[ignore]
    fn the_natural_voice_speaks() {
        let wav = super::tts_say("Paris is the capital of France.").expect("natural voice");
        assert!(wav.len() > 20_000, "only {} bytes", wav.len());
        let _ = std::fs::write("/tmp/opencode/kokoro-test.wav", &wav);
    }

    /// With Kokoro downloaded: load, then synthesize short, medium and long
    /// answers. Run with `cargo test --release ... -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn benchmark_kokoro_voice() {
        #[cfg(target_os = "linux")]
        fn rss_kb() -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse().ok()))
                .unwrap_or(0)
        }
        #[cfg(not(target_os = "linux"))]
        fn rss_kb() -> u64 { 0 }
        println!("rss before load: {} MB", rss_kb() / 1024);
        let started = Instant::now();
        let tts = super::tts().expect("Kokoro must be downloaded");
        println!("load: {:?}; rss: {} MB; model directory: {}", started.elapsed(), rss_kb() / 1024, super::TTS.dir().display());
        for (name, text) in [
            ("short", "The capital of France is Paris."),
            ("medium", "The capital of France is Paris, a city on the Seine with a long history, many museums, and a famous tower that visitors come to see from all over the world."),
            ("long", "Coucou is a small assistant that lives at the top of the screen. It listens for a wake phrase, sends the words to OpenCode, and reads the answer aloud. This benchmark checks how quickly the local Kokoro voice turns a longer answer into audio on this computer, so the spoken reply does not make the user wait too long."),
        ] {
            let started = Instant::now();
            let audio = tts
                .generate_with_config(text, &GenerationConfig { sid: 1, speed: 1.0, ..Default::default() }, None::<fn(&[f32], f32) -> bool>)
                .expect("Kokoro synthesis");
            let wall = started.elapsed();
            let seconds = audio.samples().len() as f64 / audio.sample_rate().max(1) as f64;
            println!("{name}: {wall:?} for {seconds:.2}s of {}-Hz audio ({:.2}x real-time); rss: {} MB", audio.sample_rate(), seconds / wall.as_secs_f64().max(0.001), rss_kb() / 1024);
        }
    }

    /// With v2 downloaded: deletes the old multilingual set, and never loads it.
    #[test]
    #[ignore]
    fn the_english_model_replaces_the_multilingual_one() {
        assert!(super::PARAKEET.is_present(), "download the English model first");
        let legacy = super::models_dir().join(super::LEGACY_PARAKEET_ID);
        super::cleanup_legacy_model();
        assert!(!legacy.exists(), "the multilingual model is still there");
        assert_eq!(super::PARAKEET.id, "parakeet-tdt-0.6b-v2-int8");
        assert!(super::recognizer().is_some(), "the English model does not load");
    }

    #[test]
    #[ignore]
    fn transcribes_a_recording() {
        let path = std::env::var("COUCOU_TEST_WAV").expect("COUCOU_TEST_WAV");
        let bytes = std::fs::read(&path).unwrap();
        let rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let pcm: Vec<f32> = bytes[44..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
        let mut r = super::audio::Resampler::new(rate);
        let mut samples = Vec::new();
        r.process(&pcm, &mut samples);
        let t = super::transcribe(&samples).expect("models");
        println!("{}\n{:?}", t.text, t.words.iter().map(|w| (&w.text, (w.start * 100.0).round() / 100.0)).collect::<Vec<_>>());
        assert!(!t.text.is_empty());
        let turns = super::diarize(&samples);
        println!("{turns:?}");
    }
}
