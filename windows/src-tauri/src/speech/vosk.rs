// Tunisian Arabic speech recognition through the Vosk runtime (Kaldi
// online2), kept separate from Parakeet's sherpa-onnx runtime. The library
// and the model are downloaded on demand into ~/.local/share/coucou/Models;
// only the Tunisian option ever loads this module.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;
use serde_json::Value;

use super::{models_dir, Transcript, TimedWord};

pub const MODEL_ID: &str = "vosk-model-small-ar-tn-0.1-linto";
pub const MODEL_ZIP_NAME: &str = "vosk-model-small-ar-tn-0.1-linto.zip";
pub const MODEL_ZIP_URL: &str = "https://alphacephei.com/vosk/models/vosk-model-small-ar-tn-0.1-linto.zip";
pub const MODEL_ZIP_SIZE: u64 = 165_703_754;
pub const MODEL_ZIP_SHA: &str = "dec314da301a22ceee91a9c7121f469e17f6be9dbb6fce8c3d37739a20d16b38";

pub const RUNTIME_ZIP_NAME: &str = "vosk-linux-x86_64-0.3.45.zip";
pub const RUNTIME_ZIP_URL: &str = "https://github.com/alphacep/vosk-api/releases/download/v0.3.45/vosk-linux-x86_64-0.3.45.zip";
pub const RUNTIME_ZIP_SIZE: u64 = 7_185_065;
pub const RUNTIME_ZIP_SHA: &str = "bbdc8ed85c43979f6443142889770ea95cbfbc56cffb5c5dcd73afa875c5fbb2";

pub fn model_dir() -> PathBuf {
    models_dir().join(MODEL_ID)
}

pub fn runtime_dir() -> PathBuf {
    models_dir().join("vosk-runtime")
}

pub fn runtime_lib() -> PathBuf {
    runtime_dir().join(if cfg!(windows) { "libvosk.dll" } else { "libvosk.so" })
}

/// The extracted model and runtime are both there.
pub fn ready() -> bool {
    model_dir().join("am/final.mdl").is_file() && runtime_lib().is_file()
}

/// Total download size shown in Settings.
pub fn download_size() -> u64 {
    MODEL_ZIP_SIZE + RUNTIME_ZIP_SIZE
}

type ModelNew = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type ModelFree = unsafe extern "C" fn(*mut c_void);
type RecognizerNew = unsafe extern "C" fn(*mut c_void, f32) -> *mut c_void;
type RecognizerFree = unsafe extern "C" fn(*mut c_void);
type AcceptWaveformS = unsafe extern "C" fn(*mut c_void, *const i16, c_int) -> c_int;
type SetWords = unsafe extern "C" fn(*mut c_void, c_int);
type FinalResult = unsafe extern "C" fn(*mut c_void) -> *const c_char;

struct Api {
    _library: Library,
    model_new: ModelNew,
    model_free: ModelFree,
    recognizer_new: RecognizerNew,
    recognizer_free: RecognizerFree,
    accept_waveform_s: AcceptWaveformS,
    set_words: SetWords,
    final_result: FinalResult,
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Api> = OnceLock::new();
    if let Some(api) = API.get() {
        return Some(api);
    }
    let path = runtime_lib();
    let library = unsafe { Library::new(&path) }.ok()?;
    let model_new = unsafe { *library.get::<ModelNew>(b"vosk_model_new\0").ok()? };
    let model_free = unsafe { *library.get::<ModelFree>(b"vosk_model_free\0").ok()? };
    let recognizer_new = unsafe { *library.get::<RecognizerNew>(b"vosk_recognizer_new\0").ok()? };
    let recognizer_free = unsafe { *library.get::<RecognizerFree>(b"vosk_recognizer_free\0").ok()? };
    let accept_waveform_s = unsafe { *library.get::<AcceptWaveformS>(b"vosk_recognizer_accept_waveform_s\0").ok()? };
    let set_words = unsafe { *library.get::<SetWords>(b"vosk_recognizer_set_words\0").ok()? };
    let final_result = unsafe { *library.get::<FinalResult>(b"vosk_recognizer_final_result\0").ok()? };
    let api = Api { _library: library, model_new, model_free, recognizer_new, recognizer_free, accept_waveform_s, set_words, final_result };
    let _ = API.set(api);
    API.get()
}

struct Model {
    api: &'static Api,
    ptr: *mut c_void,
}

unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { (self.api.model_free)(self.ptr) };
    }
}

fn model_slot() -> &'static Mutex<Option<Arc<Model>>> {
    static MODEL: OnceLock<Mutex<Option<Arc<Model>>>> = OnceLock::new();
    MODEL.get_or_init(|| Mutex::new(None))
}

fn model() -> Option<Arc<Model>> {
    let slot = model_slot();
    if let Some(model) = slot.lock().unwrap().clone() {
        return Some(model);
    }
    let api = api()?;
    let path = model_dir();
    if !path.join("am/final.mdl").is_file() {
        return None;
    }
    let c_path = CString::new(path.to_string_lossy().as_bytes()).ok()?;
    let ptr = unsafe { (api.model_new)(c_path.as_ptr()) };
    if ptr.is_null() {
        crate::log::line("Vosk: the Tunisian model could not be loaded");
        return None;
    }
    let model = Arc::new(Model { api, ptr });
    *slot.lock().unwrap() = Some(model.clone());
    Some(model)
}

pub fn preload() {
    if ready() {
        std::thread::spawn(|| {
            let _ = model();
        });
    }
}

pub fn unload() {
    *model_slot().lock().unwrap() = None;
}

/// Transcribes 16 kHz mono float audio with the Vosk small Tunisian model.
pub fn transcribe(samples: &[f32]) -> Option<Transcript> {
    if samples.len() < 1_600 {
        return None;
    }
    let model = model()?;
    let recognizer = unsafe { (model.api.recognizer_new)(model.ptr, 16_000.0) };
    if recognizer.is_null() {
        return None;
    }
    unsafe { (model.api.set_words)(recognizer, 1) };
    // Vosk's short API matches the Kaldi feature pipeline's expected scale.
    let pcm: Vec<i16> = samples.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0) as i16).collect();
    let accepted = unsafe { (model.api.accept_waveform_s)(recognizer, pcm.as_ptr(), pcm.len() as c_int) };
    let _ = accepted;
    let json = unsafe {
        let ptr = (model.api.final_result)(recognizer);
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    unsafe { (model.api.recognizer_free)(recognizer) };
    let value: Value = serde_json::from_str(&json).ok()?;
    let text = value.get("text").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let mut words = Vec::new();
    if let Some(list) = value.get("result").and_then(Value::as_array) {
        for word in list {
            let Some(text) = word.get("word").and_then(Value::as_str).filter(|w| !w.trim().is_empty()) else { continue };
            let start = word.get("start").and_then(Value::as_f64).unwrap_or(0.0);
            let end = word.get("end").and_then(Value::as_f64).unwrap_or(start + 0.08);
            words.push(TimedWord { text: text.trim().to_string(), start, end });
        }
    }
    Some(Transcript { text, words })
}

/// Extracts the model ZIP into the cache, replacing an older copy.
pub fn extract_model(zip: &Path) -> Result<(), String> {
    let file = std::fs::File::open(zip).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    let staging = models_dir().join(".vosk-model-extract");
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(|e| e.to_string())?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let Some(name) = entry.enclosed_name() else { continue };
        let Some(relative) = name.strip_prefix(MODEL_ID).ok() else { continue };
        let out = staging.join(relative);
        if entry.is_dir() {
            std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut destination = std::fs::File::create(&out).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut destination).map_err(|e| e.to_string())?;
        }
    }
    let extracted = staging.join(MODEL_ID);
    if !extracted.join("am/final.mdl").is_file() {
        let _ = std::fs::remove_dir_all(&staging);
        return Err("the Tunisian model ZIP did not contain am/final.mdl".into());
    }
    let destination = model_dir();
    let _ = std::fs::remove_dir_all(&destination);
    std::fs::rename(&extracted, &destination).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&staging);
    Ok(())
}

/// Extracts libvosk.so from the Vosk runtime ZIP.
pub fn extract_runtime(zip: &Path) -> Result<(), String> {
    let file = std::fs::File::open(zip).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    let destination = runtime_lib();
    let parent = destination.parent().ok_or("bad Vosk runtime path")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let Some(name) = entry.enclosed_name() else { continue };
        let is_lib = name.file_name().and_then(|n| n.to_str()) == destination.file_name().and_then(|n| n.to_str());
        if is_lib {
            let mut out = std::fs::File::create(&destination).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
            return Ok(());
        }
    }
    Err("the Vosk runtime ZIP did not contain libvosk.so".into())
}
