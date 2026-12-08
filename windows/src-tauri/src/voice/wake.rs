// « OK Coucou »: hearing the wake phrase in what Parakeet wrote, and telling
// speech from silence on the microphone. Nothing here touches the OS.

/// Lower case, accents gone, everything but letters and digits a space.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars().flat_map(char::to_lowercase) {
        let base = match c {
            'à' | 'á' | 'â' | 'ä' | 'ã' | 'å' => 'a',
            'ç' => 'c',
            'è' | 'é' | 'ê' | 'ë' => 'e',
            'ì' | 'í' | 'î' | 'ï' => 'i',
            'ò' | 'ó' | 'ô' | 'ö' | 'õ' => 'o',
            'ù' | 'ú' | 'û' | 'ü' => 'u',
            'ÿ' | 'ý' => 'y',
            'ñ' => 'n',
            'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
            'ى' => 'ي',
            'ة' => 'ه',
            c if c.is_alphanumeric() => c,
            _ => ' ',
        };
        out.push(base);
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// How Parakeet may write "OK".
fn is_ok(word: &str) -> bool {
    matches!(word, "ok" | "okay" | "oke" | "okey" | "hey")
}

/// How Parakeet may write "coucou", in one word. Said with a Brazilian
/// Portuguese accent it comes out as "cocku" (#813), with a Spanish accent as
/// "coco" (the Mac's spotter takes "coco" too); the others are the close spellings
/// of those accents. A single "cool" stays out ("okay, cool" is too common);
/// the repeated pair is accepted below, because the English-only v2 model
/// often hears "Coucou" as "cool cool". Nor "gogo": "okay, go go" is something
/// people say.
fn is_coucou(word: &str) -> bool {
    matches!(
        word,
        "coucou"
            | "coucous"
            | "cuckoo"
            | "cucu"
            | "kuku"
            | "koukou"
            | "cookoo"
            | "coocoo"
            | "cocou"
            | "kukuu"
            | "couscous"
            | "cocku"
            | "cocu"
            | "cuco"
            | "cuku"
            | "coku"
            | "kuko"
            | "coco"
    )
}

/// …or in two.
fn is_coucou_pair(a: &str, b: &str) -> bool {
    matches!(
        (a, b),
        ("cou", "cou")
            | ("coo", "coo")
            | ("ku", "ku")
            | ("cu", "cu")
            | ("koo", "koo")
            | ("cuck", "oo")
            | ("co", "co")
            | ("cool", "cool")
    )
}

/// What follows "Hey OpenCode", "Hey open code", "OpenCode" or "Open code".
fn after_opencode(words: &[&str], norm: &[String]) -> Option<String> {
    let at = |i: usize| norm.get(i).map(String::as_str);
    let rest = |n: usize| {
        words[n..]
            .join(" ")
            .trim_start_matches([',', '.', '!', ' '])
            .trim()
            .to_string()
    };
    if at(0) == Some("opencode") {
        return Some(rest(1));
    }
    if at(0) == Some("open") && at(1) == Some("code") {
        return Some(rest(2));
    }
    if at(0) == Some("hey") {
        if at(1) == Some("opencode") {
            return Some(rest(2));
        }
        if at(1) == Some("open") && at(2) == Some("code") {
            return Some(rest(3));
        }
    }
    None
}

/// Vosk writes Tunisian Arabic in Arabic script. These are the close forms of
/// "OK Coucou", "Hey OpenCode" and "OpenCode" it commonly produces.
fn after_arabic(words: &[&str], norm: &[String]) -> Option<String> {
    let at = |i: usize| norm.get(i).map(String::as_str);
    let rest = |n: usize| {
        words[n..]
            .join(" ")
            .trim_start_matches([',', '.', '!', '؟', ' '])
            .trim()
            .to_string()
    };
    // The short Tunisian wake word: « تونس » on its own.
    if at(0) == Some("تونس") {
        return Some(rest(1));
    }
    let open = |i: usize| at(i) == Some("اوبن") && at(i + 1) == Some("كود");
    if open(0) {
        return Some(rest(2));
    }
    if matches!(at(0), Some("هاي" | "هي" | "هيا" | "يا")) && open(1) {
        return Some(rest(3));
    }
    if matches!(at(0), Some("اوكي" | "اوك" | "اوكيه")) {
        if at(1) == Some("كوكو") {
            return Some(rest(2));
        }
        if open(1) {
            return Some(rest(3));
        }
    }
    if at(0) == Some("كوكو") {
        return Some(rest(1));
    }
    None
}

/// When `text` holds the wake phrase, what was said after it (maybe nothing).
/// The words keep their case and punctuation, as Parakeet wrote them.
pub fn after_wake(text: &str) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let norm: Vec<String> = words.iter().map(|w| normalize(w)).collect();
    if let Some(rest) = after_arabic(&words, &norm) {
        return Some(rest);
    }
    // "o.k." and "o k" become two tokens: glue them.
    let mut i = 0;
    while i < norm.len() {
        let mut ok_end = None;
        if is_ok(&norm[i]) {
            ok_end = Some(i + 1);
        } else if norm[i] == "o k" || (norm[i] == "o" && norm.get(i + 1).map(String::as_str) == Some("k")) {
            ok_end = Some(if norm[i] == "o" { i + 2 } else { i + 1 });
        }
        if let Some(j) = ok_end {
            // A word made of two ("ok coucou" written as one token is rare but happens).
            if let Some(w) = norm.get(j) {
                let parts: Vec<&str> = w.split(' ').collect();
                if parts.len() == 1 && is_coucou(parts[0]) {
                    return Some(words[j + 1..].join(" ").trim_start_matches([',', '.', '!', ' ']).trim().to_string());
                }
                if let Some(next) = norm.get(j + 1) {
                    if is_coucou_pair(w, next) {
                        return Some(words[j + 2..].join(" ").trim_start_matches([',', '.', '!', ' ']).trim().to_string());
                    }
                }
            }
        }
        // "okcoucou" in one piece.
        if let Some(rest) = norm[i].strip_prefix("okay").or_else(|| norm[i].strip_prefix("ok")) {
            if is_coucou(rest.trim()) {
                return Some(words[i + 1..].join(" ").trim().to_string());
            }
        }
        i += 1;
    }
    after_opencode(&words, &norm)
}

/// Speech or silence, 30 ms at a time, against a noise floor that follows the
/// room. A stretch of speech is handed out once followed by `hangover` frames
/// of silence, or when it gets too long.
pub struct Vad {
    floor: f32,
    in_speech: bool,
    speech_frames: usize,
    silent_frames: usize,
    frame: Vec<f32>,
    /// The current stretch, with a little audio from before it began.
    current: Vec<f32>,
    preroll: std::collections::VecDeque<f32>,
    /// Silence that ends a stretch, in frames.
    pub hangover: usize,
}

pub const FRAME: usize = 480; // 30 ms at 16 kHz
const PREROLL: usize = 16_000 * 3 / 10;
// A long question must not be cut in the middle. Five minutes is only a
// guard against a stuck microphone; ordinary speech ends at the silence.
const MAX_SEGMENT: usize = 16_000 * 300;

impl Default for Vad {
    fn default() -> Self {
        Self {
            floor: 0.004,
            in_speech: false,
            speech_frames: 0,
            silent_frames: 0,
            frame: Vec::with_capacity(FRAME),
            current: Vec::new(),
            preroll: std::collections::VecDeque::with_capacity(PREROLL),
            hangover: 25,
        }
    }
}

impl Vad {
    /// Whether a stretch is being heard now (the caller keeps the follow-up
    /// window open while this is true).
    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    /// Feeds 16 kHz samples; the stretches of speech that ended.
    pub fn feed(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        let mut done = Vec::new();
        for &s in samples {
            self.frame.push(s);
            if self.frame.len() < FRAME {
                continue;
            }
            let rms = (self.frame.iter().map(|x| x * x).sum::<f32>() / FRAME as f32).sqrt();
            let speech = rms > (self.floor * 3.0).max(0.012);
            if !speech && !self.in_speech {
                self.floor = self.floor * 0.97 + rms * 0.03;
            }
            if self.in_speech {
                self.current.extend_from_slice(&self.frame);
                if speech {
                    self.silent_frames = 0;
                } else {
                    self.silent_frames += 1;
                }
                if self.silent_frames >= self.hangover || self.current.len() >= MAX_SEGMENT {
                    done.push(std::mem::take(&mut self.current));
                    self.in_speech = false;
                    self.speech_frames = 0;
                    self.silent_frames = 0;
                }
            } else if speech {
                self.speech_frames += 1;
                if self.speech_frames >= 3 {
                    self.in_speech = true;
                    self.current = self.preroll.drain(..).collect();
                    self.current.extend_from_slice(&self.frame);
                }
            } else {
                self.speech_frames = 0;
            }
            if !self.in_speech {
                for &x in &self.frame {
                    if self.preroll.len() == PREROLL {
                        self.preroll.pop_front();
                    }
                    self.preroll.push_back(x);
                }
            }
            self.frame.clear();
        }
        done
    }

    /// Forgets what is being heard (Coucou speaks, or dictation starts).
    pub fn reset(&mut self) {
        self.in_speech = false;
        self.speech_frames = 0;
        self.silent_frames = 0;
        self.current.clear();
        self.preroll.clear();
        self.frame.clear();
    }
}

/// "fr-FR" for a French answer, else None (the system's language).
pub fn speech_lang(text: &str) -> Option<&'static str> {
    let n = normalize(text);
    let words: Vec<&str> = n.split(' ').collect();
    let french = ["le", "la", "les", "est", "tu", "vous", "je", "un", "une", "des", "pour", "pas", "c", "et", "sur", "avec", "ton", "ta"];
    let count = words.iter().filter(|w| french.contains(w)).count();
    (count * 6 >= words.len().max(1) && count >= 1).then_some("fr-FR")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wake_phrase_however_parakeet_writes_it() {
        assert_eq!(after_wake("OK Coucou, play some music.").as_deref(), Some("play some music."));
        assert_eq!(after_wake("Okay, coucou! Quelle heure est-il ?").as_deref(), Some("Quelle heure est-il ?"));
        assert_eq!(after_wake("O.K. Cuckoo what's the weather").as_deref(), Some("what's the weather"));
        assert_eq!(after_wake("ok cou cou ajoute Stripe").as_deref(), Some("ajoute Stripe"));
        assert_eq!(after_wake("OK Coucou.").as_deref(), Some(""));
        assert_eq!(after_wake("Hey coucou, ça va ?").as_deref(), Some("ça va ?"));
        // A Brazilian speaker's « OK Coucou », as Parakeet wrote it (#813).
        assert_eq!(after_wake("Okay, cocku.").as_deref(), Some(""));
        assert_eq!(after_wake("Ok, cocku, que horas são?").as_deref(), Some("que horas são?"));
        assert_eq!(after_wake("Okay, cuco.").as_deref(), Some(""));
        // A single "cool" stays out; the repeated pair is how v2 hears "Coucou".
        assert_eq!(after_wake("Okay, cool."), None);
        assert_eq!(after_wake("Okay, cool cool.").as_deref(), Some(""));
        // A Spanish speaker's « OK Coucou », as Parakeet wrote it.
        assert_eq!(after_wake("Okay, coco.").as_deref(), Some(""));
        assert_eq!(after_wake("Okay, Co Co, ¿qué hora es?").as_deref(), Some("¿qué hora es?"));
        // "go go" stays out, and another assistant's wake phrase never wakes Coucou.
        assert_eq!(after_wake("Okay, go go."), None);
        assert_eq!(after_wake("Okay, Google."), None);
        assert_eq!(after_wake("on a dit coucou à Paul"), None);
        assert_eq!(after_wake("ok let's go"), None);
        assert_eq!(after_wake("أوكي كوكو، شنوة حوالك؟").as_deref(), Some("شنوة حوالك؟"));
        assert_eq!(after_wake("هاي أوبن كود، شنوة الأخبار؟").as_deref(), Some("شنوة الأخبار؟"));
        assert_eq!(after_wake("أوبن كود").as_deref(), Some(""));
        assert_eq!(normalize("Ça VA, Élodie ?"), "ca va elodie");
    }

    #[test]
    fn speech_is_cut_after_a_pause() {
        let mut vad = Vad::default();
        let silence = vec![0.0f32; 16_000];
        let tone: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.1).sin() * 0.3).collect();
        assert!(vad.feed(&silence).is_empty());
        assert!(vad.feed(&tone).is_empty());
        assert!(vad.in_speech());
        let out = vad.feed(&silence);
        assert_eq!(out.len(), 1);
        // The tone, a pre-roll before it and the hangover after it.
        assert!(out[0].len() > 16_000 && out[0].len() <= 16_000 + 25 * FRAME + PREROLL + 2 * FRAME);
        assert!(!vad.in_speech());
    }

    #[test]
    fn a_long_question_is_not_cut_at_the_old_twelve_seconds() {
        let mut vad = Vad::default();
        let tone: Vec<f32> = (0..16_000 * 15).map(|i| (i as f32 * 0.1).sin() * 0.3).collect();
        assert!(vad.feed(&tone).is_empty());
        assert!(vad.in_speech());
        let out = vad.feed(&vec![0.0f32; 16_000]);
        assert_eq!(out.len(), 1);
        assert!(out[0].len() > 16_000 * 14);
    }

    #[test]
    fn french_answers_are_spoken_in_french() {
        assert_eq!(speech_lang("C'est fait, j'ai ajouté Stripe pour toi."), Some("fr-FR"));
        assert_eq!(speech_lang("Done, Stripe is in the island."), None);
    }
}
