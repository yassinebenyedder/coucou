// « Hey OpenCode » / « OK Coucou »: the island asks the pills for context,
// shows the conversation in the big top card, and speaks the answer. The
// dictation pill at the bottom is not involved any more.

import { invoke } from "@tauri-apps/api/core";
import { IS_TAURI, onEvent } from "../core/bridge";
import { FlowBridge, type VoiceView } from "../core/flow";
import { availablePills, pillDefinition, sanitizeDeclared } from "../core/pills";
import { State } from "../core/state";
import type { Island } from "./island";

interface Ask {
  id: number;
  kind: "pills";
  input: { action?: string; names?: string[] };
}

interface Say {
  id: number;
  text: string;
  lang: string | null;
  /** ElevenLabs' MP3 or KittenTTS's WAV, base64. */
  audio: string | null;
  mime: string | null;
  gender: "female" | "male";
}

function describe(): string {
  const d = sanitizeDeclared(State.settings, State.os);
  const name = (id: string) => pillDefinition(id)?.name ?? id;
  const all = availablePills(State.os).filter((p) => p.support !== "soon").map((p) => p.name);
  return JSON.stringify({
    main: name(d.mainPill),
    shown: d.activeIntegrations.map(name),
    available: all,
  });
}

// ── Speaking ──────────────────────────────────────────────────────────────────

/** The system's voice in the answer's language, a woman's or a man's when the system says. */
function systemVoice(lang: string | null, gender: string): SpeechSynthesisVoice | null {
  const voices = window.speechSynthesis?.getVoices() ?? [];
  const want = (lang ?? navigator.language).toLowerCase();
  const short = want.split("-")[0];
  const inLang = voices.filter((v) => v.lang.toLowerCase() === want).concat(voices.filter((v) => v.lang.toLowerCase().split(/[-_]/)[0] === short && v.lang.toLowerCase() !== want));
  const female = /(female|woman|zira|hortense|julie|denise|aria|jenny|samantha|amelie|eloise)/i;
  const male = /(male|man\b|david|paul|guy|henri|claude|mark|thomas)/i;
  const pick = inLang.find((v) => (gender === "male" ? male.test(v.name) && !female.test(v.name) : female.test(v.name)));
  return pick ?? inLang[0] ?? null;
}

async function sayWithSystem(text: string, lang: string | null, gender: string): Promise<void> {
  const synth = window.speechSynthesis;
  if (synth && synth.getVoices().length === 0) {
    await new Promise<void>((r) => {
      synth.addEventListener("voiceschanged", () => r(), { once: true });
      setTimeout(r, 600);
    });
  }
  if (synth && synth.getVoices().length > 0) {
    await new Promise<void>((resolve) => {
      const u = new SpeechSynthesisUtterance(text);
      const voice = systemVoice(lang, gender);
      if (voice) u.voice = voice;
      u.lang = voice?.lang ?? lang ?? navigator.language;
      u.onend = () => resolve();
      u.onerror = () => resolve();
      synth.cancel();
      synth.speak(u);
    });
    return;
  }
  await FlowBridge.sayNative(text, lang);
}

async function sayAudio(base64: string, mime: string): Promise<boolean> {
  let url: string | null = null;
  try {
    // A Blob URL plays WAV reliably in WebKitGTK; a data: URL does not always.
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    url = URL.createObjectURL(new Blob([bytes], { type: mime }));
    const audio = new Audio(url);
    await audio.play();
    await new Promise<void>((resolve) => {
      audio.onended = () => resolve();
      audio.onerror = () => resolve();
    });
    return true;
  } catch {
    void invoke("log_line", { message: `voice: could not play ${mime} audio, using the system voice` }).catch(() => {});
    return false;
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
}

async function say(s: Say) {
  try {
    if (!(s.audio && (await sayAudio(s.audio, s.mime ?? "audio/mpeg")))) await sayWithSystem(s.text, s.lang, s.gender);
  } finally {
    void FlowBridge.voiceDone(s.id);
  }
}

export function registerVoiceHandlers(island: Island) {
  if (!IS_TAURI) return;
  void onEvent<Ask>("voice-ask", (ask) => {
    let text: string;
    try {
      text = describe();
    } catch (err) {
      text = `error: ${String(err)}`;
    }
    void invoke("voice_done", { id: ask.id, text }).catch(() => {});
  });

  void onEvent<VoiceView | null>("voice-view", (view) => {
    State.voice = view;
    if (view) {
      State.isPinned = true;
      if (State.mode !== "expanded" || State.view !== "voice") island.alert("voice");
      else State.notify();
      return;
    }
    State.isPinned = false;
    if (State.view === "voice") island.collapse();
    else State.notify();
  });

  void onEvent<Say>("voice-say", (s) => void say(s));
}
