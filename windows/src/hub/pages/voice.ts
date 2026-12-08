// « OK Coucou »: say it, then ask anything. Turning it on, how Coucou answers
// out loud, and what leaves the computer. Port of the Mac's Settings → Voice.

import { h, clear } from "../../views/dom";
import { t } from "../../i18n/i18n";
import { Bridge, onEvent } from "../../core/bridge";
import { FlowBridge, type FlowPrefs, type ModelsStatus, type VoiceOutput } from "../../core/flow";
import type { HubContext } from "../shell";
import { button, card, divider, label, row, segmented, toggle } from "../ui";
import { modelsControl } from "./flowsettings";

const ELEVEN = "elevenlabs-api-key";

function ttsControl(ctx: HubContext): HTMLElement {
  const el = h("div", { style: "display:flex;align-items:center;gap:8px" });
  const draw = (models: ModelsStatus) => {
    clear(el);
    const m = models.tts;
    if (m.state === "missing") {
      el.append(button(t("Download"), () => void FlowBridge.downloadTts(), "primary"));
    } else if (m.state === "downloading") {
      el.append(
        h("div", { class: "hub-progress" }, h("i", { style: `width:${Math.round(m.fraction * 100)}%` })),
        h("span", { class: "hub-note", text: `${Math.round(m.fraction * 100)} %` }),
      );
    } else if (m.state === "failed") {
      el.append(
        h("span", { class: "hub-note", text: m.error, title: m.error, style: "max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }),
        button(t("Retry"), () => void FlowBridge.downloadTts()),
      );
    } else {
      el.append(
        h("span", { class: "hub-note", style: "color:var(--hub-green)", text: `✓ ${t("Installed")}` }),
        button(t("Remove"), () => void FlowBridge.removeTts(), "", true),
      );
    }
  };
  draw(ctx.status.models);
  void onEvent<ModelsStatus>("speech-models", (models) => {
    if (!el.isConnected) return;
    ctx.status.models = models;
    draw(models);
  });
  return el;
}
function tunisianControl(ctx: HubContext): HTMLElement {
  const el = h("div", { style: "display:flex;align-items:center;gap:8px" });
  const draw = (models: ModelsStatus) => {
    clear(el);
    const m = models.tunisian;
    if (m.state === "missing") {
      el.append(button(t("Download"), () => void FlowBridge.downloadTunisian(), "primary"));
    } else if (m.state === "downloading") {
      el.append(
        h("div", { class: "hub-progress" }, h("i", { style: `width:${Math.round(m.fraction * 100)}%` })),
        h("span", { class: "hub-note", text: `${Math.round(m.fraction * 100)} %` }),
      );
    } else if (m.state === "failed") {
      el.append(
        h("span", { class: "hub-note", text: m.error, title: m.error, style: "max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }),
        button(t("Retry"), () => void FlowBridge.downloadTunisian()),
      );
    } else {
      el.append(
        h("span", { class: "hub-note", style: "color:var(--hub-green)", text: `✓ ${t("Installed")}` }),
        button(t("Remove"), () => void FlowBridge.removeTunisian(), "", true),
      );
    }
  };
  draw(ctx.status.models);
  void onEvent<ModelsStatus>("speech-models", (models) => {
    if (!el.isConnected) return;
    ctx.status.models = models;
    draw(models);
  });
  return el;
}

/** Where secrets.rs keeps the keys on this OS (same words as Notch → Chat). */
const KEY_STORE = navigator.userAgent.includes("Windows") ? "Windows Credential Manager" : "Secret Service (GNOME Keyring, KWallet)";

function elevenKey(): HTMLElement {
  const box = h("div", { style: "display:flex;align-items:center;gap:8px" });
  const draw = async () => {
    const present = (await Bridge.secretPresent(ELEVEN)) ?? false;
    clear(box);
    if (present) {
      box.append(
        h("span", { class: "hub-note", style: "color:var(--hub-green)", text: `✓ ${t("Key saved in the {store}.", { store: KEY_STORE })}` }),
        button(t("Remove"), () => void Bridge.secretClear(ELEVEN).then(draw), "", true),
      );
      return;
    }
    const input = h("input", { class: "hub-input", type: "password", placeholder: t("ElevenLabs key"), autocomplete: "off", spellcheck: "false", style: "width:220px" }) as HTMLInputElement;
    const save = button(t("Save key"), () => {
      const value = input.value.trim();
      if (!value) return;
      void Bridge.secretSet(ELEVEN, value).then(draw, () => input.classList.add("err"));
    }, "primary", true);
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") save.click();
    });
    box.append(input, save);
  };
  void draw();
  return box;
}

export async function voicePage(page: HTMLElement, ctx: HubContext) {
  const status = await ctx.refresh();
  const prefs = status.prefs;
  page.append(ctx.hero("voice", "OK Coucou", t("Say « OK Coucou », then ask anything — OpenCode answers, using the MCP servers you configured there.")));

  const ready = prefs.stt === "tunisian" ? status.models.tunisian.state === "ready" : status.models.parakeet.state === "ready";
  page.append(label(t("Listening")));
  const sttOptions: [FlowPrefs["stt"], string][] = [["parakeet", t("English (Parakeet)")], ["tunisian", t("Tunisian Arabic (Vosk)")]];
  const main = card(
    row(t("Listen for « OK Coucou »"), t("The microphone stays open; only what follows « OK Coucou » goes further."),
      toggle(prefs.voice, (on) => void ctx.setPrefs((p) => (p.voice = on)).then(() => ctx.navigate("voice")))),
    divider(),
    row(t("Speech model"), null, segmented(sttOptions, prefs.stt, (v) => void ctx.setPrefs((p) => (p.stt = v)).then(() => ctx.navigate("voice")))),
    divider(),
    prefs.stt === "tunisian"
      ? row(t("Tunisian Arabic (Vosk, offline)"), t("The small Tunisian model, downloaded once (about {0} MB).", { 0: status.models.tunisianMb }), tunisianControl(ctx))
      : row(t("Parakeet, on your computer"), t("Hears « OK Coucou » here, without the internet."), modelsControl(ctx, () => ctx.navigate("voice"))),
  );
  if (prefs.voice && !status.hasOpencode) {
    main.append(h("div", { class: "hub-warn", text: t("Coucou answers with OpenCode: install it, then sign in once with `opencode auth login`.") }));
  } else if (prefs.voice && !ready) {
    main.append(h("div", { class: "hub-warn", text: t("Download the voice model so Coucou can hear you.") }));
  }
  main.append(h("div", { class: "hub-note", text: t("You can also say « Hey OpenCode » or « OpenCode », then ask.") }));
  page.append(main);

  page.append(label(t("Answers")));
  const outputs: [VoiceOutput, string][] = [["system", t("Natural voice")], ["elevenlabs", "ElevenLabs"], ["off", t("Text only")]];
  const answers = card(
    row(t("Coucou answers out loud"), null, segmented(outputs, prefs.voiceOutput, (v) => void ctx.setPrefs((p) => (p.voiceOutput = v)).then(() => ctx.navigate("voice")))),
  );
  if (prefs.voiceOutput === "system") {
    answers.append(
      divider(),
      row(
        t("Natural voice (Kokoro, offline)"),
        t("A clear female voice, downloaded once (about {0} MB). English answers only; Tunisian Arabic answers stay as text.", { 0: status.models.ttsMb }),
        ttsControl(ctx),
      ),
    );
  }
  if (prefs.voiceOutput === "elevenlabs") {
    answers.append(
      divider(),
      row(t("Voice"), null, segmented([["female", t("Female")], ["male", t("Male")]], prefs.voiceGender, (g) => void ctx.setPrefs((p) => (p.voiceGender = g)))),
      divider(),
      row(t("ElevenLabs key"), null, elevenKey()),
    );
  }
  page.append(answers);

  page.append(label(t("Privacy")));
  page.append(card(
    h("div", { class: "hub-note", text: t("Your voice never leaves this computer: Parakeet turns it into text here. Only the words after « OK Coucou » go to OpenCode, with the account, model and MCP servers you already use there, and to ElevenLabs if you picked it for the answers.") }),
    divider(),
    h("div", { class: "hub-note", text: t("OpenCode can use the MCP servers you configured there. Coucou's coding tools are not available to the voice assistant, and Coucou never claims a tool succeeded unless the tool says so.") }),
  ));
}
