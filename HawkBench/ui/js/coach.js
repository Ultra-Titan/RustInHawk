import { glyph } from "./controls.js";
export const people = ["GM Victor", "Coach Maya", "Professor Kael"];
export function portrait(id, quality = "Good") {
  const [skin, hair, coat, back] = [
    ["#e6af80", "#ded6c8", "#3b5464", "#e0b67a"],
    ["#b9734c", "#382126", "#14675e", "#81cfbc"],
    ["#edbd92", "#302c29", "#77422c", "#aac8da"],
  ][id];
  const smile = ["Win", "Brilliant", "Great", "Excellent"].includes(quality),
    worry = ["Mistake", "Blunder", "Missed Win"].includes(quality),
    raised = quality === "Inaccuracy";
  return `<svg class="portrait" viewBox="0 0 120 120" role="img" aria-label="${people[id]}"><rect width="120" height="120" rx="20" fill="${back}"/><path fill="${hair}" d="${id === 1 ? "M22 95Q8 12 54 12Q109 4 99 96Z" : "M30 64Q14 12 57 14Q100 6 91 68Z"}"/>
 ${id === 1 ? '<circle cx="85" cy="22" r="20" fill="#382126"/>' : ""}
 <path fill="${coat}" d="M8 120Q10 92 51 88H69Q110 92 112 120Z"/><path fill="#f9f3df" d="M39 92L60 120 81 92Z"/><path fill="#bd7551" d="M49 75H71V96Q60 109 49 96Z"/>
 <g fill="${skin}"><circle cx="31" cy="59" r="8"/><circle cx="89" cy="59" r="8"/><path d="M30 44Q30 21 60 21T90 44V63Q87 90 60 93Q33 89 30 63Z"/></g>
 <path fill="${hair}" d="${["M27 53Q31 15 42 24Q65 4 95 32L88 55L80 34Q55 23 39 37L32 54M30 60Q41 78 53 71H67Q80 77 90 60Q89 94 60 97Q30 93 30 60", "M26 58Q18 10 58 16Q96 8 94 58Q82 52 72 28Q58 47 26 51", "M27 54L21 24L36 28L33 12L55 16L79 7L99 21L91 56L79 31L41 36Z"][id]}"/>
 <g stroke="#302623" stroke-linecap="round" fill="none"><path stroke-width="4" d="M39 48l13 ${worry || raised ? -5 : 1}M68 ${worry ? 43 : 49}l13 ${worry ? 5 : -2}"/><path stroke="#935a40" stroke-width="2" d="M59 56L55 67L62 68"/>
 <path stroke-width="3" d="M50 77Q60 ${smile ? 90 : worry ? 68 : 81} 70 77"/>
 ${id === 1 ? '<path stroke="#ffd483" stroke-width="4" d="M28 67v6m64-6v6"/>' : '<path stroke-width="2" d="M33 53h21v7q-10 15-21 0ZM66 53h21v7q-10 15-21 0ZM54 55h12"/>'}</g>
 <g fill="#231e1c"><circle cx="45" cy="57" r="${worry ? 4 : 3}"/><circle cx="75" cy="57" r="${worry ? 4 : 3}"/></g>
 ${id === 2 ? '<path d="M46 99l14 5 14-5v13l-14-5-14 5" fill="#422824"/>' : ""}
 ${smile ? '<path fill="#fff9d3" d="M15 24l3 8 8 3-8 3-3 8-3-8-8-3 8-3ZM103 71l3 7 7 3-7 3-3 7-3-7-7-3 7-3Z"/>' : ""}</svg>`;
}
export function voice(A) {
  const { cfg, toast, $, save } = A,
    tts = window.speechSynthesis;
  function voices() {
    return tts?.getVoices() || [];
  }
  function speak(text) {
    if (!tts || !voices().length) return toast("No system voices available");
    tts.cancel();
    const u = new SpeechSynthesisUtterance(text),
      v = voices(),
      en = v.filter((x) => x.lang.startsWith("en"));
    u.voice =
      v.find((x) => x.name === cfg.voice) ||
      en.find((x) =>
        [/David|Guy/, /Zira|Aria/, /Mark|Ryan/][cfg.person].test(x.name),
      ) ||
      en[cfg.person % en.length] ||
      v[0];
    u.volume = cfg.speechVolume;
    u.rate = cfg.rate * [0.92, 1.04, 1][cfg.person];
    u.pitch = cfg.pitch * [0.9, 1.06, 0.98][cfg.person];
    const replay = $("replay");
    const done = () => {
      if (replay) {
        replay.innerHTML = glyph("play");
        replay.setAttribute("aria-label", "Read aloud");
      }
    };
    u.onstart = () => {
      if (replay) {
        replay.innerHTML = glyph("sound");
        replay.setAttribute("aria-label", "Speaking");
      }
    };
    u.onend = done;
    u.onerror = (e) => {
      done();
      if (!["canceled", "interrupted"].includes(e.error))
        toast("Speech: " + e.error);
    };
    tts.speak(u);
  }
  let last;
  function card(n) {
    const el = $("coach");
    if (!el) return;
    const text =
      [
        "Consider this position. ",
        "Let’s look at the tactics. ",
        "Here’s my assessment. ",
      ][cfg.person] + n.note;
    el.innerHTML = `<div class="row">${portrait(cfg.person, n.terminal && n.score ? "Win" : n.class)}<div><small>${people[cfg.person]}</small><h3 class="row">${glyph("star")}${n.class}</h3></div><button id="replay" class="push" title="Read aloud">${glyph("play")}</button><button id="mute" title="Toggle narration">${glyph(cfg.muted ? "mute" : "sound")}</button></div><p>${A.esc(n.note)}</p>`;
    $("mute").onclick = () => {
      cfg.muted = !cfg.muted;
      tts?.cancel();
      save();
      card(n);
    };
    $("replay").onclick = () => {
      if (cfg.muted) {
        cfg.muted = false;
        save();
        card(n);
      }
      speak(text);
    };
    if (last !== n && cfg.autoReview && !cfg.muted) speak(text);
    last = n;
  }
  return { card, speak, voices };
}
