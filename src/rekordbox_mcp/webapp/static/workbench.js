(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };

  var PAD_SLOTS = ["A", "B", "C", "D", "E", "F", "G", "H"];
  var D1_KEYS = { q: "A", w: "B", e: "C", r: "D", t: "E", y: "F" };
  var D2_KEYS = { u: "A", i: "B", o: "C", p: "D", "[": "E", "]": "F" };
  var COLOR_HEX = {
    green: "#28e214", lime: "#a5e116", magenta: "#e040d6", pink: "#ff4f9a",
    red: "#ee3338", orange: "#ff8c00", gold: "#f5b624", yellow: "#e2cb19",
    cyan: "#00e0ff", aqua: "#00e0ff", teal: "#20bfa9", sky: "#50b4ff",
    blue: "#4882ff", purple: "#a864ff", violet: "#a864ff"
  };

  var state = {
    plan: null,
    crate: [],
    curve: [[0, 0.35], [0.25, 0.55], [0.6, 0.9], [0.85, 1.0], [1.0, 0.7]],
    cons: null,
    pending: null,
    llm: false,
    wb: null,           // active workbench_pair payload
    viewA: { start: 0, dur: 24 },
    viewB: { start: 0, dur: 24 },
    audioCtx: null,
    bufA: null,         // { buffer, startSec }
    bufB: null,         // { buffer, startSec }
    liveNodeA: null,
    liveNodeB: null,
    playAnim: null,
    playStateA: null,   // { startedAtCtx, offsetSec, loop, loopStart, loopEnd, padSlot }
    playStateB: null
  };

  function api(path, opts) {
    opts = opts || {};
    var bodyObj = opts.body && typeof opts.body !== "string" ? opts.body : (opts.body ? JSON.parse(opts.body) : null);
    if (window.__SETBOX_MCP__ && window.__SETBOX_MCP__.active) {
      return window.__SETBOX_MCP__.routeApi(path, opts.method || "GET", bodyObj);
    }
    if (opts.body && typeof opts.body !== "string") {
      opts.body = JSON.stringify(opts.body);
      opts.headers = { "Content-Type": "application/json" };
    }
    return fetch(path, opts).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (d) {
        if (!r.ok) throw new Error(d.error || d.detail || r.statusText);
        return d;
      });
    });
  }

  function say(t, err) {
    var m = $("msg");
    m.hidden = !t;
    m.textContent = t || "";
    m.classList.toggle("err", !!err);
  }

  function busy(on) {
    ["plan", "opt", "apply", "stage", "collect", "train", "diff", "board_pack"].forEach(function (id) {
      if ($(id)) $(id).disabled = on;
    });
    if ($("parse")) $("parse").disabled = on || !state.llm;
  }

  function run(p) {
    busy(true);
    return p.catch(function (e) { say(e.message, true); }).finally(function () { busy(false); });
  }

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  function mmss(s) {
    var neg = s < 0;
    s = Math.abs(Math.round(s || 0));
    return (neg ? "-" : "") + Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
  }

  function fmtSec(s) {
    if (s == null || isNaN(s)) return "—";
    var m = Math.floor(s / 60);
    var rem = (s - m * 60).toFixed(2).padStart(5, "0");
    return m + ":" + rem;
  }

  // ------------------------------------------------------------------------- Energy Curve SVG
  function drawCurve() {
    var svg = $("curve"), W = 300, H = 100, P = 10;
    var X = function (x) { return P + x * (W - 2 * P); };
    var Y = function (y) { return H - P - y * (H - 2 * P); };
    svg.innerHTML =
      '<polyline points="' + state.curve.map(function (p) { return X(p[0]) + "," + Y(p[1]); }).join(" ") + '"/>' +
      state.curve.map(function (p, i) {
        return '<circle r="6" cx="' + X(p[0]) + '" cy="' + Y(p[1]) + '" data-i="' + i + '" tabindex="0"/>';
      }).join("");
    svg.querySelectorAll("circle").forEach(function (c) {
      c.addEventListener("pointerdown", function (ev) {
        c.setPointerCapture(ev.pointerId);
        var i = +c.dataset.i;
        function mv(e) {
          var r = svg.getBoundingClientRect();
          var x = Math.min(1, Math.max(0, ((e.clientX - r.left) / r.width * W - P) / (W - 2 * P)));
          var y = Math.min(1, Math.max(0, (H - P - (e.clientY - r.top) / r.height * H) / (H - 2 * P)));
          if (i === 0) x = 0;
          if (i === state.curve.length - 1) x = 1;
          var lo = i ? state.curve[i - 1][0] : 0;
          var hi = i < state.curve.length - 1 ? state.curve[i + 1][0] : 1;
          state.curve[i] = [Math.min(hi, Math.max(lo, x)), y];
          drawCurve();
        }
        function up() {
          svg.removeEventListener("pointermove", mv);
          svg.removeEventListener("pointerup", up);
        }
        svg.addEventListener("pointermove", mv);
        svg.addEventListener("pointerup", up);
      });
    });
  }

  // ------------------------------------------------------------------------- WebAudio Zero-Latency Pad Sampler
  function ensureAudioCtx() {
    if (!state.audioCtx) {
      var AC = window.AudioContext || window.webkitAudioContext;
      if (AC) state.audioCtx = new AC();
    }
    if (state.audioCtx && state.audioCtx.state === "suspended") {
      state.audioCtx.resume();
    }
    return state.audioCtx;
  }

  function stopLiveDecks() {
    if (state.liveNodeA) { try { state.liveNodeA.stop(); } catch (_) {} state.liveNodeA = null; }
    if (state.liveNodeB) { try { state.liveNodeB.stop(); } catch (_) {} state.liveNodeB = null; }
    state.playStateA = null;
    state.playStateB = null;
    document.querySelectorAll(".hw-pad.playing").forEach(function (el) { el.classList.remove("playing"); });
    drawBothCanvases();
  }

  function preloadDeckBuffers() {
    state.bufA = null;
    state.bufB = null;
    if (!state.wb) return;
    var da = state.wb.deck_a, db = state.wb.deck_b, tx = state.wb.transition;
    if (da.is_local) {
      var padE = da.pads.E;
      var centerA = padE ? padE.sec : tx.out_done_sec;
      var sA = Math.max(0, centerA - 18);
      fetchAudioWindow(da.id, sA, 34).then(function (res) { state.bufA = res; }).catch(function () {});
    }
    if (db.is_local) {
      var padA = db.pads.A;
      var centerB = padA ? padA.sec : tx.b_in_sec;
      var sB = Math.max(0, centerB - 4);
      fetchAudioWindow(db.id, sB, 34).then(function (res) { state.bufB = res; }).catch(function () {});
    }
  }

  function fetchAudioWindow(tid, startSec, durSec) {
    if (window.__SETBOX_MCP__ && window.__SETBOX_MCP__.active) {
      return window.__SETBOX_MCP__.callTool("wb_app_audio_window", {
        track_id: String(tid),
        start_sec: +startSec.toFixed(3),
        dur_sec: Math.min(24, +durSec.toFixed(1))
      }).then(function (d) {
        var bin = atob(d.wav_base64);
        var bytes = new Uint8Array(bin.length);
        for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        var ctx = ensureAudioCtx();
        return ctx.decodeAudioData(bytes.buffer).then(function (audioBuf) {
          return { buffer: audioBuf, startSec: d.start_sec };
        });
      });
    }
    return fetch("/api/tracks/" + encodeURIComponent(tid) + "/audio-window?start_sec=" + startSec.toFixed(3) + "&dur_sec=" + durSec.toFixed(1))
      .then(function (r) {
        if (!r.ok) throw new Error("audio unavailable");
        var actualStart = parseFloat(r.headers.get("X-Window-Start-Sec") || String(startSec));
        return r.arrayBuffer().then(function (ab) {
          var ctx = ensureAudioCtx();
          return ctx.decodeAudioData(ab).then(function (audioBuf) {
            return { buffer: audioBuf, startSec: actualStart };
          });
        });
      });
  }

  function triggerDeckPad(deckIdx, slot) {
    if (!state.wb) return;
    var deck = deckIdx === 1 ? state.wb.deck_a : state.wb.deck_b;
    var pad = deck.pads[slot];
    if (!pad) return;

    var ctx = ensureAudioCtx();
    if (!ctx) return;

    // Toggle off if pressing the exact same active looping pad
    var curPlay = deckIdx === 1 ? state.playStateA : state.playStateB;
    if (curPlay && curPlay.padSlot === slot && curPlay.loop) {
      if (deckIdx === 1 && state.liveNodeA) { try { state.liveNodeA.stop(); } catch (_) {} state.liveNodeA = null; state.playStateA = null; }
      if (deckIdx === 2 && state.liveNodeB) { try { state.liveNodeB.stop(); } catch (_) {} state.liveNodeB = null; state.playStateB = null; }
      syncPadHighlights();
      return;
    }

    // DJ Board Slam Behavior: triggering Deck 2 Pad A while Deck 1 is looping Pad E cuts Deck 1 cleanly on the hit!
    if (deckIdx === 2 && slot === "A" && state.playStateA && state.playStateA.loop) {
      if (state.liveNodeA) { try { state.liveNodeA.stop(); } catch (_) {} state.liveNodeA = null; }
      state.playStateA = null;
    }

    var holder = deckIdx === 1 ? state.bufA : state.bufB;
    var targetSec = pad.sec;
    var endSec = pad.end_sec;

    function playFromBuffer(h) {
      if (deckIdx === 1 && state.liveNodeA) { try { state.liveNodeA.stop(); } catch (_) {} }
      if (deckIdx === 2 && state.liveNodeB) { try { state.liveNodeB.stop(); } catch (_) {} }

      var src = ctx.createBufferSource();
      src.buffer = h.buffer;
      var offset = Math.max(0, targetSec - h.startSec);
      var isLoop = endSec != null && endSec > targetSec + 0.06;
      if (isLoop) {
        src.loop = true;
        src.loopStart = Math.max(0, targetSec - h.startSec);
        src.loopEnd = Math.min(h.buffer.duration, endSec - h.startSec);
      }
      src.connect(ctx.destination);
      src.start(0, Math.min(offset, Math.max(0, h.buffer.duration - 0.05)));

      var st = {
        startedAtCtx: ctx.currentTime,
        offsetSec: targetSec,
        loop: isLoop,
        loopStart: targetSec,
        loopEnd: endSec || targetSec + 1,
        padSlot: slot
      };
      if (deckIdx === 1) { state.liveNodeA = src; state.playStateA = st; }
      else { state.liveNodeB = src; state.playStateB = st; }
      src.onended = function () {
        if (deckIdx === 1 && state.liveNodeA === src) { state.liveNodeA = null; state.playStateA = null; syncPadHighlights(); }
        if (deckIdx === 2 && state.liveNodeB === src) { state.liveNodeB = null; state.playStateB = null; syncPadHighlights(); }
      };
      syncPadHighlights();
      startPlayheadLoop();
    }

    if (holder && targetSec >= holder.startSec && targetSec + 2.0 <= holder.startSec + holder.buffer.duration) {
      playFromBuffer(holder);
    } else if (deck.is_local) {
      var s0 = Math.max(0, targetSec - 2.0);
      fetchAudioWindow(deck.id, s0, 26).then(function (h) {
        if (deckIdx === 1) state.bufA = h; else state.bufB = h;
        playFromBuffer(h);
      }).catch(function (e) { say(e.message, true); });
    }
  }

  function currentPlayheadSec(ps) {
    if (!ps || !state.audioCtx) return null;
    var elapsed = state.audioCtx.currentTime - ps.startedAtCtx;
    if (ps.loop && ps.loopEnd > ps.loopStart) {
      var span = ps.loopEnd - ps.loopStart;
      return ps.loopStart + (elapsed % span);
    }
    return ps.offsetSec + elapsed;
  }

  function startPlayheadLoop() {
    if (state.playAnim) return;
    function tick() {
      drawBothCanvases();
      if (state.playStateA || state.playStateB) {
        state.playAnim = requestAnimationFrame(tick);
      } else {
        state.playAnim = null;
      }
    }
    state.playAnim = requestAnimationFrame(tick);
  }

  function syncPadHighlights() {
    document.querySelectorAll("#pads_a .hw-pad").forEach(function (b) {
      b.classList.toggle("playing", !!(state.playStateA && state.playStateA.padSlot === b.dataset.slot));
    });
    document.querySelectorAll("#pads_b .hw-pad").forEach(function (b) {
      b.classList.toggle("playing", !!(state.playStateB && state.playStateB.padSlot === b.dataset.slot));
    });
  }

  // ------------------------------------------------------------------------- Dual-Deck Canvas Waveform Renderer
  function centerViewsOnTransition() {
    if (!state.wb) return;
    var zoom = parseFloat($("wb_zoom").value || "24");
    var da = state.wb.deck_a, db = state.wb.deck_b, tx = state.wb.transition;
    if (zoom <= 0) {
      state.viewA = { start: 0, dur: Math.max(10, da.length) };
      state.viewB = { start: 0, dur: Math.max(10, db.length) };
    } else {
      var anchorA = da.pads.E ? da.pads.E.sec : tx.out_done_sec;
      var anchorB = db.pads.A ? db.pads.A.sec : tx.b_in_sec;
      state.viewA = { start: Math.max(0, Math.min(da.length - zoom, anchorA - zoom * 0.55)), dur: zoom };
      state.viewB = { start: Math.max(0, Math.min(db.length - zoom, anchorB - zoom * 0.25)), dur: zoom };
    }
    drawBothCanvases();
    renderWordRibbon($("words_a"), da, state.viewA, 1);
    renderWordRibbon($("words_b"), db, state.viewB, 2);
  }

  function drawBothCanvases() {
    if (!state.wb) return;
    drawDeckCanvas($("cv_a"), state.wb.deck_a, state.viewA, currentPlayheadSec(state.playStateA), 1);
    drawDeckCanvas($("cv_b"), state.wb.deck_b, state.viewB, currentPlayheadSec(state.playStateB), 2);
  }

  function drawDeckCanvas(canvas, deck, view, playSec, deckIdx) {
    if (!canvas || !deck || !deck.waveform) return;
    var dpr = window.devicePixelRatio || 1;
    var cssW = canvas.clientWidth || 960;
    var cssH = canvas.clientHeight || 112;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    var ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = "#06080c";
    ctx.fillRect(0, 0, cssW, cssH);

    var t0 = view.start;
    var dur = Math.max(1.0, view.dur);
    var t1 = t0 + dur;
    var xOf = function (sec) { return ((sec - t0) / dur) * cssW; };

    // 1) Top Phrase Banner (14px)
    var phraseH = 14;
    (deck.phrases || []).forEach(function (ph) {
      var ps = deck.bars[(Math.round(ph.start) || 1) - 1] || 0;
      var pe = deck.bars[Math.min(deck.bars.length - 1, (Math.round(ph.start + ph.bars) || 1) - 1)] || deck.length;
      if (pe < t0 || ps > t1) return;
      var x0 = Math.max(0, xOf(ps)), x1 = Math.min(cssW, xOf(pe));
      var nm = (ph.name || "").toLowerCase();
      var col = nm.indexOf("chorus") >= 0 ? "rgba(224,64,214,0.28)"
        : nm.indexOf("up") >= 0 ? "rgba(245,182,36,0.24)"
        : nm.indexOf("outro") >= 0 ? "rgba(238,51,56,0.22)"
        : "rgba(72,130,255,0.20)";
      ctx.fillStyle = col;
      ctx.fillRect(x0, 0, Math.max(1, x1 - x0 - 1), phraseH);
      if (x1 - x0 > 34) {
        ctx.fillStyle = "#cfd8ea";
        ctx.font = "600 9.5px ui-monospace, monospace";
        ctx.fillText(ph.name, x0 + 4, 10.5);
      }
    });

    // 2) Bar Grid Lines
    var bars = deck.bars || [];
    var pxPerBar = (deck.bar_sec / dur) * cssW;
    var barStep = pxPerBar < 10 ? 8 : pxPerBar < 22 ? 4 : 1;
    for (var b = 0; b < bars.length; b++) {
      var bs = bars[b];
      if (bs < t0 || bs > t1) continue;
      var bx = xOf(bs);
      var isPhraseBar = ((b) % 4 === 0);
      ctx.strokeStyle = isPhraseBar ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.06)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(bx, phraseH);
      ctx.lineTo(bx, cssH);
      ctx.stroke();
      if (b % barStep === 0 && pxPerBar * barStep >= 24) {
        ctx.fillStyle = "rgba(155,168,195,0.72)";
        ctx.font = "9.5px ui-monospace, monospace";
        ctx.fillText("B" + (b + 1), bx + 2, cssH - 4);
      }
    }

    // 3) Waveform Envelope (Pioneer 3-Band RGB or 4-Stems)
    var wf = deck.waveform;
    var dt = wf.dt || 0.04;
    var midY = phraseH + (cssH - phraseH - 12) * 0.5;
    var maxAmp = (cssH - phraseH - 16) * 0.48;
    var mode = $("wave_mode").value;
    var useStems = mode === "stems" && wf.stems && wf.stems.vocals;

    var cols = Math.min(cssW, 900);
    var secPerCol = dur / cols;
    var colW = cssW / cols;

    for (var cx = 0; cx < cols; cx++) {
      var cs0 = t0 + cx * secPerCol;
      var cs1 = cs0 + secPerCol;
      var fi0 = Math.max(0, Math.floor(cs0 / dt));
      var fi1 = Math.min(wf.n_frames - 1, Math.ceil(cs1 / dt));
      if (fi0 >= wf.n_frames || fi1 < 0) continue;

      var xPos = cx * colW;
      if (useStems) {
        var vMax = 0, dMax = 0, bMax = 0;
        for (var k = fi0; k <= fi1; k++) {
          if (wf.stems.vocals[k] > vMax) vMax = wf.stems.vocals[k];
          if (wf.stems.drums[k] > dMax) dMax = wf.stems.drums[k];
          if (wf.stems.bass[k] > bMax) bMax = wf.stems.bass[k];
        }
        // Bass (magenta outer), Drums (amber mid), Vocals (bright cyan inner core)
        var hb = (bMax / 100) * maxAmp;
        var hd = (dMax / 100) * maxAmp * 0.88;
        var hv = (vMax / 100) * maxAmp * 0.92;
        if (hb > 0.5) { ctx.fillStyle = "rgba(224,64,214,0.52)"; ctx.fillRect(xPos, midY - hb, Math.max(1, colW), hb * 2); }
        if (hd > 0.5) { ctx.fillStyle = "rgba(245,182,36,0.68)"; ctx.fillRect(xPos, midY - hd, Math.max(1, colW), hd * 2); }
        if (hv > 0.5) { ctx.fillStyle = "rgba(0,224,255,0.92)"; ctx.fillRect(xPos, midY - hv, Math.max(1, colW), hv * 2); }
      } else {
        var loM = 0, miM = 0, hiM = 0;
        for (var j = fi0; j <= fi1; j++) {
          if (wf.low[j] > loM) loM = wf.low[j];
          if (wf.mid[j] > miM) miM = wf.mid[j];
          if (wf.high[j] > hiM) hiM = wf.high[j];
        }
        var hLo = (loM / 100) * maxAmp;
        var hMi = (miM / 100) * maxAmp * 0.85;
        var hHi = (hiM / 100) * maxAmp * 0.70;
        if (hLo > 0.5) { ctx.fillStyle = "#2458d3"; ctx.fillRect(xPos, midY - hLo, Math.max(1, colW), hLo * 2); }
        if (hMi > 0.5) { ctx.fillStyle = "#f29d24"; ctx.fillRect(xPos, midY - hMi, Math.max(1, colW), hMi * 2); }
        if (hHi > 0.5) { ctx.fillStyle = "#dff8ff"; ctx.fillRect(xPos, midY - hHi, Math.max(1, colW), hHi * 2); }
      }
    }

    // 4) Draw Hot Pads & Saved Loop Regions (A..H)
    Object.keys(deck.pads || {}).forEach(function (slot) {
      var p = deck.pads[slot];
      var hex = COLOR_HEX[(p.color || "cyan").toLowerCase()] || "#00e0ff";
      var px0 = xOf(p.sec);
      if (p.end_sec && p.end_sec > p.sec) {
        var px1 = xOf(p.end_sec);
        if (px1 >= 0 && px0 <= cssW) {
          ctx.fillStyle = slot === "E" ? "rgba(0,224,255,0.23)" : "rgba(255,140,0,0.18)";
          ctx.fillRect(Math.max(0, px0), phraseH, Math.min(cssW, px1) - Math.max(0, px0), cssH - phraseH);
          ctx.strokeStyle = hex;
          ctx.lineWidth = 1.5;
          ctx.strokeRect(px0, phraseH + 1, Math.max(2, px1 - px0), cssH - phraseH - 2);
        }
      }
      if (px0 >= -20 && px0 <= cssW + 20) {
        ctx.strokeStyle = hex;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(px0, phraseH);
        ctx.lineTo(px0, cssH);
        ctx.stroke();

        ctx.fillStyle = hex;
        ctx.fillRect(px0, phraseH, 16, 13);
        ctx.fillStyle = "#04080e";
        ctx.font = "700 9.5px ui-monospace, monospace";
        ctx.fillText(slot, px0 + 4, phraseH + 10);
      }
    });

    // 5) Live Playhead
    if (playSec != null && playSec >= t0 && playSec <= t1) {
      var phX = xOf(playSec);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(phX, 0);
      ctx.lineTo(phX, cssH);
      ctx.stroke();
    }

    // Time range watermark
    ctx.fillStyle = "rgba(215,225,245,0.65)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(fmtSec(t0) + " – " + fmtSec(t1), 6, cssH - 4);
    ctx.restore();
  }

  function attachCanvasInteractions(canvas, deckIdx) {
    var dragging = false, lastX = 0;
    canvas.addEventListener("pointerdown", function (e) {
      if (!state.wb) return;
      var deck = deckIdx === 1 ? state.wb.deck_a : state.wb.deck_b;
      var view = deckIdx === 1 ? state.viewA : state.viewB;
      var rect = canvas.getBoundingClientRect();
      var clickSec = view.start + ((e.clientX - rect.left) / rect.width) * view.dur;

      // Shift+Click places Pad E loop on Deck 1 or Pad A cue on Deck 2!
      if (e.shiftKey) {
        if (deckIdx === 1) {
          var bLen = (60 / (state.wb.deck_b.bpm || deck.bpm || 128)) * parseFloat($("wl_beats").value || "1");
          $("wl_start").value = clickSec.toFixed(3);
          $("wl_end").value = (clickSec + bLen).toFixed(3);
          deck.pads.E = { slot: "E", sec: +clickSec.toFixed(3), end_sec: +(clickSec + bLen).toFixed(3), color: "cyan", comment: "WORD LOOP" };
          renderPadBank($("pads_a"), deck, 1);
        } else {
          $("wl_bcue").value = clickSec.toFixed(3);
          deck.pads.A = { slot: "A", sec: +clickSec.toFixed(3), end_sec: null, color: "green", comment: "MIX IN" };
          renderPadBank($("pads_b"), deck, 2);
        }
        drawBothCanvases();
        return;
      }

      dragging = true;
      lastX = e.clientX;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", function (e) {
      if (!dragging || !state.wb) return;
      var deck = deckIdx === 1 ? state.wb.deck_a : state.wb.deck_b;
      var view = deckIdx === 1 ? state.viewA : state.viewB;
      var dx = e.clientX - lastX;
      lastX = e.clientX;
      var dtSec = -(dx / (canvas.clientWidth || 800)) * view.dur;
      view.start = Math.max(0, Math.min(Math.max(0, deck.length - view.dur), view.start + dtSec));
      drawBothCanvases();
      renderWordRibbon(deckIdx === 1 ? $("words_a") : $("words_b"), deck, view, deckIdx);
    });
    canvas.addEventListener("pointerup", function () { dragging = false; });
    canvas.addEventListener("wheel", function (e) {
      if (!state.wb) return;
      e.preventDefault();
      var deck = deckIdx === 1 ? state.wb.deck_a : state.wb.deck_b;
      var view = deckIdx === 1 ? state.viewA : state.viewB;
      var rect = canvas.getBoundingClientRect();
      var ratio = (e.clientX - rect.left) / rect.width;
      var focusSec = view.start + ratio * view.dur;
      var factor = e.deltaY > 0 ? 1.25 : 0.8;
      var newDur = Math.max(4, Math.min(deck.length || 180, view.dur * factor));
      view.dur = newDur;
      view.start = Math.max(0, Math.min(Math.max(0, deck.length - newDur), focusSec - ratio * newDur));
      drawBothCanvases();
      renderWordRibbon(deckIdx === 1 ? $("words_a") : $("words_b"), deck, view, deckIdx);
    }, { passive: false });
  }

  // ------------------------------------------------------------------------- Lyric Ribbon & Pad Banks
  function renderWordRibbon(el, deck, view, deckIdx) {
    if (!deck) return;
    var words = deck.lyric_words || [];
    var hooks = {};
    ((state.wb && state.wb.wordplay && state.wb.wordplay.exact_hooks) || []).forEach(function (h) {
      hooks[String(h).toLowerCase()] = true;
    });
    var inWin = words.filter(function (w) { return w.end >= view.start - 1 && w.start <= view.start + view.dur + 1; });
    if (!inWin.length && (deck.lyric_lines || []).length) {
      // Synthesize clickable line tokens when only line-level LRC is cached
      (deck.lyric_lines || []).forEach(function (ln) {
        if (ln.end >= view.start - 2 && ln.start <= view.start + view.dur + 2) {
          var toks = String(ln.text || "").split(/\s+/).filter(Boolean);
          var step = Math.max(0.25, (ln.end - ln.start) / Math.max(1, toks.length));
          toks.forEach(function (tk, idx) {
            inWin.push({ word: tk, start: +(ln.start + idx * step).toFixed(3), end: +(ln.start + (idx + 1) * step).toFixed(3) });
          });
        }
      });
    }
    if (!inWin.length) {
      el.innerHTML = '<span class="hint">No timestamped words in this window yet — click Fast/Pro Stems above to transcribe &amp; force-align vocals, or Shift+Click the waveform to place a pad.</span>';
      return;
    }
    el.innerHTML = inWin.slice(0, 90).map(function (w) {
      var clean = String(w.word || "").replace(/[^a-zA-Z']/g, "").toLowerCase();
      var isHook = hooks[clean] || hooks[clean.replace(/s$/, "")];
      return '<button type="button" class="w-chip' + (isHook ? " hook" : "") + '" data-word="' + esc(clean || w.word) +
        '" data-start="' + w.start + '" data-end="' + w.end + '" title="' + fmtSec(w.start) + '">' +
        esc(w.word) + "</button>";
    }).join("");

    el.querySelectorAll(".w-chip").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var ws = parseFloat(btn.dataset.start);
        var wd = btn.dataset.word || "hook";
        if (deckIdx === 1) {
          $("wl_word").value = wd;
          snapWordLoop(ws + 0.8);
        } else {
          var cueSec = Math.max(0, ws - 0.045);
          $("wl_bcue").value = cueSec.toFixed(3);
          state.wb.deck_b.pads.A = { slot: "A", sec: +cueSec.toFixed(3), end_sec: null, color: "green", comment: "MIX IN: " + wd };
          renderPadBank($("pads_b"), state.wb.deck_b, 2);
          drawBothCanvases();
        }
      });
    });
  }

  function renderPadBank(el, deck, deckIdx) {
    var keyMap = deckIdx === 1 ? { A: "Q", B: "W", C: "E", D: "R", E: "T", F: "Y", G: "", H: "" }
      : { A: "U", B: "I", C: "O", D: "P", E: "[", F: "]", G: "", H: "" };
    el.innerHTML = PAD_SLOTS.map(function (slot) {
      var p = (deck.pads || {})[slot];
      var colClass = p ? " c-" + String(p.color || "cyan").toLowerCase() : "";
      var timeStr = p ? fmtSec(p.sec) + (p.end_sec ? "↻" : "") : "empty";
      var comm = p ? p.comment : "—";
      return '<button type="button" class="hw-pad' + colClass + '" data-slot="' + slot + '"' + (p ? "" : " disabled") + ">" +
        '<div class="p-top"><span>PAD ' + slot + '</span><span class="p-key">' + (keyMap[slot] ? "[" + keyMap[slot] + "] " : "") + esc(timeStr) + "</span></div>" +
        '<div class="p-lbl">' + esc(comm) + "</div></button>";
    }).join("");
    el.querySelectorAll(".hw-pad").forEach(function (b) {
      b.addEventListener("click", function () { triggerDeckPad(deckIdx, b.dataset.slot); });
    });
    syncPadHighlights();
  }

  // ------------------------------------------------------------------------- Load Pair into Workbench
  function renderWorkbench(wb) {
    stopLiveDecks();
    state.wb = wb;
    var da = wb.deck_a, db = wb.deck_b, tx = wb.transition, sc = wb.stem_clash;

    $("wb_a").value = da.id;
    $("wb_b").value = db.id;
    $("wb-pos-badge").textContent = wb.plan_id
      ? ("Plan #" + wb.plan_id + " · Transition #" + wb.pos + " (" + tx.family + " / " + tx.technique + ")")
      : "Direct Deck Pair";

    $("d1_title").textContent = (da.artist ? da.artist + " – " : "") + da.title;
    $("d1_bpm").innerHTML = "<em>BPM</em>" + da.bpm.toFixed(1);
    $("d1_key").innerHTML = "<em>KEY</em>" + esc(da.camelot || da.key || "—");
    $("d1_stems").innerHTML = "<em>STEMS</em>" + esc(da.waveform.stem_quality || (da.waveform.has_stems ? "ready" : "none"));

    $("d2_title").textContent = (db.artist ? db.artist + " – " : "") + db.title;
    $("d2_bpm").innerHTML = "<em>BPM</em>" + db.bpm.toFixed(1);
    $("d2_key").innerHTML = "<em>KEY</em>" + esc(db.camelot || db.key || "—");
    $("d2_stems").innerHTML = "<em>STEMS</em>" + esc(db.waveform.stem_quality || (db.waveform.has_stems ? "ready" : "none"));

    if (da.waveform.has_stems && db.waveform.has_stems) {
      $("wave_mode").value = "stems";
    }

    renderPadBank($("pads_a"), da, 1);
    renderPadBank($("pads_b"), db, 2);

    // Populate Word-Loop inputs
    var hooks = (wb.wordplay && wb.wordplay.exact_hooks) || [];
    if (hooks.length) $("wl_word").value = hooks[0];
    var padE = da.pads.E;
    $("wl_start").value = padE ? padE.sec.toFixed(3) : Math.max(0, tx.out_done_sec - da.beat_sec).toFixed(3);
    $("wl_end").value = (padE && padE.end_sec) ? padE.end_sec.toFixed(3) : tx.out_done_sec.toFixed(3);
    $("wl_bcue").value = (db.pads.A ? db.pads.A.sec : tx.b_in_sec).toFixed(3);

    // Stem Clash Meters
    function setMeter(mId, vId, pct, warnAt) {
      var p = Math.max(0, Math.min(100, Math.round(pct || 0)));
      $(vId).textContent = p + "%";
      var bar = $(mId);
      bar.querySelector("i").style.width = p + "%";
      if (warnAt) {
        bar.className = "meter-bar" + (p >= warnAt + 20 ? " bad" : p >= warnAt ? " warn" : "");
      }
    }
    setMeter("m_avoc", "v_avoc", sc.a_outro_vocal_pct, 40);
    setMeter("m_bvoc", "v_bvoc", sc.b_intro_vocal_pct, 40);
    setMeter("m_bbass", "v_bbass", Math.max(sc.b_intro_bass_pct, sc.b_intro_kick_pct), 25);
    $("v_harm").textContent = Math.round(sc.harmonic_coherence) + "%";
    $("m_harm").querySelector("i").style.width = Math.round(sc.harmonic_coherence) + "%";

    $("b_stem_pref").value = sc.b_stem_pref || "auto";
    var strips = sc.b_strip_stems || ["drums", "bass"];
    $("st_drums").checked = strips.indexOf("drums") >= 0;
    $("st_bass").checked = strips.indexOf("bass") >= 0;
    $("st_vocals").checked = strips.indexOf("vocals") >= 0;
    $("stem_rec_text").textContent = "Engine advice: " + (sc.recommendation ? sc.recommendation.reason : "clean");

    // Controller Playbook & Technique Selectors
    $("tx_family").value = tx.family === "blend" ? "blend" : "cut";
    $("tx_tech").innerHTML = (wb.techniques_catalog || []).map(function (t) {
      return '<option value="' + esc(t.key) + '"' + (t.key === tx.technique ? " selected" : "") + ">" +
        esc(t.name) + " (" + t.family + ")</option>";
    }).join("");
    $("tx_a_out").value = tx.out_done_bar;
    $("tx_b_in").value = tx.b_in_bar;
    $("tx_b_land").value = tx.b_land_bar;
    $("wb_steps").innerHTML = (tx.deck_steps || []).map(function (s) { return "<li>" + esc(s) + "</li>"; }).join("");

    // Highlight active transition card below
    document.querySelectorAll(".tx").forEach(function (el) {
      el.classList.toggle("active-wb", wb.plan_id && +el.dataset.pos === +wb.pos);
    });

    centerViewsOnTransition();
    preloadDeckBuffers();
  }

  function loadPairIntoWorkbench(opts) {
    var q = [];
    if (opts.plan_id != null && opts.pos != null) {
      q.push("plan_id=" + encodeURIComponent(opts.plan_id));
      q.push("pos=" + encodeURIComponent(opts.pos));
    } else {
      var a = opts.a_id || $("wb_a").value;
      var b = opts.b_id || $("wb_b").value;
      if (!a || !b) return;
      q.push("a_id=" + encodeURIComponent(a));
      q.push("b_id=" + encodeURIComponent(b));
      q.push("profile=" + encodeURIComponent($("profile").value || "festival_edm"));
    }
    return run(api("/api/workbench/pair?" + q.join("&")).then(renderWorkbench));
  }

  function snapWordLoop(overrideExitSec) {
    if (!state.wb) return;
    var da = state.wb.deck_a, db = state.wb.deck_b, tx = state.wb.transition;
    var word = ($("wl_word").value || "girls").trim();
    say('Locating crisp consonant + sibilant "' + word + '" pocket on Deck 1…');
    run(api("/api/workbench/word-loop", {
      method: "POST",
      body: {
        a_id: da.id,
        b_id: db.id,
        loop_word: word,
        target_exit_sec: overrideExitSec != null ? overrideExitSec : tx.out_done_sec,
        b_beat1_sec: tx.b_in_sec,
        loop_beats: parseFloat($("wl_beats").value || "1"),
        tempo_source: $("wl_tempo_src").value || "b",
        stem_quality: da.waveform.stem_quality || "fast",
        save_pads: true
      }
    }).then(function (r) {
      $("wl_start").value = r.loop_start_sec.toFixed(3);
      $("wl_end").value = r.loop_end_sec.toFixed(3);
      $("wl_bcue").value = r.b_cue_sec.toFixed(3);
      $("tx_family").value = "cut";
      $("tx_tech").value = "wordloop";
      da.pads.E = {
        slot: "E", sec: r.loop_start_sec, end_sec: r.loop_end_sec,
        color: "cyan", comment: "WORD LOOP: '" + word + "'"
      };
      db.pads.A = {
        slot: "A", sec: r.b_cue_sec, end_sec: null,
        color: "green", comment: "MIX IN (-" + Math.round(r.b_pickup_ms) + "ms)"
      };
      renderPadBank($("pads_a"), da, 1);
      renderPadBank($("pads_b"), db, 2);
      centerViewsOnTransition();
      preloadDeckBuffers();
      say('Snapped Pad E Word Loop "' + word + '" at ' + fmtSec(r.loop_start_sec) + "–" + fmtSec(r.loop_end_sec) +
          " (" + r.loop_bpm + " BPM) + Deck 2 Pad A at " + fmtSec(r.b_cue_sec) + " (-" + r.b_pickup_ms + "ms pickup). Press [T] then [U] to play live!");
    }));
  }

  function simulateBoard(mode) {
    if (!state.wb) return;
    stopLiveDecks();
    var da = state.wb.deck_a, db = state.wb.deck_b, tx = state.wb.transition;
    var strips = [];
    if ($("st_drums").checked) strips.push("drums");
    if ($("st_bass").checked) strips.push("bass");
    if ($("st_vocals").checked) strips.push("vocals");
    var cleanIntro = $("b_stem_pref").value === "force_clean" ||
      ($("b_stem_pref").value === "auto" && state.wb.stem_clash.recommendation.action === "clean_intro");

    var body = {
      a_id: da.id,
      b_id: db.id,
      mode: mode === "word_loop" ? "word_loop" : ($("tx_family").value === "blend" ? "blend" : "cut"),
      loop_start_sec: parseFloat($("wl_start").value || "0"),
      loop_end_sec: parseFloat($("wl_end").value || "0"),
      loop_repeats: 5,
      a_cut_sec: tx.out_done_sec,
      b_cue_sec: parseFloat($("wl_bcue").value || String(tx.b_in_sec)),
      overlap_sec: ($("tx_family").value === "blend" ? Math.max(4, tx.overlap || 8) * da.bar_sec : 0),
      b_clean_intro: cleanIntro,
      strip_stems: strips
    };
    say("Simulating live controller execution…");
    run(api("/api/workbench/simulate", { method: "POST", body: body }).then(function (r) {
      $("wb_sim_player").innerHTML =
        '<audio controls autoplay style="width:100%;height:30px;margin-top:4px" src="' + esc(r.url) + '"></audio>';
      say("Playing live controller simulation (handoff at " + r.handoff_at_sec + "s).");
    }));
  }

  function saveAndPinWorkbench() {
    if (!state.wb) return;
    var da = state.wb.deck_a, db = state.wb.deck_b;
    var strips = [];
    if ($("st_drums").checked) strips.push("drums");
    if ($("st_bass").checked) strips.push("bass");
    if ($("st_vocals").checked) strips.push("vocals");

    var ls = parseFloat($("wl_start").value);
    var le = parseFloat($("wl_end").value);
    var bc = parseFloat($("wl_bcue").value);
    var padsA = [];
    if (!isNaN(ls) && !isNaN(le) && le > ls + 0.05) {
      padsA.push({
        slot: "E", sec: ls, end_sec: le, color: "cyan",
        comment: "WORD LOOP: '" + ($("wl_word").value || "hook") + "'"
      });
    }
    var padsB = [];
    if (!isNaN(bc)) {
      padsB.push({ slot: "A", sec: bc, end_sec: null, color: "green", comment: "MIX IN" });
    }

    var payload = {
      a_id: da.id,
      b_id: db.id,
      plan_id: state.wb.plan_id,
      pos: state.wb.pos,
      profile: state.wb.profile || $("profile").value || "festival_edm",
      family: $("tx_family").value,
      technique: $("tx_tech").value,
      out_done_bar: parseInt($("tx_a_out").value, 10) || state.wb.transition.out_done_bar,
      b_in_bar: parseInt($("tx_b_in").value, 10) || state.wb.transition.b_in_bar,
      b_land_bar: parseInt($("tx_b_land").value, 10) || state.wb.transition.b_land_bar,
      b_stem_pref: $("b_stem_pref").value,
      b_strip_stems: strips,
      pads_a: padsA,
      pads_b: padsB
    };
    run(api("/api/workbench/pin", { method: "POST", body: payload }).then(function (updated) {
      renderWorkbench(updated);
      if (state.plan && state.plan.plan_id === updated.plan_id) {
        api("/api/plans/" + state.plan.plan_id).then(showPlan);
      }
      say("Saved & pinned controller pads, bar points, and Stem-Clean Intro settings to engine.db.");
    }));
  }

  function separateDeckStems(deckIdx, qual) {
    if (!state.wb) return;
    var deck = deckIdx === 1 ? state.wb.deck_a : state.wb.deck_b;
    say("Running GPU " + qual.toUpperCase() + " 4-stem separation on " + deck.title + " (stored on D:/dj-setbox)…");
    run(api("/api/workbench/stems", {
      method: "POST",
      body: { track_id: deck.id, quality: qual, transcribe: true }
    }).then(function () {
      say("Stems + vocal lyrics ready for " + deck.title + "!");
      return loadPairIntoWorkbench(
        state.wb.plan_id ? { plan_id: state.wb.plan_id, pos: state.wb.pos }
                         : { a_id: state.wb.deck_a.id, b_id: state.wb.deck_b.id }
      );
    }));
  }

  // ------------------------------------------------------------------------- Crate & Set Plan List
  function fillTrackDropdowns() {
    var opts = state.crate.map(function (t, i) {
      return '<option value="' + esc(t.id) + '">' + (i + 1) + ". " + esc(t.title) + " · " + t.bpm + " BPM</option>";
    }).join("");
    ["opener", "closer"].forEach(function (id) {
      $(id).innerHTML = '<option value="">auto</option>' + opts;
    });
    $("wb_a").innerHTML = opts;
    $("wb_b").innerHTML = opts;
    if (state.crate.length >= 2) {
      // Default to Broadway Girls -> ITZY GWBG if present in crate, else #1 -> #2!
      var idxBway = state.crate.findIndex(function (t) { return /broadway girls/i.test(t.title); });
      var iA = idxBway >= 0 && idxBway + 1 < state.crate.length ? idxBway : 0;
      $("wb_a").value = state.crate[iA].id;
      $("wb_b").value = state.crate[iA + 1].id;
      if (!state.wb) {
        loadPairIntoWorkbench({ a_id: state.crate[iA].id, b_id: state.crate[iA + 1].id });
      }
    }
  }

  function loadCrate() {
    var id = $("crate").value;
    if (!id) return;
    state.wb = null;
    run(api("/api/playlists/" + id + "/tracks").then(function (t) {
      state.crate = t;
      fillTrackDropdowns();
      say(t.length + " tracks loaded from crate.");
    }));
    api("/api/plans?playlist_id=" + id).then(function (ps) {
      $("history").innerHTML = '<option value="">—</option>' + ps.map(function (p) {
        return '<option value="' + p.plan_id + '">#' + p.plan_id + " " + esc(p.name) + " (" + p.status + ")</option>";
      }).join("");
    });
  }

  function constraints() {
    var c = Object.assign({}, state.cons || {});
    if ($("opener").value) c.opener = $("opener").value;
    if ($("closer").value) c.closer = $("closer").value;
    if ($("size").value) c.size = +$("size").value;
    c.energy_curve = state.curve.map(function (p) { return [+p[0].toFixed(3), +p[1].toFixed(3)]; });
    return c;
  }

  function showPlan(p) {
    state.plan = p;
    $("actions").hidden = false;
    $("title").textContent = "Plan #" + p.plan_id + " · " + p.name + " · " + p.status;
    $("sheet").href = "/api/plans/" + p.plan_id + "/runsheet";
    var s = p.summary || {};
    $("stats").innerHTML =
      "<span><b>" + s.tracks + "</b>tracks</span>" +
      "<span><b>" + s.blends + "</b>blends</span>" +
      "<span><b>" + s.cuts + "</b>cuts</span>" +
      "<span><b>" + s.cues + "</b>cues</span>" +
      "<span><b>~" + Math.round(s.minutes || 0) + " min</b></span>" +
      "<span><b>" + mmss(s.play_sec_median) + "</b>median play</span>" +
      (p.optimizer ? "<span><b>" + p.optimizer.plan_cost + "</b>cost</span>" : "");

    var en = {};
    state.crate.forEach(function (t) { en[t.id] = t.energy; });
    $("strip").innerHTML = p.tracks.map(function (t, idx) {
      var e = en[t.track_id] == null ? 0.5 : en[t.track_id];
      var posClick = Math.min(p.transitions.length, idx + 1);
      return '<div data-pos="' + posClick + '" style="flex:' + Math.max(1, t.play_sec) +
        ";background:hsl(" + (205 - e * 175) + " 78% " + (46 + e * 10) + '%)" title="' +
        esc(t.pos + ". " + (t.info.title || t.track_id) + " · " + t.info.bpm + " BPM · plays " + mmss(t.play_sec)) + '"></div>';
    }).join("");
    $("strip").querySelectorAll("div[data-pos]").forEach(function (d) {
      d.addEventListener("click", function () {
        loadPairIntoWorkbench({ plan_id: p.plan_id, pos: +d.dataset.pos });
      });
    });

    var maxRisk = Math.max.apply(null, p.transitions.map(function (r) { return r.risk; }).concat([0]));
    $("cards").innerHTML = p.transitions.map(function (r) {
      return '<article class="tx' + (r.risk >= Math.max(3, maxRisk * 0.6) ? " risky" : "") + '" data-pos="' + r.pos + '">' +
        '<div class="num">' + r.pos + "<small>→" + (r.pos + 1) + "</small></div>" +
        "<div>" +
          '<div class="names">' + esc(r.a_title) + " <span>into</span> " + esc(r.b_title) + "</div>" +
          '<div class="meta"><span class="chip ' + (r.family === "cut" ? "cut" : "") + '">' + esc(r.technique) + "</span> " +
          (r.family === "blend" ? r.overlap + "-bar blend" : "cut") +
          " · A out bar " + r.out_done + " · B in bar " + r.b_in + " → drop " + r.b_land + " · risk " + r.risk + "</div>" +
          (r.flags.length ? '<ul class="flags">' + r.flags.map(function (f) { return "<li>" + esc(f) + "</li>"; }).join("") + "</ul>" : "") +
          '<div class="preview-slot" data-pos="' + r.pos + '"></div>' +
        "</div>" +
        '<div class="rate" data-a="' + esc(r.a_id) + '" data-b="' + esc(r.b_id) + '">' +
          '<button type="button" class="primary sm wb-open-btn" data-pos="' + r.pos + '">Workbench</button>' +
          '<button type="button" class="sm prev-btn" data-pos="' + r.pos + '">▶ Hear</button>' +
          '<button type="button" class="sm yes" aria-pressed="' + (r.rating === true) + '">Works</button>' +
          '<button type="button" class="sm no" aria-pressed="' + (r.rating === false) + '">Doesn\'t</button>' +
        "</div></article>";
    }).join("");

    $("cards").querySelectorAll(".wb-open-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        loadPairIntoWorkbench({ plan_id: p.plan_id, pos: +b.dataset.pos });
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
    $("cards").querySelectorAll(".prev-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        var pos = b.dataset.pos;
        var slot = $("cards").querySelector('.preview-slot[data-pos="' + pos + '"]');
        slot.innerHTML = '<audio controls autoplay style="height:28px;margin-top:6px;width:100%;max-width:360px" src="/api/plans/' +
          state.plan.plan_id + "/transitions/" + pos + '/preview"></audio>';
      });
    });
    $("cards").querySelectorAll(".rate button.yes, .rate button.no").forEach(function (b) {
      b.addEventListener("click", function () {
        var box = b.parentNode, works = b.classList.contains("yes");
        api("/api/ratings", {
          method: "POST",
          body: { a: box.dataset.a, b: box.dataset.b, works: works, plan_id: state.plan.plan_id }
        }).then(function () {
          box.querySelectorAll("button.yes, button.no").forEach(function (x) {
            x.setAttribute("aria-pressed", String(x === b));
          });
        }).catch(function (e) { say(e.message, true); });
      });
    });

    if (p.transitions.length && (!state.wb || state.wb.plan_id !== p.plan_id)) {
      var bwayTx = p.transitions.find(function (t) { return /broadway girls/i.test(t.a_title); });
      loadPairIntoWorkbench({ plan_id: p.plan_id, pos: bwayTx ? bwayTx.pos : 1 });
    }
  }

  function twoStep(btn, label, dry, wet) {
    if (state.pending !== btn.id) {
      run(dry().then(function (txt) {
        say(txt + '\n\nPress "' + label + '" again to write (Rekordbox must be closed).');
        state.pending = btn.id;
        btn.textContent = label;
      }));
    } else {
      state.pending = null;
      run(wet().then(function (txt) {
        say(txt);
        btn.textContent = btn.dataset.label;
      }));
    }
  }

  // ------------------------------------------------------------------------- Event Bindings
  attachCanvasInteractions($("cv_a"), 1);
  attachCanvasInteractions($("cv_b"), 2);
  window.addEventListener("resize", drawBothCanvases);

  document.addEventListener("keydown", function (e) {
    var tag = (e.target && e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (e.code === "Space") {
      e.preventDefault();
      stopLiveDecks();
      return;
    }
    var k = (e.key || "").toLowerCase();
    if (D1_KEYS[k]) { e.preventDefault(); triggerDeckPad(1, D1_KEYS[k]); }
    else if (D2_KEYS[k]) { e.preventDefault(); triggerDeckPad(2, D2_KEYS[k]); }
  });

  $("wave_mode").addEventListener("change", drawBothCanvases);
  $("wb_zoom").addEventListener("change", centerViewsOnTransition);
  $("wb_center").addEventListener("click", centerViewsOnTransition);
  $("wb_stop_audio").addEventListener("click", stopLiveDecks);
  $("wb_load_pair").addEventListener("click", function () {
    loadPairIntoWorkbench({ a_id: $("wb_a").value, b_id: $("wb_b").value });
  });
  $("wb_prev_tx").addEventListener("click", function () {
    if (state.wb && state.wb.plan_id && state.wb.pos > 1) {
      loadPairIntoWorkbench({ plan_id: state.wb.plan_id, pos: state.wb.pos - 1 });
    }
  });
  $("wb_next_tx").addEventListener("click", function () {
    if (state.wb && state.wb.plan_id && state.plan && state.wb.pos < state.plan.transitions.length) {
      loadPairIntoWorkbench({ plan_id: state.wb.plan_id, pos: state.wb.pos + 1 });
    }
  });

  $("wl_snap").addEventListener("click", function () { snapWordLoop(null); });
  $("wb_sim_loop").addEventListener("click", function () { simulateBoard("word_loop"); });
  $("wb_sim_plan").addEventListener("click", function () { simulateBoard("plan"); });
  $("wb_pin_save").addEventListener("click", saveAndPinWorkbench);
  $("d1_sep_fast").addEventListener("click", function () { separateDeckStems(1, "fast"); });
  $("d1_sep_pro").addEventListener("click", function () { separateDeckStems(1, "pro"); });
  $("d2_sep_fast").addEventListener("click", function () { separateDeckStems(2, "fast"); });
  $("d2_sep_pro").addEventListener("click", function () { separateDeckStems(2, "pro"); });

  $("crate").addEventListener("change", loadCrate);
  $("history").addEventListener("change", function () {
    if (this.value) run(api("/api/plans/" + this.value).then(showPlan));
  });
  $("plan").addEventListener("click", function () {
    run(api("/api/plan", {
      method: "POST",
      body: {
        playlist_id: $("crate").value,
        profile: $("profile").value,
        opener: $("opener").value || null,
        closer: $("closer").value || null,
        respect_cues: $("respect_cues").checked
      }
    }).then(function (p) { showPlan(p); say(""); }));
  });
  $("opt").addEventListener("click", function () {
    say("Optimizing set order & phrasing…");
    run(api("/api/optimize", {
      method: "POST",
      body: {
        playlist_id: $("crate").value,
        profile: $("profile").value,
        constraints: constraints(),
        respect_cues: $("respect_cues").checked
      }
    }).then(function (p) {
      showPlan(p);
      say(p.optimizer.violations.length ? "Unmet: " + p.optimizer.violations.join(", ") : "Optimization complete.");
    }));
  });
  $("deep").addEventListener("click", function () {
    var id = $("crate").value;
    if (!id) return;
    say("Running crate-wide harmony, lyrics & neural check…");
    run(api("/api/playlists/" + id + "/deep", {
      method: "POST",
      body: {
        transcribe_missing: $("whisper").checked,
        run_ml: $("batch_ml").checked
      }
    }).then(function (d) {
      say("Deep pass complete: " + d.tracks_analyzed + " tracks · " + d.decoded_harmony_count +
          " local keys · " + d.synced_lyrics_count + " synced lyrics · " +
          (d.wordplay_pairs || []).length + " wordplay pairs.");
    }));
  });
  $("parse").addEventListener("click", function () {
    run(api("/api/constraints/parse", {
      method: "POST",
      body: { text: $("ask").value, playlist_id: $("crate").value }
    }).then(function (c) {
      state.cons = c;
      if (c.energy_curve && c.energy_curve.length > 1) { state.curve = c.energy_curve; drawCurve(); }
      if (c.opener) $("opener").value = c.opener;
      if (c.closer) $("closer").value = c.closer;
      if (c.size) $("size").value = c.size;
      say("Parsed constraints:\n" + JSON.stringify(c, null, 1));
    }));
  });

  function deckOpts() {
    return { safety_loops: $("safety").checked, pad_mode: $("pads").checked ? "abcd" : "none" };
  }

  $("board_pack").addEventListener("click", function () {
    if (!state.plan) return;
    say("Building Board-First Rekordbox Pack (single-track Stem-Clean Intros where needed + Pads A-E XML)…");
    run(api("/api/plans/" + state.plan.plan_id + "/board-pack", {
      method: "POST",
      body: { mode: "board_first", stem_quality: "pro" }
    }).then(function (m) {
      say("Board Pack ready in " + m.edits_dir + "!\n" +
          "Tracks: " + m.final_playlist_count + " (zero 2-in-1 mashups!) · " +
          "Stem-Clean Intros rendered: " + m.option_a_clean_intros + " · " +
          "Word-Loop Pads pinned: " + m.board_word_loop_pads + "\n" +
          "Downloading rekordbox_edits.xml now…");
      window.location = m.xml_download_url;
    }));
  });

  $("diff").addEventListener("click", function () {
    var o = deckOpts();
    run(api("/api/plans/" + state.plan.plan_id + "/diff?safety_loops=" + o.safety_loops + "&pad_mode=" + o.pad_mode).then(function (d) {
      say("Diff vs master.db: add " + d.counts.add + ", delete " + d.counts.delete + " (engine-owned only), adopt " +
          d.counts.adopt + ", keep " + d.counts.keep + " [safety_loops=" + d.safety_loops + ", pads=" + d.pad_mode +
          "].\nLeaves " + d.counts.foreign + " hand-set cues untouched.");
    }));
  });

  $("apply").dataset.label = $("apply").textContent;
  $("apply").addEventListener("click", function () {
    var id = state.plan.plan_id;
    twoStep(this, "Confirm Write to master.db", function () {
      var o = deckOpts();
      return api("/api/plans/" + id + "/apply", {
        method: "POST", body: { dry_run: true, safety_loops: o.safety_loops, pad_mode: o.pad_mode }
      }).then(function (d) {
        return "Dry run: add " + d.counts.add + ", delete " + d.counts.delete + ", adopt " + d.counts.adopt +
               ". Hand-set cues untouched: " + d.counts.foreign + ".";
      });
    }, function () {
      var o = deckOpts();
      return api("/api/plans/" + id + "/apply", {
        method: "POST", body: { dry_run: false, safety_loops: o.safety_loops, pad_mode: o.pad_mode }
      }).then(function (d) {
        return (d.ok ? "Written & verified! " : "Written with warnings: ") +
               "Added " + d.added + ", deleted " + d.deleted + ".\nBackup: " + (d.rollback || "none");
      });
    });
  });

  $("stage").dataset.label = $("stage").textContent;
  $("stage").addEventListener("click", function () {
    var id = state.plan.plan_id;
    function fmt(d) {
      return d.deck_steps.map(function (s) {
        return "#" + s.pos + " " + s.a + " → " + s.b + " (" + s.technique + ", risk " + s.risk + ")\n  " + s.steps.join("\n  ");
      }).join("\n\n");
    }
    twoStep(this, "Confirm Stage Audition", function () {
      return api("/api/plans/" + id + "/audition", { method: "POST", body: { limit: 8, dry_run: true } }).then(function (d) {
        return "Riskiest " + d.pairs + " pairs:\n\n" + fmt(d);
      });
    }, function () {
      return api("/api/plans/" + id + "/audition", { method: "POST", body: { limit: 8, dry_run: false } }).then(function (d) {
        return 'Playlist "' + d.playlist.name + '" staged with ' + d.playlist.tracks + " tracks.\n\n" + fmt(d);
      });
    });
  });

  $("collect").addEventListener("click", function () {
    run(api("/api/plans/" + state.plan.plan_id + "/collect", { method: "POST" }).then(function (d) {
      say("Collected " + d.rated.length + " ratings from Rekordbox.");
      return api("/api/plans/" + state.plan.plan_id).then(showPlan);
    }));
  });

  $("train").addEventListener("click", function () {
    run(api("/api/train", { method: "POST", body: { profile: state.plan.profile } }).then(function (d) {
      say(JSON.stringify(d, null, 1));
    }));
  });

  $("export").addEventListener("change", function () {
    if (this.value && state.plan) {
      window.location = "/api/plans/" + state.plan.plan_id + "/export/" + this.value;
      this.value = "";
    }
  });

  // ------------------------------------------------------------------------- Boot
  drawCurve();

  function applyHydratedState(data) {
    if (!data) return;
    $("rb").textContent = data.rekordbox_running ? "Rekordbox OPEN · XML export ready" : "Rekordbox CLOSED · direct DB writes ready";
    $("rb").className = "pill " + (data.rekordbox_running ? "on" : "ok");
    if (data.ml && data.ml.backends) {
      var b = data.ml.backends;
      $("gpu").textContent = (b.cuda ? "CUDA GPU" : "CPU") +
        (b.roformer ? " · BS-RoFormer" : "") +
        (b.beat_this ? " · BeatThis!" : "") +
        " · " + (data.ml.media_root || "D:/dj-setbox");
    }
    if (data.profiles) {
      var def = data.profiles.festival_edm ? "festival_edm" : "kpop";
      $("profile").innerHTML = Object.keys(data.profiles).map(function (k) {
        return '<option value="' + k + '"' + (k === def ? " selected" : "") + ">" + k + " · " + esc(data.profiles[k]) + "</option>";
      }).join("");
    }
    if (data.playlists) {
      $("crate").innerHTML = data.playlists.map(function (p) {
        var sel = p.id === data.playlist_id ? " selected" : "";
        return '<option value="' + esc(p.id) + '"' + sel + ">" + esc(p.name) + " (" + p.tracks + ")</option>";
      }).join("");
    }
    if (data.crate) {
      state.crate = data.crate;
      fillTrackDropdowns();
    }
    if (data.workbench) {
      renderWorkbench(data.workbench);
    }
  }

  window.__SETBOX_HYDRATE__ = applyHydratedState;

  if (window.__SETBOX_MCP__ && window.__SETBOX_MCP__.boot) {
    window.__SETBOX_MCP__.boot(applyHydratedState);
  } else {
    api("/api/health").then(function (h) {
      $("rb").textContent = h.rekordbox_running ? "Rekordbox OPEN · XML export ready" : "Rekordbox CLOSED · direct DB writes ready";
      $("rb").className = "pill " + (h.rekordbox_running ? "on" : "ok");
      if (h.ml && h.ml.backends) {
        var b = h.ml.backends;
        $("gpu").textContent = (b.cuda ? "CUDA GPU" : "CPU") +
          (b.roformer ? " · BS-RoFormer" : "") +
          (b.beat_this ? " · BeatThis!" : "") +
          " · " + (h.ml.media_root || "D:/dj-setbox");
      }
      $("llm").textContent = h.llm ? "LLM constraints: ON" : "LLM constraints: OFF";
      state.llm = h.llm;
      $("parse").disabled = !h.llm;
    });

    api("/api/profiles").then(function (p) {
      var def = p.festival_edm ? "festival_edm" : "kpop";
      $("profile").innerHTML = Object.keys(p).map(function (k) {
        return '<option value="' + k + '"' + (k === def ? " selected" : "") + ">" + k + " · " + esc(p[k]) + "</option>";
      }).join("");
    });

    api("/api/playlists").then(function (ps) {
      $("crate").innerHTML = ps.map(function (p) {
        var sel = /kkg drop set v5/i.test(p.name) ? " selected" : "";
        return '<option value="' + esc(p.id) + '"' + sel + ">" + esc(p.name) + " (" + p.tracks + ")</option>";
      }).join("");
      loadCrate();
    });
  }
})();
