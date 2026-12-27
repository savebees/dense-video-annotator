(() => {
  "use strict";
  const state = { runs: [], selectedRun: null, detail: null, selectedVideo: null, activeTab: "events", qa: null, filter: "" };

  const $ = (id) => document.getElementById(id);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmtSec = (value) => value == null ? "—" : `${Number(value).toFixed(1)}s`;
  const fmtTime = (ms) => {
    const s = Math.floor(ms / 1000), m = Math.floor(s / 60), h = Math.floor(m / 60);
    return h ? `${h}:${String(m % 60).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}` : `${m}:${String(s % 60).padStart(2, "0")}`;
  };

  async function api(path, options) {
    const response = await fetch(path, options);
    let data = null;
    try { data = await response.json(); } catch { /* non-JSON */ }
    if (!response.ok) throw new Error((data && data.error) || `HTTP ${response.status}`);
    return data;
  }
  function toast(message, sticky) {
    const el = $("toast"); el.textContent = message; el.classList.remove("hidden");
    if (!sticky) setTimeout(() => el.classList.add("hidden"), 3200);
  }

  async function loadRuns(keepSelection) {
    const data = await api("/api/runs");
    state.runs = data.runs || [];
    renderRuns();
    if (keepSelection && state.selectedRun) selectRun(state.selectedRun, { silent: true });
  }

  function renderRuns() {
    const host = $("runs-cards"); host.innerHTML = "";
    $("runs-empty").classList.toggle("hidden", state.runs.length > 0);
    for (const run of state.runs) {
      const total = Math.max(1, run.videos || 0);
      const done = (run.succeeded || 0) + (run.failed || 0);
      const live = run.job || {};
      const status = live.status || run.status;
      const card = document.createElement("div");
      card.className = "card" + (run.run_id === state.selectedRun ? " selected" : "");
      card.innerHTML = `
        <div class="row"><span class="runid" title="${esc(run.run_id)}">${esc(run.run_id)}</span><span class="badge ${esc(status)}">${esc(status)}</span></div>
        <div class="muted" style="margin-top:4px">${run.succeeded || 0}/${run.videos || 0} done${run.failed ? ` · ${run.failed} failed` : ""}${live.progress && live.progress.current_video ? ` · now: ${esc(live.progress.current_video)}` : ""}</div>
        <div class="bar"><i style="width:${Math.min(100, Math.round(done / total * 100))}%"></i></div>
        <div class="muted" style="margin-top:6px">${run.duration_sec != null ? `took ${fmtSec(run.duration_sec)} · ` : ""}${esc((run.created_at || "").slice(0, 19).replace("T", " "))}</div>`;
      card.onclick = () => selectRun(run.run_id);
      host.appendChild(card);
    }
  }

  async function selectRun(runId, opts = {}) {
    state.selectedRun = runId;
    renderRuns();
    $("run-panel").classList.remove("hidden");
    $("run-title").textContent = runId;
    try {
      const detail = await api(`/api/runs/${encodeURIComponent(runId)}`);
      state.detail = detail;
      renderRunDetail();
      if (!opts.silent) {
        const first = detail.annotations[0] || null;
        state.selectedVideo = first ? first.video_id : (detail.failures[0] ? detail.failures[0].video_id : null);
        state.qa = null;
        renderVideo();
      }
    } catch (error) { toast(`Cannot open run: ${error.message}`); }
  }

  function renderRunDetail() {
    const d = state.detail, s = d.summary || {};
    const total = s.videos ?? d.dataset.videos ?? (d.annotations.length + d.failures.length);
    $("run-meta").textContent = `${total} videos · created ${esc(d.dataset.manifest || "")} · sha ${esc((d.dataset.sha256 || "").slice(0, 10))}`;
    $("run-summary").innerHTML = `
      <div class="stat"><b>${s.succeeded ?? d.annotations.length}</b><span>succeeded</span></div>
      <div class="stat"><b>${s.failed ?? d.failures.length}</b><span>failed</span></div>
      <div class="stat"><b>${total}</b><span>videos</span></div>
      <div class="stat"><b>${s.duration_sec != null ? fmtSec(s.duration_sec) : "…"}</b><span>duration</span></div>`;
    $("rerun").hidden = !(state.runs.find((r) => r.run_id === d.run_id)?.job) && !d.failures.length;
    renderFailures();
    renderVideoList();
  }

  function renderFailures() {
    const failures = state.detail.failures || [];
    const block = $("failures-block"); block.classList.toggle("hidden", failures.length === 0);
    $("failures-list").innerHTML = failures.map((f) => `
      <div class="fitem"><b>${esc(f.video_id)}</b> · stage <code>${esc(f.stage || "unknown")}</code> · ${esc(f.error_type)}: ${esc(f.message)}</div>`).join("");
  }

  function renderVideoList() {
    const d = state.detail;
    const rows = [];
    for (const record of d.annotations) rows.push({ id: record.video_id, ok: true });
    const okIds = new Set(d.annotations.map((a) => a.video_id));
    for (const failure of d.failures) if (!okIds.has(failure.video_id)) rows.push({ id: failure.video_id, ok: false });
    const filter = state.filter.trim().toLowerCase();
    $("video-list").innerHTML = rows.filter((r) => r.id.toLowerCase().includes(filter)).map((r) => `
      <div class="vrow ${r.id === state.selectedVideo ? "selected" : ""}" data-id="${esc(r.id)}">
        <span>${esc(r.id)}</span>${r.ok ? "<small>done</small>" : '<small class="fail">failed</small>'}
      </div>`).join("") || '<div class="muted" style="padding:8px">No matching videos</div>';
    for (const row of $("video-list").querySelectorAll(".vrow")) {
      row.onclick = () => { state.selectedVideo = row.dataset.id; state.qa = null; state.activeTab = "events"; renderVideoList(); renderVideo(); };
    }
  }

  async function renderVideo() {
    const host = $("video-detail");
    if (!state.selectedVideo) { host.innerHTML = '<div class="empty">Select a video</div>'; return; }
    const d = state.detail, videoId = state.selectedVideo;
    const record = d.annotations.find((a) => a.video_id === videoId);
    const failure = d.failures.find((f) => f.video_id === videoId);
    if (!record) {
      host.innerHTML = `<div class="empty"><h3>${esc(videoId)} failed</h3><p>${esc(failure?.message || "Not annotated yet")}</p></div>`;
      return;
    }
    const media = d.media && d.media[videoId] ? `<div class="player"><video controls preload="metadata" src="${esc(d.media[videoId])}"></video></div>` : '<div class="empty">Source video is not available for this run (started from the CLI).</div>';
    const captions = Object.entries(record.captions || {}).map(([k, v]) => `<div class="cap"><h4>${esc(k)}</h4><p>${esc(v)}</p></div>`).join("");
    const events = record.events || [];
    const segments = events.map((event, index) => `<div class="seg ${index === 0 ? "" : ""}" data-i="${index}" title="${esc(event.event_id)} · ${fmtTime(event.start_ms)}–${fmtTime(event.end_ms)}"></div>`).join("");
    const eventList = events.map((event, index) => `
      <div class="event" data-i="${index}">
        <div class="etime">${esc(event.event_id)} · ${fmtTime(event.start_ms)} – ${fmtTime(event.end_ms)} <span class="muted">(${event.start_ms}–${event.end_ms} ms · frames ${esc((event.evidence_frames_ms || []).join(", "))})</span></div>
        <div>${esc(event.caption)}</div>
      </div>`).join("");
    host.innerHTML = `
      ${media}
      <div class="timeline">${segments}</div>
      <div class="tabs">
        <div class="tab ${state.activeTab === "events" ? "active" : ""}" data-tab="events">Events (${events.length})</div>
        <div class="tab ${state.activeTab === "captions" ? "active" : ""}" data-tab="captions">Captions (5)</div>
        <div class="tab ${state.activeTab === "qa" ? "active" : ""}" data-tab="qa">QA</div>
        <div class="tab ${state.activeTab === "json" ? "active" : ""}" data-tab="json">JSON</div>
      </div>
      <div id="tab-body"></div>`;
    const videoEl = host.querySelector("video");
    host.querySelectorAll(".seg").forEach((seg) => {
      seg.onclick = () => {
        const event = events[Number(seg.dataset.i)];
        if (videoEl) { videoEl.currentTime = event.start_ms / 1000; videoEl.play().catch(() => {}); }
        host.querySelectorAll(".event").forEach((el) => el.classList.toggle("active", el.dataset.i === seg.dataset.i));
      };
    });
    host.querySelectorAll(".event").forEach((el) => {
      el.onclick = () => {
        const event = events[Number(el.dataset.i)];
        if (videoEl) { videoEl.currentTime = event.start_ms / 1000; videoEl.play().catch(() => {}); }
        host.querySelectorAll(".event").forEach((other) => other.classList.toggle("active", other === el));
      };
    });
    host.querySelectorAll(".tab").forEach((tab) => {
      tab.onclick = () => { state.activeTab = tab.dataset.tab; renderVideo(); };
    });
    const body = $("tab-body");
    if (state.activeTab === "events") body.innerHTML = eventList || '<div class="empty">No events</div>';
    else if (state.activeTab === "captions") body.innerHTML = captions;
    else if (state.activeTab === "json") body.innerHTML = `<pre>${esc(JSON.stringify(record, null, 2))}</pre>`;
    else body.innerHTML = await qaHtml();
  }

  async function qaHtml() {
    if (state.qa) return state.qa;
    const ready = (state.detail.qa_ready || []).includes(state.selectedVideo);
    let qa;
    try {
      if (ready) qa = (await api(`/api/videos/${encodeURIComponent(state.selectedVideo)}/qa`)).examples;
      else {
        // Not generated yet: build on demand from the saved annotation (template + choice questions).
        const generated = await api(`/api/runs/${encodeURIComponent(state.selectedRun)}/qa`, { method: "POST" });
        state.detail.qa_ready = (await api(`/api/runs/${encodeURIComponent(state.selectedRun)}`)).qa_ready || [];
        qa = generated.qa.find((d) => d.video_id === state.selectedVideo).examples;
      }
    } catch (error) { return `<div class="empty">QA unavailable: ${esc(error.message)}</div>`; }
    state.qa = qa.map((qa, index) => `
      <div class="qa">
        <span class="task">${esc(qa.task)}</span>
        <div class="q">${esc(qa.question)}</div>
        <p class="a">${esc(qa.answer)}</p>
        ${qa.choices ? `<ol class="choices">${qa.choices.map((c) => `<li>${esc(c)}</li>`).join("")}</ol>` : ""}
        <div class="prov">events: ${esc((qa.provenance.event_ids || []).join(", "))} · frames: ${esc((qa.provenance.evidence_frames_ms || []).join(", ") || "—")}</div>
      </div>`).join("");
    return state.qa;
  }

  async function startRun() {
    const msg = $("new-run-msg"); msg.textContent = "";
    const manifest = $("manifest").value.trim();
    if (!manifest) { msg.textContent = "Manifest JSONL is required."; return; }
    let config;
    try { config = JSON.parse($("config").value); } catch (error) { msg.textContent = `Config is not valid JSON: ${error.message}`; return; }
    const button = $("start-run"); button.disabled = true; button.textContent = "Starting…";
    try {
      const job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
        manifest, config, split: $("split").value.trim() || undefined, run_id: $("run-id").value.trim() || undefined, base_dir: $("base-dir").value.trim() || undefined,
      }) });
      toast(`Run ${job.run_id} started`);
      $("new-run").classList.add("hidden");
      await loadRuns();
      selectRun(job.run_id);
      pollJob(job.job_id);
    } catch (error) { msg.textContent = error.message; }
    finally { button.disabled = false; button.textContent = "Start annotation"; }
  }

  async function pollJob(jobId) {
    for (let i = 0; i < 2400; i++) {
      await new Promise((resolve) => setTimeout(resolve, 1000));
      let job;
      try { job = await api(`/api/jobs/${encodeURIComponent(jobId)}`); } catch { return; }
      await loadRuns();
      if (state.selectedRun === job.run_id) { await selectRun(job.run_id, { silent: true }); renderVideo(); }
      if (job.status !== "queued" && job.status !== "running") { toast(`Run ${job.run_id}: ${job.status}${job.error ? ` (${job.error})` : ""}`); await loadRuns(); return; }
    }
  }

  async function checkConfig() {
    const msg = $("new-run-msg"); msg.style.color = "#65708a";
    try {
      const parsed = JSON.parse($("config").value);
      const checked = await api("/api/config/validate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(parsed) });
      msg.textContent = `Config OK: vlm ${checked.config.vlm.model} · llm ${checked.config.llm.model}`;
    } catch (error) { msg.style.color = "#b42318"; msg.textContent = error.message; }
  }

  async function buildManifest() {
    const msg = $("new-run-msg"); msg.style.color = "#b42318";
    const paths = $("video-paths").value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    if (!paths.length) { msg.textContent = "Enter one local video path per line."; return; }
    try {
      const data = await api("/api/manifest", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ videos: paths, split: $("split").value.trim() || undefined }) });
      $("manifest").value = data.manifest.trim();
      msg.style.color = "#65708a"; msg.textContent = `Manifest built for ${paths.length} video(s)`;
    } catch (error) { msg.textContent = error.message; }
  }

  async function init() {
    try { const data = await api("/api/config/defaults"); $("config").value = JSON.stringify(data, null, 2); }
    catch { $("config").value = "{}"; }
    $("store-path").textContent = location.origin;
    $("toggle-new").onclick = () => $("new-run").classList.toggle("hidden");
    $("refresh-runs").onclick = () => loadRuns(true);
    $("start-run").onclick = startRun;
    $("check-config").onclick = checkConfig;
    $("build-manifest").onclick = buildManifest;
    $("pick-manifest").onclick = () => $("manifest-file").click();
    $("manifest-file").onchange = async (e) => { const file = e.target.files[0]; if (file) $("manifest").value = await file.text(); };
    $("video-filter").oninput = (e) => { state.filter = e.target.value; renderVideoList(); };
    $("gen-qa").onclick = async () => {
      if (!state.selectedRun) return;
      $("gen-qa").disabled = true;
      try { await api(`/api/runs/${encodeURIComponent(state.selectedRun)}/qa`, { method: "POST" }); state.qa = null; state.activeTab = "qa"; renderVideo(); toast("QA generated from annotations"); }
      catch (error) { toast(error.message); } finally { $("gen-qa").disabled = false; }
    };
    $("export-json").onclick = () => { if (state.selectedRun) window.location = `/api/runs/${encodeURIComponent(state.selectedRun)}/export?format=json`; };
    $("export-csv").onclick = () => { if (state.selectedRun) window.location = `/api/runs/${encodeURIComponent(state.selectedRun)}/export?format=csv`; };
    $("rerun").onclick = async () => {
      if (!state.selectedRun) return;
      try { const job = await api("/api/jobs/resume", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run_id: state.selectedRun }) }); toast(`Resuming ${job.run_id}`); pollJob(job.job_id); }
      catch (error) { toast(error.message); }
    };
    await loadRuns();
  }
  document.addEventListener("DOMContentLoaded", init);
})();
