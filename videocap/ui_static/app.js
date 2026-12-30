(() => {
  "use strict";
  const state = { runs: [], selectedRun: null, detail: null, selectedVideo: null, activeTab: "events", qa: null, filter: "", qaStatus: null, qaReport: null, qaJobPolling: false, revisionNumber: null, revisionBase: "previous", hideOriginal: false, history: {} };
  const STATUS_LABELS = { queued: "queued", running: "running", completed: "completed", done_with_failures: "partly failed", failed: "failed", interrupted: "interrupted", partial: "partial", cancelled: "cancelled" };
  const liveRefresh = { timer: null, lastRefresh: 0 };

  const $ = (id) => document.getElementById(id);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmtSec = (value) => value == null ? "—" : `${Number(value).toFixed(1)}s`;
  const fmtTime = (ms) => {
    const s = Math.floor(ms / 1000), m = Math.floor(s / 60), h = Math.floor(m / 60);
    return h ? `${h}:${String(m % 60).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}` : `${m}:${String(s % 60).padStart(2, "0")}`;
  };

  // Optional access token: ?token=... on first load is remembered for this browser tab and
  // attached to API calls and the SSE stream (EventSource cannot set custom headers).
  const accessToken = (() => {
    try {
      const url = new URL(location.href);
      const fromUrl = url.searchParams.get("token");
      if (fromUrl) { sessionStorage.setItem("videocap_ui_token", fromUrl); url.searchParams.delete("token"); history.replaceState(null, "", url.toString()); return fromUrl; }
      return sessionStorage.getItem("videocap_ui_token") || "";
    } catch { return ""; }
  })();
  const withToken = (path) => {
    if (!accessToken) return path;
    const sep = path.includes("?") ? "&" : "?";
    return `${path}${sep}token=${encodeURIComponent(accessToken)}`;
  };

  async function api(path, options) {
    const init = options ? { ...options } : {};
    if (accessToken) init.headers = { ...(init.headers || {}), "X-VideoCap-Token": accessToken };
    const response = await fetch(path, init);
    let data = null;
    try { data = await response.json(); } catch { /* non-JSON */ }
    if (!response.ok) throw new Error((data && data.error) || `HTTP ${response.status}`);
    return data;
  }
  function toast(message, sticky) {
    const el = $("toast"); el.textContent = message; el.classList.remove("hidden");
    if (!sticky) setTimeout(() => el.classList.add("hidden"), 3200);
  }

  function scheduleIfLive() {
    const hasActive = state.runs.some((run) => run.job && ["queued", "running"].includes(run.job.status)) || state.runs.some((run) => ["queued", "running"].includes(run.status));
    if (hasActive && !liveRefresh.timer) {
      liveRefresh.timer = setInterval(async () => {
        if (Date.now() - liveRefresh.lastRefresh < 10000) return;
        liveRefresh.lastRefresh = Date.now();
        try { await loadRuns(true); } catch { /* transient */ }
        if (!state.runs.some((run) => ["queued", "running"].includes(run.status) || (run.job && ["queued", "running"].includes(run.job.status)))) {
          clearInterval(liveRefresh.timer); liveRefresh.timer = null;
        }
      }, 2500);
    }
  }

  async function loadRuns(keepSelection, opts = {}) {
    const data = await api("/api/runs");
    state.runs = data.runs || [];
    const summaryButton = $("qa-summary-run");
    if (summaryButton) summaryButton.hidden = state.runs.length === 0;
    renderRuns();
    scheduleIfLive();
    if (keepSelection && state.selectedRun) {
      // Refresh the open run without resetting the selected video or active tab.
      try {
        const changed = state.runs.find((run) => run.run_id === state.selectedRun);
        const signature = JSON.stringify(changed ? { status: changed.status, job: changed.job && changed.job.status, progress: changed.progress } : null);
        if (opts.forceDetail !== true && Date.now() - liveRefresh.lastRefresh < 400 && signature === liveRefresh.signature) return;
        liveRefresh.lastRefresh = Date.now();
        liveRefresh.signature = signature;
        state.detail = await api(`/api/runs/${encodeURIComponent(state.selectedRun)}`);
        renderRunDetail();
        if (!opts.skipVideo) await renderVideo();
      } catch { /* keep previous detail */ }
    }
  }

  function connectEvents() {
    if (!("EventSource" in window)) { setInterval(() => loadRuns(true), 5000); return; }
    try {
      const source = new EventSource(withToken("/api/events"));
      source.addEventListener("update", () => { loadRuns(true).catch(() => {}); });
      source.onerror = () => { /* browser retries automatically */ };
    } catch { setInterval(() => loadRuns(true), 5000); }
  }

  function renderRuns() {
    const host = $("runs-cards"); host.innerHTML = "";
    $("runs-empty").classList.toggle("hidden", state.runs.length > 0);
    for (const run of state.runs) {
      const total = Math.max(1, run.videos || 0);
      const done = (run.succeeded || 0) + (run.failed || 0);
      const live = run.job || {};
      const status = live.status || run.status;
      const statusLabel = STATUS_LABELS[status] || status;
      const card = document.createElement("div");
      card.className = "card" + (run.run_id === state.selectedRun ? " selected" : "");
      card.innerHTML = `
        <div class="row"><span class="runid" title="${esc(run.run_id)}">${esc(run.run_id)}</span><span class="badge ${esc(status)}" title="${esc(status)}">${esc(statusLabel)}</span></div>
        <div class="muted" style="margin-top:4px">${run.succeeded || 0}/${run.videos || 0} done${run.failed ? ` · ${run.failed} failed` : ""}${live.progress && live.progress.current_video ? ` · now: ${esc(live.progress.current_video)}` : ""}</div>
        <div class="bar"><i style="width:${Math.min(100, Math.round(done / total * 100))}%"></i></div>
        ${live.progress && live.progress.stage ? `<div class="progress-line">stage: ${esc(live.progress.stage)}${live.progress.stage_details && live.progress.stage_details.total ? ` (${live.progress.stage_details.done || 0}/${live.progress.stage_details.total})` : ""}</div>` : ""}
        <div class="muted" style="margin-top:6px">${run.duration_sec != null ? `took ${fmtSec(run.duration_sec)} · ` : ""}${esc((run.created_at || "").slice(0, 19).replace("T", " "))}</div>
        ${live.job_id && ["queued", "running"].includes(live.status) ? `<div class="actions" style="margin-top:6px"><button class="ghost small cancel-btn" data-job="${esc(live.job_id)}">Cancel</button></div>` : ""}`;
      card.onclick = () => selectRun(run.run_id);
      host.appendChild(card);
    }
    host.querySelectorAll(".cancel-btn").forEach((btn) => {
      btn.onclick = async (event) => {
        event.stopPropagation();
        btn.disabled = true;
        try { await api(`/api/jobs/${encodeURIComponent(btn.dataset.job)}/cancel`, { method: "POST" }); toast("Cancellation requested"); await loadRuns(true); }
        catch (error) { toast(error.message); btn.disabled = false; }
      };
    });
  }

  async function resumeInterrupted() {
    if (!state.selectedRun) return;
    try {
      const job = await api("/api/jobs/resume", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run_id: state.selectedRun }) });
      toast(`Resuming ${job.run_id}`);
      await loadRuns(true);
      pollJob(job.job_id);
    } catch (error) { toast(error.message); }
  }

  async function selectRun(runId, opts = {}) {
    state.selectedRun = runId;
    renderRuns();
    $("run-panel").classList.remove("hidden");
    $("run-title").textContent = runId;
    try {
      const detail = await api(`/api/runs/${encodeURIComponent(runId)}`);
      state.detail = detail;
      try {
        state.qaStatus = await api(`/api/runs/${encodeURIComponent(runId)}/qa-status`);
        await loadQaReport(runId);
        if (state.qaStatus.job && ["queued", "running"].includes(state.qaStatus.job.status)) pollQaJob(runId, state.qaStatus.job.job_id);
      } catch { state.qaStatus = null; state.qaReport = null; }
      renderRunDetail();
      if (!opts.silent) {
        const first = detail.annotations[0] || null;
        state.selectedVideo = first ? first.video_id : (detail.failures[0] ? detail.failures[0].video_id : null);
        state.qa = null; state.revisionNumber = null; state.hideOriginal = false;
        renderVideo();
      }
    } catch (error) { toast(`Cannot open run: ${error.message}`); }
  }

  function renderRunDetail() {
    const d = state.detail, s = d.summary || {};
    const total = s.videos ?? d.dataset.videos ?? (d.annotations.length + d.failures.length);
    const revs = d.revisions ? Object.keys(d.revisions).length : 0;
    $("run-meta").textContent = `${total} videos · created ${esc(d.dataset.manifest || "")} · sha ${esc((d.dataset.sha256 || "").slice(0, 10))}${revs ? ` · ${revs} human revision(s)` : ""}`;
    $("run-summary").innerHTML = `
      <div class="stat"><b>${s.succeeded ?? d.annotations.length}</b><span>succeeded</span></div>
      <div class="stat"><b>${s.failed ?? d.failures.length}</b><span>failed</span></div>
      <div class="stat"><b>${total}</b><span>videos</span></div>
      <div class="stat"><b>${s.duration_sec != null ? fmtSec(s.duration_sec) : "…"}</b><span>duration</span></div>`;
    const runState = state.runs.find((r) => r.run_id === d.run_id);
    $("rerun").hidden = !(runState && runState.job) && !d.failures.length;
    $("rerun").textContent = runState && runState.job && runState.job.status === "cancelled" ? "Continue interrupted run" : "Retry failed videos";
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
      row.onclick = () => { state.selectedVideo = row.dataset.id; state.qa = null; state.activeTab = "events"; state.revisionNumber = null; state.hideOriginal = false; renderVideoList(); renderVideo(); };
    }
  }

  async function renderVideo() {
    const host = $("video-detail");
    if (!state.selectedVideo) { host.innerHTML = '<div class="empty">Select a video</div>'; return; }
    const d = state.detail, videoId = state.selectedVideo;
    const latest = d.annotations.find((a) => a.video_id === videoId);
    const original = d.annotations_original && d.annotations_original.find((a) => a.video_id === videoId);
    const revMeta = state.revisionNumber != null ? state.history[`${state.selectedRun}:${videoId}:${state.revisionNumber}:${state.revisionBase}`] : null;
    const record = revMeta ? ((revMeta.to_revision === 0 || state.hideOriginal) ? original : latest) : (state.hideOriginal ? original : latest);
    const failure = d.failures.find((f) => f.video_id === videoId);
    if (!record && latest) { host.innerHTML = '<div class="empty">Loading revision…</div>'; return; }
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
    const isRevised = state.detail.revisions && state.detail.revisions[videoId];
    host.innerHTML = `
      ${media}
      <div class="timeline">${segments}</div>
      <div class="rev-actions">
        ${isRevised ? `<span class="rev-tag">human revision r${esc(isRevised.revision)}</span>` : ""}
        <button id="edit-record" class="ghost small">Edit captions / events</button>
        <span class="muted" id="edit-hint">Original annotations.jsonl is never overwritten.</span>
      </div>
      <div id="revision-panel"></div>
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
    await renderRevisionPanel(videoId, record, latest);
    const editBtn = $("edit-record");
    if (editBtn) {
      editBtn.onclick = () => openEditor(latest, videoId);
      editBtn.hidden = Boolean(state.revisionNumber != null || state.hideOriginal);
    }
    const body = $("tab-body");
    if (state.activeTab === "events") body.innerHTML = eventList || '<div class="empty">No events</div>';
    else if (state.activeTab === "captions") body.innerHTML = captions;
    else if (state.activeTab === "json") body.innerHTML = `<pre>${esc(JSON.stringify(record, null, 2))}</pre>`;
    else {
      body.innerHTML = await qaHtml();
      const gen = $("qa-generate"), rev = $("qa-review"), fact = $("qa-fact");
      if (gen) gen.onclick = () => startQaJob(false);
      if (rev) rev.onclick = () => startQaJob(true);
      if (fact) fact.onclick = () => startQaJob(false, true);
    }
  }

  function diffHtml(delta) {
    let html = "";
    for (const [key, pair] of Object.entries(delta.captions || {})) {
      html += `<div class="revision-change"><b>caption.${esc(key)}</b><div class="diff-before">− ${esc(pair.before)}</div><div class="diff-after">+ ${esc(pair.after)}</div></div>`;
    }
    for (const event of delta.events.added) html += `<div class="revision-change"><b>+ ${esc(event.event_id)}</b><p>${esc(event.caption)}</p></div>`;
    for (const event of delta.events.removed) html += `<div class="revision-change"><b>− ${esc(event.event_id)}</b><p>${esc(event.caption)}</p></div>`;
    for (const event of delta.events.changed) {
      for (const [key, pair] of Object.entries(event.fields)) {
        const show = (value) => typeof value === "string" ? esc(value) : esc(JSON.stringify(value, null, 2));
        html += `<div class="revision-change"><b>${esc(event.event_id)}.${esc(key)}</b><div class="diff-before">− ${show(pair.before)}</div><div class="diff-after">+ ${show(pair.after)}</div></div>`;
      }
    }
    return html || '<div class="muted">No content changes in this revision.</div>';
  }

  async function showRevision(videoId, number, base) {
    state.revisionNumber = number;
    state.revisionBase = base;
    const from = base === "previous" ? null : base === "original" ? 0 : base;
    const qs = from == null ? "" : `?from=${encodeURIComponent(from)}`;
    try {
      const delta = await api(`/api/runs/${encodeURIComponent(state.selectedRun)}/videos/${encodeURIComponent(videoId)}/revisions/${number}/diff${qs}`);
      state.history[`${state.selectedRun}:${videoId}:${number}:${base}`] = delta;
      state.hideOriginal = base === "original";
      await renderVideo();
    } catch (error) { toast(error.message); }
  }

  async function renderRevisionPanel(videoId, shown, latest) {
    const host = $("revision-panel"); host.innerHTML = "";
    const meta = state.detail.revisions && state.detail.revisions[videoId];
    if (!meta) return;
    const pinsSelected = state.revisionNumber != null;
    let data;
    try { data = await api(`/api/runs/${encodeURIComponent(state.selectedRun)}/revisions`); }
    catch (error) { host.innerHTML = `<div class="muted">Revision history unavailable: ${esc(error.message)}</div>`; return; }
    if (host !== $("revision-panel") || state.selectedVideo !== videoId || state.revisionNumber !== (pinsSelected ? state.revisionNumber : null)) return;
    const video = (data.history && data.history.videos || []).find((item) => item.video_id === videoId);
    const entries = video ? video.history : [];
    host.innerHTML = `<details class="revision-history" open><summary>Revision history (${entries.length}) · ${pinsSelected ? "pinned" : "latest"} r${pinsSelected ? esc(state.revisionNumber) : esc(meta.revision)}</summary>
      <div class="revision-list">${entries.slice().reverse().map((entry) => `
        <button type="button" class="revision-item small ${state.revisionNumber === entry.revision ? "selected" : ""}" data-rev="${entry.revision}">r${entry.revision} · ${esc(entry.created_at)} <span>${esc(entry.changes.join(", ") || "no changes")}</span></button>`).join("")}
        ${pinsSelected ? `<button type="button" class="ghost small" id="show-latest">View latest r${esc(meta.revision)}</button>` : ""}
        ${pinsSelected || state.hideOriginal ? '<button type="button" class="ghost small" id="show-original">View original annotation</button>' : ''}
      </div>
      ${shown ? `<div class="revision-switcher">${meta.revision > 0 ? '<label class="hint">Compare base <select id="revision-base">' + entries.slice().reverse().map((entry) => `<option value="${entry.revision}">r${entry.revision}</option>`).join("") + '<option value="original">original annotation (r0)</option></select></label>' : ""}
        ${state.hideOriginal ? '<span class="rev-tag">viewing original r0</span>' : ""}${pinsSelected ? `<span class="rev-tag">pinned r${esc(state.revisionNumber)}</span>` : ""}</div>` : ""}
    </details>`;
    host.querySelectorAll(".revision-item").forEach((button) => {
      button.onclick = () => showRevision(videoId, Number(button.dataset.rev), Number(button.dataset.rev) === meta.revision ? state.revisionBase : "previous");
    });
    const baseForShown = state.revisionBase === "previous" ? (Number(meta.revision) > 1 ? Number(meta.revision) - 1 : "original") : state.revisionBase;
    const selectedNumber = pinsSelected ? Number(state.revisionNumber) : Number(meta.revision);
    const cacheKey = `${state.selectedRun}:${videoId}:${selectedNumber}:${baseForShown}`;
    const delta = state.history[cacheKey];
    if (delta) {
      const hostDiff = document.createElement("div");
      hostDiff.innerHTML = diffHtml(delta);
      host.appendChild(hostDiff);
    } else if (meta.revision > 0) {
      const qs = state.revisionBase === "previous" ? "" : `?from=${encodeURIComponent(state.revisionBase === "original" ? 0 : state.revisionBase)}`;
      const selectedForFetch = selectedNumber;
      api(`/api/runs/${encodeURIComponent(state.selectedRun)}/videos/${encodeURIComponent(videoId)}/revisions/${selectedForFetch}/diff${qs}`).then((value) => {
        state.history[cacheKey] = value;
        const stillShown = (pinsSelected ? state.revisionNumber : null) === (pinsSelected ? selectedForFetch : null);
        if (state.selectedRun && state.selectedVideo === videoId && $("revision-panel") && stillShown) renderRevisionPanel(videoId, shown, latest);
      }).catch(() => {});
    }
    const base = $("revision-base");
    if (base) {
      base.value = state.revisionBase;
      base.onchange = () => {
        const option = base.value;
        showRevision(videoId, pinsSelected ? Number(state.revisionNumber) : Number(meta.revision), option === "original" ? "original" : Number(option));
      };
    }
    const originalButton = $("show-original");
    if (originalButton) originalButton.onclick = () => { state.hideOriginal = true; state.revisionNumber = null; renderVideo(); };
    const latestButton = $("show-latest");
    if (latestButton) latestButton.onclick = () => { state.hideOriginal = false; state.revisionNumber = null; state.revisionBase = "previous"; renderVideo(); };
  }

  async function qaHtml() {
    if (state.qa) return state.qa;
    const runId = encodeURIComponent(state.selectedRun);
    const videoId = encodeURIComponent(state.selectedVideo);
    const ready = (state.detail.qa_ready || []).includes(state.selectedVideo);
    let qa;
    try {
      if (ready) qa = (await api(`/api/videos/${videoId}/qa?run_id=${runId}`)).examples;
      else {
        // Not generated yet: build on demand from the saved annotation (template + choice questions).
        const generated = await api(`/api/runs/${runId}/qa`, { method: "POST" });
        state.detail.qa_ready = (await api(`/api/runs/${runId}`)).qa_ready || [];
        qa = generated.qa.find((d) => d.video_id === state.selectedVideo).examples;
      }
    } catch (error) { return `<div class="empty">QA unavailable: ${esc(error.message)}</div>`; }
    const status = state.qaStatus || {};
    const job = status.job;
    const running = job && ["queued", "running"].includes(job.status);
    const jobLine = job ? `<div class="qa-summary">Last QA job: <b>${esc(job.status)}</b>${job.error ? ` — ${esc(job.error)}` : ""}</div>` : "";
    let jobProgress = "";
    if (job && job.progress) {
      const p = job.progress;
      jobProgress = p.videos ? ` · ${p.succeeded || 0}/${p.videos} videos` : "";
    }
    const report = state.qaReport;
    let reportHtml = "";
    if (report) {
      const entries = report.videos || [];
      const rejected = entries.reduce((sum, v) => sum + (v.rejected_total || 0), 0);
      const summary = report.review_summary && report.review_summary.by_model ? Object.entries(report.review_summary.by_model).map(([model, counts]) => `${esc(model)}: ${counts.supported} supported, ${counts.unsupported} unsupported, ${counts.uncertain} uncertain`).join(" · ") : "";
      const kind = status.report_kind || (report.review_summary ? "reviewed" : "unreviewed");
      reportHtml = `<div class="qa-summary">Report (${esc(kind)}): ${entries.length} videos · rejected items ${rejected}${summary ? ` · LLM review — ${summary}` : " · no LLM review in latest job"}</div>`;
    }
    const toolbar = `<div class="qa-toolbar">
      <label class="hint">Questions per video <input id="qa-count" type="number" min="1" max="20" value="4" style="width:64px;margin:0 4px"></label>
      <button id="qa-generate" class="ghost small" ${running ? "disabled" : ""}>Generate LLM QA${running ? ` (${esc(job.status)}${jobProgress})` : ""}</button>
      <button id="qa-review" class="ghost small" ${running ? "disabled" : ""}>Generate LLM QA + review</button>
      <button id="qa-fact" class="ghost small" ${running ? "disabled" : ""}>Check answer claims (factuality)</button>
      ${jobLine}${reportHtml}
    </div>`;
    state.qa = qa.map((qa, index) => `
      <div class="qa">
        <span class="task">${esc(qa.task)}</span>
        <div class="q">${esc(qa.question)}</div>
        <p class="a">${esc(qa.answer)}</p>
        ${qa.choices ? `<ol class="choices">${qa.choices.map((c) => `<li>${esc(c)}</li>`).join("")}</ol>` : ""}
        <div class="prov">events: ${esc((qa.provenance.event_ids || []).join(", "))} · frames: ${esc((qa.provenance.evidence_frames_ms || []).join(", ") || "—")}</div>
        ${(() => { const r = state.qaReport && state.qaReport.videos && state.qaReport.videos.find((v) => v.video_id === state.selectedVideo); const verdict = r && r.factuality && r.factuality[qa.qa_id]; return verdict ? `<div class="qa-verdict ${esc(verdict.verdict)}">factuality: ${esc(verdict.verdict)} · ${esc(verdict.reason)}</div>` : ""; })()}
      </div>`).join("");
    return toolbar + state.qa;
  }

  async function startQaJob(withReview, withFactuality = false) {
    if (!state.selectedRun) return;
    const msg = $("new-run-msg");
    let config;
    try { config = JSON.parse($("config").value); } catch (error) { toast(`Config is not valid JSON: ${error.message}`); return; }
    const count = Math.max(1, parseInt($("qa-count")?.value || "4", 10) || 4);
    try {
      const job = await api(`/api/runs/${encodeURIComponent(state.selectedRun)}/qa-job`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ config, generated_questions: count, review_config: withReview ? config : null, factuality_config: withFactuality ? config : null }) });
      toast(`QA job started (${job.status})`);
      state.qaStatus = { job };
      renderVideo();
      pollQaJob(state.selectedRun, job.job_id);
    } catch (error) { toast(error.message); }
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
      await loadRuns(true, { skipVideo: true });
      if (state.selectedRun === job.run_id) { await selectRun(job.run_id, { silent: true }); }
      if (job.status !== "queued" && job.status !== "running") {
        const label = STATUS_LABELS[job.status] || job.status;
        toast(`Run ${job.run_id}: ${label}${job.error ? ` (${job.error})` : ""}`);
        await loadRuns(true, { skipVideo: true });
        return;
      }
    }
  }

  async function pollQaJob(runId, jobId) {
    if (state.qaJobPolling) return;
    state.qaJobPolling = true;
    try {
      for (let i = 0; i < 2400; i++) {
        let status;
        try { status = await api(`/api/runs/${encodeURIComponent(runId)}/qa-status`); } catch { break; }
        state.qaStatus = status;
        if (state.selectedRun === runId && state.activeTab === "qa") renderVideo();
        if (!status.job || !["queued", "running"].includes(status.job.status)) {
          if (status.job && status.job.status !== "done" && status.job.status !== "done_with_failures") toast(`QA: ${status.job.error || status.job.status}`);
          else toast("QA generation finished");
          state.qa = null; // reload QA records from the server
          await loadQaReport(runId);
          if (state.selectedRun === runId && state.activeTab === "qa") renderVideo();
          break;
        }
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }
    } finally { state.qaJobPolling = false; }
  }

  async function loadQaReport(runId) {
    try { state.qaReport = await api(`/api/runs/${encodeURIComponent(runId)}/qa-report`); }
    catch { state.qaReport = null; }
  }

  async function checkConfig() {
    const msg = $("new-run-msg"); msg.style.color = "#65708a";
    try {
      const parsed = JSON.parse($("config").value);
      const checked = await api("/api/config/validate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(parsed) });
      const warn = checked.warnings && checked.warnings.length ? ` · ${checked.warnings.join("; ")}` : "";
      msg.textContent = `Config OK: vlm ${checked.config.vlm.model} · llm ${checked.config.llm.model}${warn}`;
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

  function openEditor(record, videoId) {
    const body = $("tab-body");
    const caps = record.captions || {};
    const capHtml = Object.entries(caps).map(([key, value]) => `<div class="cap"><h4>${esc(key)}</h4><textarea data-cap="${esc(key)}" rows="2">${esc(value)}</textarea></div>`).join("");
    const events = record.events || [];
    const evHtml = events.map((event, index) => `<div class="event" data-ei="${index}">
        <div class="etime">${esc(event.event_id)} · <input class="et" data-start="${index}" type="number" value="${event.start_ms}" min="0"> – <input class="et" data-end="${index}" type="number" value="${event.end_ms}" min="1"> ms</div>
        <textarea data-ecap="${index}" rows="2">${esc(event.caption)}</textarea>
      </div>`).join("");
    body.innerHTML = `<div class="rev-actions"><button id="save-revision" class="primary small">Save revision</button><button id="cancel-revision" class="ghost small">Cancel</button><span class="msg" id="rev-msg"></span></div>${capHtml}${evHtml}`;
    $("cancel-revision").onclick = () => { state.activeTab = "events"; renderVideo(); };
    $("save-revision").onclick = async () => {
      const msg = $("rev-msg"); msg.textContent = "";
      const captions = {};
      body.querySelectorAll("[data-cap]").forEach((el) => { captions[el.dataset.cap] = el.value.trim(); });
      const updatedEvents = events.map((event, index) => ({
        ...event,
        start_ms: parseInt(body.querySelector(`[data-start="${index}"]`).value, 10),
        end_ms: parseInt(body.querySelector(`[data-end="${index}"]`).value, 10),
        caption: body.querySelector(`[data-ecap="${index}"]`).value.trim(),
      }));
      try {
        const currentRev = (state.detail.revisions && state.detail.revisions[videoId] ? state.detail.revisions[videoId].revision : 0);
        await api(`/api/runs/${encodeURIComponent(state.selectedRun)}/videos/${encodeURIComponent(videoId)}/revisions`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ captions, events: updatedEvents, expected_revision: currentRev }) });
        toast("Revision saved");
        await selectRun(state.selectedRun, { silent: true });
        state.activeTab = "events"; renderVideo();
      } catch (error) { msg.textContent = error.message; }
    };
  }

  async function init() {
    try { const data = await api("/api/config/defaults"); $("config").value = JSON.stringify(data, null, 2); }
    catch { $("config").value = "{}"; }
    try {
      const { providers } = await api("/api/providers");
      const select = $("provider-preset");
      select.innerHTML = '<option value="">Choose a provider preset…</option>' + providers.map((item) => `<option value="${esc(item.name)}" title="${esc(item.notes)}">${esc(item.label)} (${esc(item.kind)})</option>`).join("");
      select.onchange = async () => {
        if (!select.value) return;
        try {
          const preset = await api(`/api/providers/${encodeURIComponent(select.value)}`);
          $("config").value = JSON.stringify(preset.config, null, 2);
          toast(`${preset.label} loaded${preset.notes ? " — " + preset.notes : ""}`);
        } catch (error) { toast(error.message); }
      };
    } catch { /* provider picker is optional */ }
    $("store-path").textContent = location.origin;
    $("toggle-new").onclick = () => $("new-run").classList.toggle("hidden");
    $("refresh-runs").onclick = () => loadRuns(true);
    $("qa-summary-run").onclick = async () => {
      try {
        const summary = await api("/api/qa-summary");
        toast(`Dataset: ${summary.runs} runs, ${summary.videos} videos, ${summary.examples} QA examples, ${summary.rejected_total} rejected, ${summary.reviewed_videos} reviewed`, true);
      } catch (error) { toast(error.message); }
    };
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
    $("export-json").onclick = () => { if (state.selectedRun) window.location = withToken(`/api/runs/${encodeURIComponent(state.selectedRun)}/export?format=json`); };
    $("export-csv").onclick = () => { if (state.selectedRun) window.location = withToken(`/api/runs/${encodeURIComponent(state.selectedRun)}/export?format=csv`); };
    $("rerun").onclick = resumeInterrupted;
    await loadRuns();
    connectEvents();
  }
  document.addEventListener("DOMContentLoaded", init);
})();
