document.addEventListener("change", event => {
  const form = event.target.closest("form[data-submit-on-change]");
  if (!form) return;
  const other = event.target.name === "evidence" ? "status" : "evidence";
  if (form.elements[other]) form.elements[other].value = "all";
  form.requestSubmit();
});

const chartPanel = () => document.getElementById("signal-chart-panel");
const chartAnchor = () => chartPanel()?.querySelector("[data-plot]") || chartPanel();
let pendingNavigation = null;
let navigationSeq = 0;
let pendingUndoFocus = false;
let lastFailedNavigation = null;
let activePreviewAnim = null;
let activePlotDrag = false;
let dragEndResolvers = [];

function setActivePlotDrag(active) {
  activePlotDrag = active;
  if (!active && dragEndResolvers.length) {
    const resolvers = dragEndResolvers;
    dragEndResolvers = [];
    resolvers.forEach(resolve => resolve());
  }
}

function waitUntilNoActiveDrag() {
  if (!activePlotDrag) return Promise.resolve();
  return new Promise(resolve => dragEndResolvers.push(resolve));
}

const LANG_UNDO_KEY = "soilsignal:lang-undo-v1";
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function formatBaghdadTime(epochSeconds, spanSeconds) {
  const shifted = new Date((epochSeconds + 3 * 3600) * 1000);
  const hh = String(shifted.getUTCHours()).padStart(2, "0");
  const mm = String(shifted.getUTCMinutes()).padStart(2, "0");
  if (spanSeconds < 48 * 3600) return `${hh}:${mm}`;
  const dd = String(shifted.getUTCDate()).padStart(2, "0");
  const mon = MONTHS[shifted.getUTCMonth()];
  return `${dd} ${mon} ${hh}:${mm}`;
}

function windowSnapshot(urlString) {
  const parsed = new URL(urlString, window.location.href);
  return {
    begin: parsed.searchParams.get("begin"),
    end: parsed.searchParams.get("end"),
    full: parsed.searchParams.get("full"),
    range: parsed.searchParams.get("range"),
  };
}

function applyWindowSnapshot(urlString, snapshot) {
  const parsed = new URL(urlString, window.location.href);
  for (const key of ["begin", "end", "full", "range"]) {
    if (snapshot[key] === null || snapshot[key] === undefined || snapshot[key] === "") {
      parsed.searchParams.delete(key);
    } else {
      parsed.searchParams.set(key, snapshot[key]);
    }
  }
  return parsed.toString();
}

function sameWindow(a, b) {
  return ["begin", "end", "full", "range"].every(key => (a?.[key] || "") === (b?.[key] || ""));
}

function plotScope(plot = chartAnchor()) {
  const zoomUrl = plot?.dataset?.zoomUrl;
  if (!zoomUrl) return null;
  const parsed = new URL(zoomUrl, window.location.href);
  return {
    run: parsed.searchParams.get("run") || "",
    series: parsed.searchParams.get("series") || "",
  };
}

function readCurrentZoomStack() {
  return Array.isArray(history.state?.zoomStack) ? history.state.zoomStack : [];
}

function fragmentUrlFor(urlString) {
  const parsed = new URL(urlString, window.location.href);
  if (parsed.pathname === "/") parsed.pathname = "/_fragment/overview";
  else if (parsed.pathname === "/signal") parsed.pathname = "/_fragment/signal";
  else return null;
  parsed.hash = "";
  return parsed.toString();
}

function clearPendingControls(panel = chartPanel()) {
  panel?.querySelectorAll("[data-pending]").forEach(el => {
    delete el.dataset.pending;
  });
}

function clearPreviewAnimation(panel = chartPanel()) {
  if (activePreviewAnim) {
    try {
      activePreviewAnim.cancel();
    } catch {
      // Ignore already-finished animations.
    }
    activePreviewAnim = null;
  }
  if (panel) delete panel.dataset.previewing;
}

function setChartLoading(active, triggerEl = null) {
  const panel = chartPanel();
  if (!panel) return;
  if (active) {
    clearPendingControls(panel);
    if (triggerEl) triggerEl.dataset.pending = "true";
    panel.dataset.loading = "true";
    panel.setAttribute("aria-busy", "true");
    const err = panel.querySelector("[data-chart-error]");
    if (err) {
      err.hidden = true;
      err.textContent = "";
    }
  } else {
    clearPendingControls(panel);
    clearPreviewAnimation(panel);
    delete panel.dataset.loading;
    panel.removeAttribute("aria-busy");
  }
}

function showChartError(url) {
  const panel = chartPanel();
  const plot = chartAnchor();
  const box = panel?.querySelector("[data-chart-error]");
  if (!box) {
    window.location.assign(url);
    return;
  }
  const message = plot?.dataset.errorTitle || "Could not update the chart.";
  const retryText = plot?.dataset.retryLabel || "Retry";
  box.textContent = "";
  const textSpan = document.createElement("span");
  textSpan.textContent = message;
  const retryLink = document.createElement("a");
  retryLink.className = "text-link";
  retryLink.href = url;
  retryLink.dataset.keepPlot = "retry";
  retryLink.textContent = retryText;
  box.append(textSpan, retryLink);
  box.hidden = false;
  panel.querySelectorAll("[data-selection], [data-selection-start], [data-selection-end]").forEach(el => {
    el.classList.remove("is-committing");
    el.setAttribute("visibility", "hidden");
  });
}

async function navigateChart(url, rawOptions = {}) {
  const options = {
    restore: rawOptions.restore ?? null,
    focus: rawOptions.focus ?? null,
    dragBounds: rawOptions.dragBounds ?? null,
    zoomStep: Boolean(rawOptions.zoomStep),
    preserveUndoStack: Boolean(rawOptions.preserveUndoStack),
    overrideStack: rawOptions.overrideStack ?? null,
    undoViaBack: rawOptions.undoViaBack ?? Boolean(rawOptions.zoomStep),
    triggerEl: rawOptions.triggerEl ?? null,
  };
  pendingNavigation?.abort();
  const controller = new AbortController();
  pendingNavigation = controller;
  const requestId = ++navigationSeq;
  lastFailedNavigation = null;

  const existingStack = readCurrentZoomStack();
  let nextStack = existingStack;
  if (options.overrideStack !== null) {
    nextStack = options.overrideStack;
  } else if (options.zoomStep) {
    nextStack = [...existingStack, windowSnapshot(window.location.href)];
  } else if (!options.preserveUndoStack) {
    nextStack = [];
  }

  const current = {
    ...(history.state || {}),
    chart: true,
    scroll: window.scrollY,
    focus: options.focus,
    zoomStack: existingStack,
  };
  const oldTop = chartAnchor()?.getBoundingClientRect().top;
  if (!options.dragBounds) clearPreviewAnimation();
  setChartLoading(true, options.triggerEl);

  try {
    const fetchUrl = fragmentUrlFor(url) || url;
    const response = await fetch(fetchUrl, {signal: controller.signal});
    if (!response.ok) throw new Error("Could not load the requested chart.");
    const responseText = await response.text();
    if (requestId !== navigationSeq || controller.signal.aborted) return;

    let content = null;
    let meta = null;
    let parsedDoc = null;
    if (fetchUrl !== url) {
      const tpl = document.createElement("template");
      tpl.innerHTML = responseText;
      content = tpl.content.getElementById("content");
      const metaEl = tpl.content.querySelector("[data-fragment-meta]");
      if (metaEl) {
        try {
          meta = JSON.parse(metaEl.textContent);
        } catch {
          meta = null;
        }
      }
      metaEl?.remove();
    } else {
      parsedDoc = new DOMParser().parseFromString(responseText, "text/html");
      content = parsedDoc.getElementById("content");
    }

    if (!content || !content.querySelector("#signal-chart-panel")) {
      throw new Error("Chart content is missing.");
    }

    if (activePlotDrag) {
      await waitUntilNoActiveDrag();
      if (requestId !== navigationSeq || controller.signal.aborted) return;
    }

    activePreviewAnim = null;
    document.getElementById("content").replaceWith(content);

    if (meta) {
      if (meta.title) document.title = meta.title;
      if (meta.nav) {
        for (const [key, href] of Object.entries(meta.nav)) {
          document.querySelector(`[data-workspace-nav="${CSS.escape(key)}"]`)?.setAttribute("href", href);
        }
      }
      if (meta.language) {
        const langLink = document.querySelector(`[data-language-choice][hreflang="${CSS.escape(meta.language.lang)}"]`);
        if (langLink) langLink.setAttribute("href", meta.language.href);
      }
    } else if (parsedDoc) {
      parsedDoc.querySelectorAll("[data-workspace-nav]").forEach(link => {
        const key = CSS.escape(link.dataset.workspaceNav);
        document.querySelector(`[data-workspace-nav="${key}"]`)?.setAttribute("href", link.getAttribute("href"));
      });
      document.querySelectorAll("[data-language-choice]").forEach(link => {
        const updated = parsedDoc.querySelector(`[data-language-choice][hreflang="${link.hreflang}"]`);
        if (updated) link.setAttribute("href", updated.getAttribute("href"));
      });
    }

    if (!options.restore) {
      history.scrollRestoration = "manual";
      history.replaceState(current, "");
      history.pushState(
        {
          chart: true,
          zoomStack: nextStack,
          undoZoom: nextStack.length > 0,
          undoViaBack: Boolean(options.undoViaBack && nextStack.length > 0),
        },
        "",
        url,
      );
    }

    bindPlots(content);
    syncUndoZoom();

    if (options.dragBounds && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      chartAnchor()?.querySelector("svg")?.animate(
        [{opacity: 0.86}, {opacity: 1}],
        {duration: 120, easing: "ease-out"},
      );
    }

    const chosen = pendingUndoFocus ? "undo-zoom" : (options.restore?.focus || options.focus);
    pendingUndoFocus = false;
    if (chosen === "undo-zoom") {
      const undoBtn = content.querySelector("[data-undo-zoom]");
      if (undoBtn && !undoBtn.hidden) {
        undoBtn.focus({preventScroll: true});
      } else {
        chartPanel()?.focus({preventScroll: true});
      }
    } else if (chosen === "chart") {
      chartPanel()?.focus({preventScroll: true});
    } else if (chosen) {
      const control = content.querySelector(`[data-keep-plot="${CSS.escape(chosen)}"]`);
      (control || chartPanel())?.focus({preventScroll: true});
    }

    const newTop = chartAnchor()?.getBoundingClientRect().top;
    const scroll = options.restore?.scroll ?? (
      oldTop !== undefined && newTop !== undefined
        ? window.scrollY + newTop - oldTop
        : current.scroll
    );
    window.scrollTo({top: scroll, behavior: "instant"});
  } catch (error) {
    if (error.name !== "AbortError" && requestId === navigationSeq) {
      pendingUndoFocus = false;
      setChartLoading(false);
      if (options.restore) {
        window.location.reload();
      } else {
        lastFailedNavigation = {url, options: {...options, triggerEl: null}};
        showChartError(url);
      }
    }
  } finally {
    if (pendingNavigation === controller) pendingNavigation = null;
  }
}

document.addEventListener("click", event => {
  const link = event.target.closest("a[data-keep-plot]");
  if (
    link &&
    !event.defaultPrevented &&
    event.button === 0 &&
    !event.altKey &&
    !event.ctrlKey &&
    !event.shiftKey &&
    !event.metaKey
  ) {
    event.preventDefault();
    const key = link.dataset.keepPlot;
    if (key === "retry" && lastFailedNavigation) {
      const retryAttempt = lastFailedNavigation;
      navigateChart(retryAttempt.url, {...retryAttempt.options, triggerEl: link});
      return;
    }
    const zoomStep = key === "zoom-in";
    const preserveUndoStack = key === "scale" || key === "zoom-out" || key.startsWith("filter-") || key === "raw";
    navigateChart(link.href, {
      focus: key,
      zoomStep,
      preserveUndoStack,
      undoViaBack: zoomStep,
      triggerEl: link,
    });
    return;
  }

  const langLink = event.target.closest("a[data-language-choice]");
  if (
    langLink &&
    !event.defaultPrevented &&
    event.button === 0 &&
    !event.altKey &&
    !event.ctrlKey &&
    !event.shiftKey &&
    !event.metaKey
  ) {
    try {
      const stack = readCurrentZoomStack();
      const scope = plotScope();
      if (stack.length > 0 && scope && scope.run && scope.series) {
        const target = new URL(langLink.href, window.location.href);
        sessionStorage.setItem(
          LANG_UNDO_KEY,
          JSON.stringify({
            run: scope.run,
            series: scope.series,
            pagePath: target.pathname,
            targetLang: target.searchParams.get("lang") || "",
            targetWindow: windowSnapshot(target.href),
            zoomStack: stack,
            savedAt: Date.now(),
          }),
        );
      } else {
        sessionStorage.removeItem(LANG_UNDO_KEY);
      }
    } catch {
      // Ignore storage failures in restricted contexts.
    }
  }

  const undoBtn = event.target.closest("[data-undo-zoom]");
  if (undoBtn) {
    const state = history.state;
    const stack = Array.isArray(state?.zoomStack) ? state.zoomStack : [];
    if (state?.undoViaBack) {
      pendingUndoFocus = true;
      window.history.back();
    } else if (stack.length > 0) {
      const previous = stack[stack.length - 1];
      const nextStack = stack.slice(0, -1);
      const targetUrl = applyWindowSnapshot(window.location.href, previous);
      navigateChart(targetUrl, {
        focus: "undo-zoom",
        overrideStack: nextStack,
        undoViaBack: false,
        triggerEl: undoBtn,
      });
    } else {
      pendingUndoFocus = true;
      window.history.back();
    }
    return;
  }

  const valveLink = event.target.closest("[data-valve-edge], [data-valve-record]");
  if (valveLink) {
    const edge = valveLink.dataset.valveEdge || valveLink.dataset.valveRecord;
    const row = document.getElementById("valve-" + edge);
    const log = row?.closest("details");
    if (log) log.open = true;
  }

  if (event.target.closest('a[href="#dataset-evidence"]')) {
    const details = document.getElementById("dataset-evidence");
    if (details) details.open = true;
  }
});

document.addEventListener("keydown", event => {
  const panel = chartPanel();
  if (!panel || !panel.contains(document.activeElement)) return;
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.target.closest("input, select, textarea, button, a, summary")) return;

  if (event.key === "+" || event.key === "=") {
    const btn = panel.querySelector('[data-keep-plot="zoom-in"]');
    if (btn) {
      event.preventDefault();
      btn.click();
    }
  } else if (event.key === "-") {
    const btn = panel.querySelector('[data-keep-plot="zoom-out"]');
    if (btn) {
      event.preventDefault();
      btn.click();
    }
  } else if (event.key === "0") {
    const btn = panel.querySelector('[data-keep-plot="reset"]');
    if (btn) {
      event.preventDefault();
      btn.click();
    }
  }
});

document.addEventListener("pointerdown", event => {
  if (!event.target.closest("[data-plot]")) {
    document.querySelectorAll("[data-plot] [data-tooltip]").forEach(tip => {
      tip.hidden = true;
    });
    document.querySelectorAll("[data-plot] [data-guide], [data-plot] [data-cursor]").forEach(el => {
      el.setAttribute("visibility", "hidden");
    });
  }
});

window.addEventListener("popstate", event => {
  if (event.state?.chart) {
    navigateChart(window.location.href, {restore: event.state});
  } else {
    syncUndoZoom();
  }
});

if (window.location.hash === "#observation-details") {
  document.getElementById("observation-details")?.focus({preventScroll: true});
}

function bindPlots(root) {
  root.querySelectorAll("[data-plot]").forEach(bindPlot);
}

function bindPlot(plot) {
  const svg = plot.querySelector("svg");
  const points = JSON.parse(plot.querySelector("[data-plot-points]").textContent);
  const reasonSetsEl = plot.querySelector("[data-plot-reason-sets]");
  const reasonLabelsEl = plot.querySelector("[data-plot-reason-labels]");
  const reasonSets = reasonSetsEl ? JSON.parse(reasonSetsEl.textContent) : [[]];
  const reasonLabels = reasonLabelsEl ? JSON.parse(reasonLabelsEl.textContent) : {};
  const reasonKinds = JSON.parse(plot.querySelector("[data-reason-kinds]").textContent);
  const gapTimes = JSON.parse(plot.querySelector("[data-gap-times]").textContent);
  const tooltip = plot.querySelector("[data-tooltip]");
  const guide = plot.querySelector("[data-guide]");
  const cursor = plot.querySelector("[data-cursor]");
  const region = plot.querySelector("[data-selection]");
  const startEdge = plot.querySelector("[data-selection-start]");
  const endEdge = plot.querySelector("[data-selection-end]");
  const dragReadout = plot.querySelector("[data-drag-readout]");
  const {start, end, left, right, top, bottom} = Object.fromEntries(
    ["start", "end", "left", "right", "top", "bottom"].map(key => [key, Number(plot.dataset[key])]),
  );
  let drag = null;

  function coordinate(event) {
    const matrix = svg.getScreenCTM();
    return matrix && new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  }

  const clampX = x => Math.min(right, Math.max(left, x));
  const epoch = x => start + (clampX(x) - left) * (end - start) / (right - left);

  function setEdgeVisibility(visible, x1 = 0, x2 = 0) {
    [startEdge, endEdge].forEach((edge, index) => {
      if (!edge) return;
      if (visible) {
        const pos = index === 0 ? x1 : x2;
        edge.setAttribute("x1", pos);
        edge.setAttribute("x2", pos);
        edge.setAttribute("visibility", "visible");
      } else {
        edge.classList.remove("is-committing");
        edge.setAttribute("visibility", "hidden");
      }
    });
  }

  function handleEscape(event) {
    if (event.key === "Escape" && drag) {
      const pointerId = drag.id;
      clearDrag();
      try {
        if (svg.hasPointerCapture?.(pointerId)) svg.releasePointerCapture(pointerId);
      } catch {
        // Ignore if pointer capture already ended.
      }
      event.preventDefault();
    }
  }

  function clearDrag({keepRegion = false} = {}) {
    drag = null;
    setActivePlotDrag(false);
    window.removeEventListener("keydown", handleEscape, true);
    if (dragReadout) {
      dragReadout.hidden = true;
      delete dragReadout.dataset.short;
    }
    if (!keepRegion) {
      if (region) {
        region.classList.remove("is-committing");
        region.setAttribute("visibility", "hidden");
      }
      setEdgeVisibility(false);
    }
  }

  svg.addEventListener("pointerdown", event => {
    if (
      !region ||
      event.pointerType !== "mouse" ||
      event.button !== 0 ||
      end <= start ||
      event.target.closest(".marker-link, [data-valve-edge]")
    ) {
      return;
    }
    const point = coordinate(event);
    if (!point || point.x < left || point.x > right || point.y < top || point.y > bottom) return;
    svg.setPointerCapture(event.pointerId);
    drag = {x: point.x, clientX: event.clientX, id: event.pointerId};
    setActivePlotDrag(true);
    window.addEventListener("keydown", handleEscape, true);
    hideTooltip();
    event.preventDefault();
  });

  svg.addEventListener("lostpointercapture", () => {
    if (drag) clearDrag();
  });
  svg.addEventListener("pointercancel", () => {
    if (drag) clearDrag();
  });

  svg.addEventListener("pointerup", event => {
    if (!drag || drag.id !== event.pointerId) return;
    const point = coordinate(event);
    const previous = drag;
    if (!point || Math.abs(event.clientX - previous.clientX) < 10) {
      clearDrag();
      return;
    }
    const begin = Math.floor(epoch(Math.min(previous.x, point.x)));
    const finish = Math.ceil(epoch(Math.max(previous.x, point.x)));
    if (begin >= finish) {
      clearDrag();
      return;
    }
    hideTooltip();
    clearDrag({keepRegion: true});
    region?.classList.add("is-committing");
    startEdge?.classList.add("is-committing");
    endEdge?.classList.add("is-committing");

    const width = svg.viewBox.baseVal.width;
    const dragLeft = clampX(Math.min(previous.x, point.x));
    const dragRight = clampX(Math.max(previous.x, point.x));
    const traceLayer = svg.querySelector(".plot-trace-layer");
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    clearPreviewAnimation();
    if (!reduced && traceLayer) {
      const plotW = right - left;
      const selW = dragRight - dragLeft;
      if (plotW > 0 && selW >= 8 && plotW / selW <= 12) {
        const scaleX = plotW / selW;
        const tx = left - dragLeft * scaleX;
        chartPanel()?.setAttribute("data-previewing", "true");
        activePreviewAnim = traceLayer.animate(
          [
            {transform: "matrix(1, 0, 0, 1, 0, 0)"},
            {transform: `matrix(${scaleX}, 0, 0, 1, ${tx}, 0)`},
          ],
          {duration: 150, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "forwards"},
        );
      }
    }

    const url = new URL(plot.dataset.zoomUrl, window.location.href);
    url.searchParams.set("begin", begin);
    url.searchParams.set("end", finish);
    navigateChart(url.toString(), {
      focus: "chart",
      zoomStep: true,
      dragBounds: [100 * dragLeft / width, (dragRight - dragLeft) / width],
    });
  });

  function hideTooltip() {
    tooltip.hidden = true;
    guide.setAttribute("visibility", "hidden");
    cursor.setAttribute("visibility", "hidden");
  }

  svg.addEventListener("pointermove", event => {
    const panel = chartPanel();
    if (!drag && (panel?.dataset.loading === "true" || panel?.dataset.previewing === "true")) {
      hideTooltip();
      return;
    }
    if (drag && drag.id === event.pointerId) {
      const point = coordinate(event);
      if (!point) return;
      const x = clampX(point.x);
      const xMin = Math.min(drag.x, x);
      const xMax = Math.max(drag.x, x);
      region.setAttribute("x", xMin);
      region.setAttribute("width", Math.max(1, xMax - xMin));
      region.setAttribute("visibility", "visible");
      setEdgeVisibility(true, xMin, xMax);

      if (dragReadout) {
        const isShort = Math.abs(event.clientX - drag.clientX) < 10;
        if (isShort) {
          dragReadout.dataset.short = "true";
          dragReadout.textContent = plot.dataset.dragShortLabel || "Drag further to zoom";
        } else {
          delete dragReadout.dataset.short;
          const b = Math.floor(epoch(xMin));
          const f = Math.ceil(epoch(xMax));
          dragReadout.textContent = `${formatBaghdadTime(b, end - start)} – ${formatBaghdadTime(f, end - start)}`;
        }
        dragReadout.hidden = false;
        const matrix = svg.getScreenCTM();
        const origin = plot.getBoundingClientRect();
        const midScreen = new DOMPoint((xMin + xMax) / 2, top).matrixTransform(matrix);
        const centerLeft = midScreen.x - origin.left - dragReadout.offsetWidth / 2;
        dragReadout.style.left = `${Math.min(Math.max(6, centerLeft), origin.width - dragReadout.offsetWidth - 6)}px`;
        dragReadout.style.top = `${Math.max(2, midScreen.y - origin.top - dragReadout.offsetHeight - 4)}px`;
      }
      return;
    }

    const position = coordinate(event);
    if (
      !position ||
      position.x < left - 0.5 ||
      position.x > right + 0.5 ||
      position.y < top - 0.5 ||
      position.y > bottom + 0.5
    ) {
      hideTooltip();
      return;
    }
    const marker = event.target?.closest?.(".marker-link[data-point-index]");
    showAt(position, marker ? Number(marker.dataset.pointIndex) : null);
  });

  function showAt(position, index) {
    const plotX = position.x;
    const matrix = svg.getScreenCTM();
    if (!matrix) return;
    const direct = Number.isInteger(index) && points[index];
    const time = epoch(plotX);
    let lo = 0;
    let hi = gapTimes.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (gapTimes[mid][0] < time) lo = mid + 1;
      else hi = mid;
    }
    const gap = !direct && lo && time < gapTimes[lo - 1][1] ? gapTimes[lo - 1] : null;
    let nearest = direct || null;
    if (!nearest && points.length) {
      let low = 0;
      let high = points.length - 1;
      while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (points[middle][0] < plotX) low = middle + 1;
        else high = middle;
      }
      const before = points[Math.max(0, low - 1)];
      const after = points[low];
      const base = before && Math.abs(before[0] - plotX) < Math.abs(after[0] - plotX) ? before : after;
      if (base) {
        const targetX = base[0];
        let best = base;
        let bestDy = Math.abs(base[1] - position.y);
        for (let k = Math.max(0, low - 1); k >= 0 && Math.abs(points[k][0] - targetX) < 0.01; k--) {
          const dy = Math.abs(points[k][1] - position.y);
          if (dy < bestDy) {
            best = points[k];
            bestDy = dy;
          }
        }
        for (let k = low; k < points.length && Math.abs(points[k][0] - targetX) < 0.01; k++) {
          const dy = Math.abs(points[k][1] - position.y);
          if (dy < bestDy) {
            best = points[k];
            bestDy = dy;
          }
        }
        nearest = best;
      }
    }
    // The screen-to-SVG inverse can land a few millionths outside the first or last dot.
    // Clamp only at the drawing border. A time gap never inherits this tolerance.
    const traceX = Math.abs(plotX - clampX(plotX)) <= 0.0001 ? clampX(plotX) : plotX;
    const withinTrace = points.length && points[0][0] <= traceX && traceX <= points[points.length - 1][0];
    const showSample = Boolean(direct || (!gap && nearest && withinTrace));
    const readingEl = tooltip.querySelector("[data-tooltip-reading]");
    const sepEl = tooltip.querySelector("[data-tooltip-sep]");
    const eligEl = tooltip.querySelector("[data-tooltip-eligibility]");
    const reasonsEl = tooltip.querySelector("[data-tooltip-reasons]");
    const timeEl = tooltip.querySelector("[data-tooltip-time]");

    let x = plotX;
    let y = position.y;
    if (showSample && nearest) {
      const [px, py, value, rawTime, rawQuality = "eligible", rawReasonIdx = 0] = nearest;
      x = px;
      y = py;
      const eligState = rawQuality;
      const eligMap = {
        unknown: plot.dataset.unknownEligibility,
        eligible: reasonKinds[rawReasonIdx] === "detector" ? plot.dataset.basicEligibility : plot.dataset.qualityEligible,
        excluded: plot.dataset.qualityExcluded || "QC-excluded reading",
        invalid: plot.dataset.qualityInvalid || "Invalid measurement",
      };
      const codes = Array.isArray(reasonSets[rawReasonIdx])
        ? reasonSets[rawReasonIdx]
        : (Array.isArray(rawReasonIdx) ? rawReasonIdx : []);
      const listSep = document.documentElement.lang === "ar" ? "، " : ", ";
      const formattedCodes = codes.map(code => {
        if (reasonLabels[code]) return reasonLabels[code];
        const clean = String(code).replace(/_/g, " ").trim().toLowerCase();
        return clean ? clean[0].toUpperCase() + clean.slice(1) : String(code);
      });

      if (readingEl && sepEl && eligEl) {
        readingEl.textContent = value;
        sepEl.hidden = false;
        sepEl.textContent = " · ";
        eligEl.hidden = false;
        eligEl.dataset.state = eligState;
        eligEl.textContent = eligMap[eligState];
      } else {
        tooltip.querySelector("[data-tooltip-value]").textContent = `${value} · ${eligMap[eligState]}`;
      }

      if (reasonsEl) {
        reasonsEl.hidden = false;
        if (codes.length === 0) {
          reasonsEl.dataset.kind = "none";
          reasonsEl.textContent = `${plot.dataset.reasonsLabel || "QC reasons"}: ${plot.dataset.reasonsNone || "None recorded"}`;
        } else if (eligState === "eligible" && reasonKinds[rawReasonIdx] === "context") {
          reasonsEl.dataset.kind = "contextual";
          const noteLabel = plot.dataset.contextualLabel || "Contextual QC note";
          const caveat = plot.dataset.contextualCaveat || "not proof of a fault";
          reasonsEl.textContent = `${noteLabel}: ${formattedCodes.join(listSep)} (${caveat})`;
        } else {
          const kind = eligState === "eligible" ? reasonKinds[rawReasonIdx] : eligState;
          reasonsEl.dataset.kind = kind;
          reasonsEl.textContent = kind === "detector"
            ? `${plot.dataset.detectorCaveat} · ${formattedCodes.map((label, i) => label + " (" + codes[i] + ")").join(listSep)}`
            : `${kind === "unknown" ? plot.dataset.unknown : plot.dataset.reasonsLabel}: ${formattedCodes.join(listSep)}`;
        }
      }

      const zone = plot.dataset.displayZone;
      timeEl.textContent = zone && rawTime && !rawTime.endsWith(zone) ? `${rawTime} ${zone}` : rawTime;
    } else {
      const gapText = plot.dataset.gapLabel || "No observation at cursor";
      if (readingEl && sepEl && eligEl) {
        readingEl.textContent = gapText;
        sepEl.hidden = true;
        sepEl.textContent = "";
        eligEl.hidden = true;
        eligEl.textContent = "";
        delete eligEl.dataset.state;
      } else {
        tooltip.querySelector("[data-tooltip-value]").textContent = gapText;
      }
      if (reasonsEl) {
        reasonsEl.hidden = true;
        reasonsEl.textContent = "";
        delete reasonsEl.dataset.kind;
      }
      // Format only the hovered interval. Other gaps need just their epoch bounds.
      const localGapTime = seconds => new Date((seconds + 3 * 3600) * 1000)
        .toISOString().slice(0, 19).replace("T", " ") + " " + plot.dataset.displayZone;
      timeEl.textContent = gap ? gap.map(localGapTime).join(" – ") : (plot.dataset.emptyLabel || "Empty interval");
    }

    const point = new DOMPoint(x, y).matrixTransform(matrix);
    const origin = plot.getBoundingClientRect();
    guide.setAttribute("x1", x);
    guide.setAttribute("x2", x);
    guide.setAttribute("visibility", "visible");
    cursor.setAttribute("cx", x);
    cursor.setAttribute("cy", y);
    cursor.setAttribute("visibility", showSample ? "visible" : "hidden");
    tooltip.hidden = false;
    tooltip.style.left = `${Math.max(8, Math.min(point.x - origin.left + 12, origin.width - tooltip.offsetWidth - 8))}px`;
    tooltip.style.top = `${Math.max(0, point.y - origin.top - tooltip.offsetHeight - 10)}px`;
  }

  svg.addEventListener("focusin", event => {
    const marker = event.target?.closest?.(".marker-link[data-point-index]");
    if (!marker) return;
    const i = Number(marker.dataset.pointIndex);
    if (Number.isInteger(i) && points[i]) showAt({x: points[i][0], y: points[i][1]}, i);
  });
  svg.addEventListener("focusout", hideTooltip);
  svg.addEventListener("keydown", event => {
    if (event.key === "Escape") hideTooltip();
  });
  svg.addEventListener("pointerleave", hideTooltip);
}

function hydrateLanguageUndoStack() {
  let raw = null;
  try {
    raw = sessionStorage.getItem(LANG_UNDO_KEY);
    sessionStorage.removeItem(LANG_UNDO_KEY);
  } catch {
    return;
  }
  if (!raw || Array.isArray(history.state?.zoomStack)) return;
  try {
    const saved = JSON.parse(raw);
    const scope = plotScope();
    if (
      !saved ||
      !Array.isArray(saved.zoomStack) ||
      saved.zoomStack.length === 0 ||
      !(Date.now() - Number(saved.savedAt) < 30000) ||
      !scope ||
      scope.run !== saved.run ||
      scope.series !== saved.series ||
      window.location.pathname !== saved.pagePath ||
      document.documentElement.lang !== saved.targetLang ||
      !sameWindow(windowSnapshot(window.location.href), saved.targetWindow)
    ) {
      return;
    }
    history.replaceState(
      {
        ...(history.state || {}),
        chart: true,
        zoomStack: saved.zoomStack,
        undoZoom: true,
        undoViaBack: false,
      },
      "",
    );
  } catch {
    // Ignore malformed handoff payloads.
  }
}

function syncUndoZoom() {
  const button = document.querySelector("[data-undo-zoom]");
  if (!button) return;
  const hasHistory =
    (Array.isArray(history.state?.zoomStack) && history.state.zoomStack.length > 0) ||
    Boolean(history.state?.undoZoom);
  button.hidden = !hasHistory;
}

bindPlots(document);
hydrateLanguageUndoStack();
syncUndoZoom();

function showScenarioPreview() {
  const selection = document.getElementById("scenario");
  if (!selection) return;
  const setting = document.querySelector("[data-irrigation-setting]");
  if (setting) setting.hidden = selection.value !== "irrigation";
  document.querySelectorAll("[data-test-preview]").forEach(preview => {
    preview.hidden = preview.dataset.testPreview !== selection.value;
  });
}
document.addEventListener("change", event => {
  if (event.target.id === "scenario") showScenarioPreview();
});
showScenarioPreview();
