/*
 * webviewDemo - EWUI WebView showcase.
 *
 * Three tabs demonstrate the EWUI WebView component, each backed by the
 * embedded ewebview HTML/CSS/JS engine:
 *   1. HTML      - rich HTML/CSS page with cards, table, inline SVG, PNG image
 *   2. Markdown  - CommonMark/GFM converted to styled HTML by the EWUI parser
 *   3. JavaScript- HTML + live JS: DOM counter, streaming clock, Canvas 2D chart
 *
 * The outer chrome is built with EWUI Element builders + Tailwind classes.
 * The "Eval JS +10" toolbar button calls WebView::evalJS() from C++ and invokes
 * a JavaScript function in the active page.
 */

#include <ewui/Ewui.h>
#include <ewui/Kit.h>
#include <ewui/WidgetWin.h>
#include <ewui/WidgetX.h>
#include <x++/X.h>
#include <stdio.h>
#include <string>
#include <functional>

using namespace Ewok;

namespace {

/* Subclass only to defer the first navigation until the widget has been
 * laid out and the window timer is running (so ewebview has a viewport). */
class DemoWebView: public WebView {
public:
	std::function<void()> onFirstTick;
	DemoWebView(float dpr = 0.0f): WebView(dpr) { }
protected:
	void onTimer(uint32_t timerFPS, uint32_t timerSteps) override {
		WebView::onTimer(timerFPS, timerSteps);
		if(onFirstTick) {
			std::function<void()> fn = onFirstTick;
			onFirstTick = nullptr;
			fn();
		}
	}
};

const char* htmlPage() {
	return R"HTML(<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>EWUI WebView — HTML</title>
<style>
html,body{margin:0;padding:0;background:#f8fafc;color:#0f172a;}
body{padding:20px 24px;font-size:15px;line-height:1.6;}
.hero{background:#0f172a;color:#ffffff;padding:18px 20px;border-radius:14px;margin-bottom:16px;}
.hero h1{margin:0 0 6px 0;font-size:27px;color:#ffffff;}
.hero p{margin:0;color:#94a3b8;font-size:14px;}
.badge{display:inline-block;background:#6366f1;color:#ffffff;font-size:12px;padding:2px 8px;border-radius:8px;margin-bottom:8px;}
h2{font-size:20px;margin:18px 0 8px 0;color:#0f172a;border-bottom:1px solid #e2e8f0;padding-bottom:4px;}
h3{font-size:16px;margin:14px 0 6px 0;color:#334155;}
.cards{display:flex;gap:12px;margin:12px 0 16px 0;}
.card{flex:1;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:12px;}
.card h3{margin:0 0 6px 0;color:#4338ca;}
.card p{margin:0;font-size:13px;color:#475569;}
blockquote{margin:12px 0;padding:8px 14px;border-left:4px solid #6366f1;background:#eef2ff;color:#3730a3;}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:14px;}
th{background:#eef2ff;color:#312e81;text-align:left;}
th,td{border:1px solid #cbd5e1;padding:7px 10px;}
code{background:#f1f5f9;color:#be185d;padding:1px 5px;border-radius:4px;font-family:monospace;}
.row{display:flex;gap:12px;margin:10px 0;}
.panel{flex:1;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:10px;}
input{border:1px solid #cbd5e1;border-radius:8px;padding:7px 10px;font-size:14px;width:220px;background:#ffffff;color:#0f172a;}
button{background:#4f46e5;color:#ffffff;border:none;border-radius:8px;padding:8px 16px;font-size:14px;}
.tip{background:#ecfdf5;border:1px solid #a7f3d0;color:#065f46;padding:10px 14px;border-radius:10px;margin:10px 0;font-size:14px;}
.footer{margin-top:14px;color:#64748b;font-size:12px;text-align:center;}
</style></head>
<body>
<div class="hero">
  <span class="badge">EWUI COMPONENT</span>
  <h1>EWUI WebView</h1>
  <p>Embedded HTML5 · CSS · JavaScript · Markdown — powered by libewebview inside EWUI.</p>
</div>
<h2>Rich HTML content</h2>
<p>This page is rendered by <strong>litehtml + Gumbo</strong> with CSS styling, tables, lists, inline SVG, images and form controls. The widget is a normal EWUI <code>WebView</code> — try scrolling, selecting text or clicking a link.</p>
<div class="cards">
  <div class="card"><h3>HTML &amp; CSS</h3><p>Headings, tables, flex cards, inline SVG and images styled with CSS2/3.</p></div>
  <div class="card"><h3>JavaScript VM</h3><p>mario VM with DOM, event and Canvas 2D bridges for dynamic pages.</p></div>
  <div class="card"><h3>Markdown</h3><p>Open the Markdown tab to see EWUI's parser converted to HTML.</p></div>
</div>
<h3>Styled table</h3>
<table><thead><tr><th>Layer</th><th>Technology</th><th>Role</th></tr></thead>
<tbody>
<tr><td>Parser</td><td>Gumbo + litehtml</td><td>HTML5 DOM &amp; CSS layout</td></tr>
<tr><td>Script</td><td>mario VM</td><td>JavaScript + DOM / Canvas 2D</td></tr>
<tr><td>Graphics</td><td>EwokOS graph + font</td><td>ARGB8888 frame &amp; FreeType text</td></tr>
<tr><td>UI</td><td>EWUI Toolkit</td><td>Widgets, Tailwind CSS &amp; EWUI Kit</td></tr>
</tbody></table>
<blockquote><strong>Tip:</strong> WebView supports mouse clicks, wheel scrolling, drag scrolling and keyboard input — click inside the page to focus it.</blockquote>
<h3>Inline SVG &amp; local PNG</h3>
<div class="row">
  <div class="panel">
    <svg width="240" height="86" viewBox="0 0 240 86" xmlns="http://www.w3.org/2000/svg">
      <rect x="0" y="0" width="240" height="86" rx="12" fill="#0f172a"/>
      <circle cx="42" cy="43" r="24" fill="#6366f1"/>
      <circle cx="78" cy="43" r="24" fill="#22d3ee"/>
      <circle cx="114" cy="43" r="24" fill="#34d399"/>
      <text x="148" y="49" fill="#e2e8f0" font-size="17" font-family="sans-serif">SVG</text>
    </svg>
  </div>
  <div class="panel">
    <img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAABGdBTUEAALGPC/xhBQAAACBjSFJNAAB6JgAAgIQAAPoAAACA6AAAdTAAAOpgAAA6mAAAF3CculE8AAAAhGVYSWZNTQAqAAAACAAGAQYAAwAAAAEAAgAAARIAAwAAAAEAAQAAARoABQAAAAEAAABWARsABQAAAAEAAABeASgAAwAAAAEAAgAAh2kABAAAAAEAAABmAAAAAAAAAEgAAAABAAAASAAAAAEAAqACAAQAAAABAAAAQKADAAQAAAABAAAAQAAAAADVcQOiAAAACXBIWXMAAAsTAAALEwEAmpwYAAADRmlUWHRYTUw6Y29tLmFkb2JlLnhtcAAAAAAAPHg6eG1wbWV0YSB4bWxuczp4PSJhZG9iZTpuczptZXRhLyIgeDp4bXB0az0iWE1QIENvcmUgNi4wLjAiPgogICA8cmRmOlJERiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICAgICA8cmRmOkRlc2NyaXB0aW9uIHJkZjphYm91dD0iIgogICAgICAgICAgICB4bWxuczp0aWZmPSJodHRwOi8vbnMuYWRvYmUuY29tL3RpZmYvMS4wLyIKICAgICAgICAgICAgeG1sbnM6ZXhpZj0iaHR0cDovL25zLmFkb2JlLmNvbS9leGlmLzEuMC8iPgogICAgICAgICA8dGlmZjpDb21wcmVzc2lvbj4xPC90aWZmOkNvbXByZXNzaW9uPgogICAgICAgICA8dGlmZjpSZXNvbHV0aW9uVW5pdD4yPC90aWZmOlJlc29sdXRpb25Vbml0PgogICAgICAgICA8dGlmZjpYUmVzb2x1dGlvbj43MjwvdGlmZjpYUmVzb2x1dGlvbj4KICAgICAgICAgPHRpZmY6WVJlc29sdXRpb24+NzI8L3RpZmY6WVJlc29sdXRpb24+CiAgICAgICAgIDx0aWZmOlBob3RvbWV0cmljSW50ZXJwcmV0YXRpb24+MjwvdGlmZjpQaG90b21ldHJpY0ludGVycHJldGF0aW9uPgogICAgICAgICA8dGlmZjpPcmllbnRhdGlvbj4xPC90aWZmOk9yaWVudGF0aW9uPgogICAgICAgICA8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" width="64" height="64" alt="EwokOS">
    <p style="margin:4px 0 0 0;color:#64748b;font-size:13px;">PNG via <code>data:</code> URI</p>
  </div>
</div>
<h3>Form controls</h3>
<div class="panel">
  <p style="margin:0 0 8px 0;">Native <code>&lt;input&gt;</code> and <code>&lt;button&gt;</code> elements:</p>
  <input type="text" placeholder="Type your name...">
  <button>Submit</button>
</div>
<div class="tip">Try the <strong>Markdown</strong> and <strong>JavaScript</strong> tabs above — all three are driven by the same EWUI WebView component.</div>
<p class="footer">Rendered by ewebview · litehtml + Gumbo · EWUI WebView in EwokOS</p>
</body></html>)HTML";
}

const char* markdownPage() {
	return R"MD(# EWUI WebView × Markdown

> Markdown is converted to styled HTML with the **same CommonMark/GFM parser** as the EWUI `Markdown` widget, then laid out and painted by **ewebview**.

## Text & inline styles

This paragraph has **bold**, *italic*, ***bold italic***, ~~strikethrough~~, `inline code`, and a [link to ewokos.projects](https://github.com/MisaZhu/ewokos.projects).

### Task list

- [x] Headings, paragraphs, emphasis
- [x] Lists, quotes, tables and code blocks
- [x] Inline SVG diagrams
- [ ] Your next page...

### Feature table

| Feature | Parser | Renderer |
| :--- | :---: | ---: |
| Markdown | EWUI Markdown | WebView |
| CSS | Gumbo / litehtml | ewebview |
| JavaScript | mario VM | ewebview |

### Code block

```cpp
#include <ewui/WebView.h>

WebView* web = new WebView();
web->setMarkdown(source);   // Markdown -> styled HTML
```

### Inline SVG diagram

<svg width="420" height="86" viewBox="0 0 420 86" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="8" width="112" height="64" rx="12" fill="#4f46e5"/>
  <text x="20" y="47" fill="#ffffff" font-size="18" font-family="sans-serif">MARKDOWN</text>
  <rect x="154" y="8" width="112" height="64" rx="12" fill="#0ea5e9"/>
  <text x="184" y="47" fill="#ffffff" font-size="18" font-family="sans-serif">HTML</text>
  <rect x="308" y="8" width="112" height="64" rx="12" fill="#10b981"/>
  <text x="342" y="47" fill="#ffffff" font-size="18" font-family="sans-serif">EWEB</text>
  <text x="128" y="47" fill="#64748b" font-size="20" font-family="sans-serif">→</text>
  <text x="282" y="47" fill="#64748b" font-size="20" font-family="sans-serif">→</text>
</svg>

### Math source

Inline $E = mc^2$ and a display formula:

$$
\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}
$$

---

> Rendered from Markdown to HTML, then laid out and painted by ewebview inside EWUI WebView.
)MD";
}

const char* jsPage() {
	return R"JS(<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>JavaScript Playground</title>
<style>
html,body{margin:0;padding:0;background:#f8fafc;color:#0f172a;}
body{padding:18px 22px;font-size:15px;}
.hero{background:#1e1b4b;color:#ffffff;padding:14px 20px;border-radius:14px;margin-bottom:14px;}
.hero h1{margin:0 0 4px 0;font-size:25px;color:#ffffff;}
.hero p{margin:0;color:#c7d2fe;font-size:13px;}
.grid{display:flex;gap:12px;margin-bottom:12px;}
.col{flex:1;}
.card{background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;}
.card h2{margin:0 0 6px 0;font-size:17px;color:#0f172a;}
.big{font-size:42px;color:#4f46e5;margin:2px 0 8px 0;}
button{background:#4f46e5;color:#ffffff;border:none;border-radius:8px;padding:8px 14px;margin-right:6px;font-size:14px;}
.alt{background:#0ea5e9;}
.warn{background:#e11d48;}
.clock{font-family:monospace;font-size:30px;color:#0f172a;margin:6px 0;}
.small{font-size:12px;color:#64748b;margin:6px 0 0 0;}
#status{color:#059669;font-size:13px;margin:8px 0 0 0;}
canvas{background:#f1f5f9;border-radius:10px;display:block;}
.footer{text-align:center;color:#64748b;font-size:12px;margin-top:12px;}
</style></head>
<body>
<div class="hero">
  <h1>JavaScript Playground</h1>
  <p>HTML + CSS + JavaScript running inside EWUI WebView — mario VM, DOM events and Canvas 2D.</p>
</div>
<div class="grid">
  <div class="col"><div class="card">
    <h2>Interactive counter</h2>
    <div id="count" class="big">0</div>
    <button id="btn1" onclick="bump(1)">Click me +1</button>
    <button class="alt" onclick="bump(5)">+5</button>
    <button class="warn" onclick="resetCounter()">Reset</button>
    <p id="status">Ready — click a button!</p>
  </div></div>
  <div class="col"><div class="card">
    <h2>Live clock</h2>
    <div id="clock" class="clock">--:--:--</div>
    <p class="small">Updated by <code>setInterval()</code> in the page script</p>
    <p class="small">DOM text is updated from JavaScript at runtime.</p>
  </div></div>
</div>
<div class="card">
  <h2>Canvas 2D animation</h2>
  <canvas id="chart" width="520" height="150" style="width:520px;height:150px;"></canvas>
  <p class="small">Drawn with CanvasRenderingContext2D from JavaScript</p>
</div>
<p class="footer">Try the toolbar's “Eval JS +10” button to call page JavaScript from C++.</p>
<script>
var count = 0;
var ticks = 0;
function bump(n) {
  count = count + n;
  var el = document.getElementById('count');
  if (el) el.innerHTML = '' + count;
  var st = document.getElementById('status');
  if (st) st.innerHTML = 'Counter updated to ' + count + ' via JavaScript';
}
function resetCounter() {
  count = 0;
  var el = document.getElementById('count');
  if (el) el.innerHTML = '0';
  var st = document.getElementById('status');
  if (st) st.innerHTML = 'Counter reset';
}
window.hostBump = function() { bump(10); };

function pad2(n) { return (n < 10 ? '0' : '') + n; }
function tickClock() {
  var el = document.getElementById('clock');
  if (!el) return;
  if (typeof Date !== 'undefined') {
    var d = new Date();
    el.innerHTML = pad2(d.getHours()) + ':' + pad2(d.getMinutes()) + ':' + pad2(d.getSeconds());
  } else {
    el.innerHTML = 'tick ' + ticks;
  }
  ticks = ticks + 1;
}
tickClock();
setInterval(tickClock, 1000);

var canvas = document.getElementById('chart');
var ctx = canvas ? canvas.getContext('2d') : null;
var phase = 0;
var heights = [70, 110, 88, 122, 64, 100];
var colors = ['#6366f1', '#0ea5e9', '#10b981', '#f59e0b', '#f43f5e', '#8b5cf6'];
function drawChart() {
  if (!ctx) return;
  var w = 520, h = 150;
  ctx.fillStyle = '#f1f5f9';
  ctx.fillRect(0, 0, w, h);
  for (var i = 0; i < 6; i++) {
    var bh = heights[i] + ((phase + i * 17) % 30);
    var x = 28 + i * 78;
    var y = 134 - bh;
    ctx.fillStyle = colors[i];
    ctx.fillRect(x, y, 52, bh);
  }
  ctx.fillStyle = '#0f172a';
  ctx.font = '15px sans-serif';
  ctx.fillText('Canvas 2D - frame ' + ticks, 16, 24);
  phase = phase + 7;
}
drawChart();
setInterval(drawChart, 120);
</script>
</body></html>)JS";
}

std::string tabClass(bool active) {
	return std::string("flex-1 h-full rounded-xl text-sm font-bold border ") +
		(active
			? "bg-indigo-500 text-white border-indigo-400 shadow-lg"
			: "bg-slate-800 text-slate-300 border-slate-700 hover:bg-slate-700 active:bg-slate-600");
}

} /* namespace */

int main(int argc, char** argv) {
	(void)argc;
	(void)argv;

	X x;
	WidgetWin win;

	Element view = root().flex().flex_col().size_full().p_4().gap_3()
		.bg("slate-950");
	RootWidget* rootWidget = static_cast<RootWidget*>(view.widget());

	/* ---------------- Header ---------------- */
	Element logoEl = div().flex().flex_row().items_center().justify_center()
		.raw_class("w-11 h-11").rounded_xl().bg_gradient_to_br()
		.from("indigo-500").to("cyan-500").shadow_lg();
	logoEl.child(label("W").w_full().h_full().text_center().text_xl().font_bold().text_color("white"));

	Element titleCol = div().flex().flex_col().justify_center().gap_1().flex_1();
	titleCol.children(
		label("EWUI WebView").raw_class("h-6").text_left().text_xl().font_bold().text_color("white"),
		label("HTML · CSS · JavaScript · Markdown").raw_class("h-4").text_left().text_xs().text_color("slate-400")
	);
	Element brand = div().flex().flex_row().items_center().gap_3().flex_1().h_full();
	brand.children(logoEl, titleCol);

	/* ---------------- WebView ---------------- */
	Element webEl(new DemoWebView());
	DemoWebView* web = static_cast<DemoWebView*>(webEl.widget());
	webEl.flex_1().w_full().h_full().bg("white");

	Element webCard = div().flex().flex_col().flex_1().rounded_2xl().bg("slate-800")
		.p_1().border().border_color("slate-700").shadow_2xl();
	webCard.child(webEl);

	/* Status row */
	Element urlLabelEl = label("inline:html").flex_1().h_5().text_left().text_xs().text_color("slate-400");
	Label* urlLabel = urlLabelEl.widgetAs<Label>();
	Element titleLabelEl = label("EWUI WebView").raw_class("w-[260px]").h_5().text_right().text_xs().text_color("slate-500");
	Label* titleLabel = titleLabelEl.widgetAs<Label>();
	Element statusLabelEl = label("EWUI WebView · ewebview engine").raw_class("w-[260px]").h_5().text_right().text_xs().text_color("slate-500");
	Label* statusLabel = statusLabelEl.widgetAs<Label>();
	Element statusRow = div().flex().flex_row().items_center().gap_3().h_5();
	statusRow.children(urlLabelEl, titleLabelEl, statusLabelEl);

	/* ---------------- Tabs / toolbar ---------------- */
	Element htmlTabEl = button("HTML");
	Element mdTabEl = button("Markdown");
	Element jsTabEl = button("JavaScript");
	LabelButton* htmlTab = htmlTabEl.widgetAs<LabelButton>();
	LabelButton* mdTab = mdTabEl.widgetAs<LabelButton>();
	LabelButton* jsTab = jsTabEl.widgetAs<LabelButton>();

	Element tabsRow = div().flex().flex_row().gap_2().raw_class("w-[292px] h-10");
	tabsRow.children(htmlTabEl, mdTabEl, jsTabEl);

	Element evalBtn = button("Eval JS +10").raw_class("w-[116px] h-10").rounded_xl()
		.bg("emerald-600")
		.hover([](Tw& s) { s.bg("emerald-500"); })
		.active([](Tw& s) { s.bg("emerald-700"); })
		.text_color("white").font_bold().text_sm()
		.on_click([web, statusLabel]() {
			web->evalJS("if (typeof hostBump === 'function') hostBump(10);");
			if(statusLabel != NULL)
				statusLabel->setLabel("evalJS() called");
		});
	Element reloadBtn = button("Reload").raw_class("w-[88px] h-10").rounded_xl()
		.bg("slate-800").border().border_color("slate-700")
		.hover([](Tw& s) { s.bg("slate-700"); })
		.active([](Tw& s) { s.bg("slate-600"); })
		.text_color("slate-200").font_bold().text_sm()
		.on_click([web, statusLabel]() {
			web->reload();
			if(statusLabel != NULL)
				statusLabel->setLabel("Reloading...");
		});

	Element tools = div().flex().flex_row().items_center().gap_2().h_10();
	tools.children(tabsRow, evalBtn, reloadBtn);

	Element headerRow = div().flex().flex_row().items_center().gap_4().h_12();
	headerRow.children(brand, tools);

	view.children(headerRow, webCard, statusRow);

	/* ---------------- Behaviour ---------------- */
	auto setText = [](Label* l, const std::string& s) {
		if(l != NULL && l->getLabel() != s)
			l->setLabel(s);
	};

	web->onUrlChanged = [setText, urlLabel](const std::string& url) {
		setText(urlLabel, url);
	};
	web->onTitleChanged = [setText, titleLabel](const std::string& t) {
		setText(titleLabel, t.empty() ? "Untitled" : t);
	};
	web->onBuildStatus = [setText, statusLabel](const std::string& t, int progress) {
		if(t.empty()) {
			setText(statusLabel, "Ready");
			return;
		}
		char buf[192];
		snprintf(buf, sizeof(buf), "%s %d%%", t.c_str(), progress);
		setText(statusLabel, buf);
	};
	web->onStatusChanged = [setText, statusLabel](const std::string& t) {
		if(!t.empty())
			setText(statusLabel, t);
	};
	web->onDialog = [setText, statusLabel](const std::string& t) {
		setText(statusLabel, "dialog: " + t);
	};
	web->onTasksEnd = [setText, statusLabel]() {
		setText(statusLabel, "Ready");
	};

	int currentTab = 0;
	auto syncTabs = [&]() {
		htmlTab->setClass(tabClass(currentTab == 0).c_str());
		mdTab->setClass(tabClass(currentTab == 1).c_str());
		jsTab->setClass(tabClass(currentTab == 2).c_str());
	};

	std::function<void(int)> showTab;
	showTab = [&, setText](int idx) {
		currentTab = idx;
		syncTabs();
		setText(titleLabel, "Loading...");
		setText(statusLabel, "Building page...");
		if(idx == 0)
			web->loadHtml(htmlPage());
		else if(idx == 1)
			web->loadMarkdown(markdownPage());
		else
			web->loadHtml(jsPage());
	};

	htmlTab->setOnClick([&showTab]() { showTab(0); });
	mdTab->setOnClick([&showTab]() { showTab(1); });
	jsTab->setOnClick([&showTab]() { showTab(2); });

	web->onFirstTick = [showTab]() { showTab(0); };

	syncTabs();
	win.setRoot(static_cast<RootWidget*>(view.release()));
	if(!win.open(&x, -1, -1, -1, X::hidpiSize(620), X::hidpiSize(470),
				"WebView — EWUI Kit", XWIN_STYLE_NORMAL | XWIN_STYLE_NO_BG_EFFECT)) {
		return 1;
	}
	rootWidget->focus(web);
	win.callXIM(true);
	win.setTimer(30);
	widgetXRun(&x, &win);
	return 0;
}
