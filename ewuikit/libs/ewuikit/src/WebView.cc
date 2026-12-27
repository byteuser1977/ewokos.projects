/* WebView.cc - an EWUI widget embedding the ewebview HTML/CSS/JS engine.
 *
 * Ported from the existing Widget++ front-end
 * (projects/browser/libs/widget++/src/WidgetWebview/WidgetWebview.cc) and
 * adapted to the EWUI toolkit:
 *   - inherits EWUI Scrollable (wheel/drag/scrollbar support)
 *   - uses <ewebview.h> / eweb_port_ewokos() from projects/browser
 *   - blits the engine's pooled graph_t frame with zero copy
 *   - forwards mouse + keyboard events, handles resize/scroll/build overlay
 *   - adds loadHtml()/loadMarkdown() using ewebview's data: URL support and
 *     markdownToHtml() (the EWUI Markdown parser)
 */

#include <ewui/WebView.h>
#include <ewui/Markdown.h>
#include <ewui/ControlUtil.h>
#include <ewui/RootWidget.h>
#include <ewui/WidgetWin.h>

#include <ewebview.h>
#include <ewebview_port.h>

#include <font/font.h>
#include <x/x.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/klog.h>
#include <ewoksys/keydef.h>

#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <math.h>

using namespace Ewok;

static inline graph_t* frameGraph(eweb_surface_t* s) {
	return (graph_t*)eweb_port_ewokos_surface_native(s);
}

/* ------------------------------------------------------------------ */
/* HTML helpers                                                        */
/* ------------------------------------------------------------------ */
static std::string htmlAttrEscape(const std::string& s) {
	std::string out;
	out.reserve(s.size() + 16);
	for(size_t i = 0; i < s.size(); i++) {
		char c = s[i];
		switch(c) {
		case '&': out += "&amp;"; break;
		case '<': out += "&lt;"; break;
		case '>': out += "&gt;"; break;
		case '"': out += "&quot;"; break;
		case '\'': out += "&#39;"; break;
		default: out += c; break;
		}
	}
	return out;
}

/* Build a percent-encoded data: URL (ewebview's decode_data_url decodes it
 * synchronously on the engine thread, so inline HTML/Markdown/default CSS
 * needs no filesystem/network round-trip). */
static std::string textDataUrl(const char* mime, const std::string& text) {
	static const char hex[] = "0123456789ABCDEF";
	std::string url = "data:";
	url += mime;
	url += ",";
	url.reserve(url.size() + text.size() * 2);
	for(size_t i = 0; i < text.size(); i++) {
		unsigned char c = (unsigned char)text[i];
		if((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
				(c >= '0' && c <= '9') || c == '-' || c == '_' ||
				c == '.' || c == '~' || c == '+' || c == '/' || c == '=') {
			url += (char)c;
		}
		else {
			url += '%';
			url += hex[(c >> 4) & 0xF];
			url += hex[c & 0xF];
		}
	}
	return url;
}

static std::string htmlDataUrl(const std::string& html) {
	return textDataUrl("text/html;charset=utf-8", html);
}

/* Minimal HTML5 UA stylesheet. ewebview/litehtml ship no built-in UA CSS:
 * without a default sheet every element is an anonymous inline box (head,
 * title and style text would even appear in the page flow) and tables/lists
 * lose their structure. The EwokOS xBrowser front-end loads an external
 * default.css; WebView embeds this compact equivalent as a data: URL so the
 * component is self-contained. */
static const char* kDefaultUaCss =
	"html{display:block;}"
	"head,meta,title,link,style,script,template,video,audio,source,track,iframe,noscript,option{display:none;}"
	"body{display:block;margin:8px;}"
	"p{display:block;margin-top:1em;margin-bottom:1em;}"
	"div,h1,h2,h3,h4,h5,h6,article,aside,footer,header,main,nav,section,figure,figcaption,"
	"blockquote,pre,hr,dl,dt,dd,form{display:block;}"
	"span,em,strong,b,i,a,code,small,label{display:inline;}"
	"b,strong{font-weight:bold;}"
	"i,em{font-style:italic;}"
	"a{color:#2563eb;text-decoration:underline;}"
	"h1{font-size:2em;font-weight:bold;margin-top:0.67em;margin-bottom:0.67em;}"
	"h2{font-size:1.5em;font-weight:bold;margin-top:0.83em;margin-bottom:0.83em;}"
	"h3{font-size:1.17em;font-weight:bold;margin-top:1em;margin-bottom:1em;}"
	"h4{font-weight:bold;margin-top:1.33em;margin-bottom:1.33em;}"
	"h5{font-size:0.83em;font-weight:bold;margin-top:1.67em;margin-bottom:1.67em;}"
	"h6{font-size:0.67em;font-weight:bold;margin-top:2.33em;margin-bottom:2.33em;}"
	"br{display:inline-block;}"
	"img,svg{display:inline-block;}"
	"hr{display:block;margin-top:0.5em;margin-bottom:0.5em;border-style:inset;border-width:1px;}"
	"table{display:table;border-collapse:separate;border-spacing:2px;}"
	"thead,tbody,tfoot{display:table-row-group;}"
	"tr{display:table-row;}"
	"td,th{display:table-cell;padding:1px;}"
	"th{font-weight:bold;}"
	"ul,ol{display:block;margin-top:1em;margin-bottom:1em;padding-left:40px;}"
	"ul{list-style-type:disc;}"
	"ol{list-style-type:decimal;}"
	"li{display:list-item;}"
	"blockquote{display:block;margin-top:1em;margin-bottom:1em;margin-left:40px;margin-right:40px;}"
	"pre{display:block;font-family:monospace;white-space:pre;margin-top:1em;margin-bottom:1em;}"
	"code,kbd,samp,tt{font-family:monospace;}"
	"input,textarea,select,button{display:inline-block;margin:0;}"
	"[hidden]{display:none;}";

/* Extract <title>...</title> text from an inline HTML document (case-insensitive
 * tag match; entities are left as-is). ewebview only fires on_title for
 * document.title mutations, so loadHtml() reports the initial document title
 * itself. */
static std::string extractHtmlTitle(const std::string& html) {
	const char* open = "<title";
	const char* close = "</title>";
	for(size_t i = 0; i + 6 < html.size(); i++) {
		if(strncasecmp(html.c_str() + i, open, 6) != 0)
			continue;
		size_t gt = html.find('>', i + 6);
		if(gt == std::string::npos)
			break;
		size_t end = html.find(close, gt + 1);
		size_t endCase = std::string::npos;
		if(end == std::string::npos) {
			for(size_t k = gt + 1; k + 8 <= html.size(); k++) {
				if(strncasecmp(html.c_str() + k, close, 8) == 0) {
					endCase = k;
					break;
				}
			}
			if(endCase == std::string::npos)
				break;
			end = endCase;
		}
		std::string t = html.substr(gt + 1, end - (gt + 1));
		size_t b = t.find_first_not_of(" \t\r\n");
		size_t e = t.find_last_not_of(" \t\r\n");
		if(b == std::string::npos)
			return "";
		return t.substr(b, e - b + 1);
	}
	return "";
}

static std::string normalizeBaseHref(const std::string& path) {
	if(path.empty())
		return "";
	std::string u = path;
	if(u.find("://") == std::string::npos) {
		if(u.empty() || u[0] != '/')
			u = "/" + u;
		u = "file://" + u;
	}
	if(!u.empty() && u[u.size() - 1] != '/')
		u += "/";
	return u;
}

static const char* kMarkdownCss =
	"html,body{margin:0;padding:0;background:#ffffff;color:#1e293b;}"
	"body{padding:22px 28px;font-size:15px;line-height:1.65;}"
	"h1{font-size:28px;color:#0f172a;margin:0 0 14px 0;padding-bottom:8px;"
	"border-bottom:2px solid #e2e8f0;}"
	"h2{font-size:22px;color:#0f172a;margin:20px 0 10px 0;padding-bottom:4px;"
	"border-bottom:1px solid #e2e8f0;}"
	"h3{font-size:18px;color:#1e293b;margin:16px 0 8px 0;}"
	"h4,h5,h6{font-size:16px;color:#334155;margin:12px 0 6px 0;}"
	"p{margin:0 0 12px 0;}"
	"a{color:#2563eb;text-decoration:underline;}"
	"strong{color:#0f172a;}"
	"code{font-family:monospace;background:#f1f5f9;color:#be185d;"
	"padding:1px 5px;border-radius:4px;font-size:13px;}"
	"pre{background:#0f172a;color:#e2e8f0;padding:14px 16px;border-radius:10px;"
	"font-family:monospace;font-size:13px;line-height:1.5;margin:12px 0;"
	"white-space:pre-wrap;}"
	"pre code{background:transparent;color:inherit;padding:0;}"
	"blockquote{margin:12px 0;padding:8px 16px;border-left:4px solid #818cf8;"
	"background:#f8fafc;color:#475569;}"
	"ul,ol{margin:6px 0 14px 0;padding-left:26px;}"
	"li{margin:3px 0;}"
	"li p{margin:0;}"
	"li.task-item{list-style:none;margin-left:-22px;}"
	"li.task-item p{display:inline;margin:0;}"
	"li.task-item input{display:inline-block;margin-right:6px;}"
	"hr{border:none;border-top:1px solid #e2e8f0;margin:18px 0;}"
	"table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px;}"
	"th,td{border:1px solid #e2e8f0;padding:7px 11px;text-align:left;}"
	"th{background:#f1f5f9;color:#0f172a;font-weight:bold;}"
	"tbody tr:nth-child(even) td{background:#f8fafc;}"
	"img{max-width:100%;}"
	".math-inline{display:inline-block;vertical-align:middle;padding:0 2px;}"
	".math-block{display:block;text-align:center;background:#fffbeb;"
	"border:1px solid #fde68a;border-radius:8px;padding:12px 14px;margin:12px 0;"
	"font-family:monospace;color:#b45309;white-space:pre-wrap;}"
	".svg-block{margin:14px 0;text-align:center;}"
	".link{color:#2563eb;text-decoration:underline;}";

/* ------------------------------------------------------------------ */
/* Lifecycle                                                           */
/* ------------------------------------------------------------------ */
WebView::WebView(float dpr)
	: view(NULL), jsEnabled(true), dprValue((dpr > 0.0f) ? dpr : x_hidpi_ratio()),
	  displayCache(NULL), frameScrollX(0), frameScrollY(0), docW(0), docH(0),
	  scrollX(0), scrollY(0), buildProgress(0), buildOverlay(false),
	  lastStatLogAt(0) {
	if(dprValue < 1.0f)
		dprValue = 1.0f;
	else if(dprValue > 4.0f)
		dprValue = 4.0f;

	eweb_port_t port;
	eweb_port_ewokos(&port, NULL);
	/* Must precede ewebview_create() / set_viewport so the frame pool
	 * allocates at device resolution. */
	eweb_port_ewokos_set_dpr(dprValue);
	view = ewebview_create(&port);
	if(view == NULL) {
		slog("[WebView] ewebview_create failed\n");
		return;
	}

	eweb_listener_t lis;
	eweb_listener_init(&lis);
	lis.ud = this;
	lis.on_frame = cbFrame;
	lis.on_scroll = cbScroll;
	lis.on_url = cbUrl;
	lis.on_title = cbTitle;
	lis.on_status = cbStatus;
	lis.on_build_status = cbBuildStatus;
	lis.on_dialog = cbDialog;
	lis.on_task_start = cbTaskStart;
	lis.on_task_end = cbTaskEnd;
	lis.on_task_failed = cbTaskFailed;
	lis.on_tasks_end = cbTasksEnd;
	ewebview_set_listener(view, &lis);
	/* Install the embedded UA stylesheet as the default sheet. */
	std::string uaCss = textDataUrl("text/css;charset=utf-8", kDefaultUaCss);
	ewebview_set_default_css(view, uaCss.c_str());
}

WebView::~WebView() {
	if(view != NULL) {
		if(displayCache != NULL) {
			ewebview_release_frame(view, displayCache);
			displayCache = NULL;
		}
		ewebview_destroy(view);
		view = NULL;
	}
}

/* ------------------------------------------------------------------ */
/* Navigation / configuration                                          */
/* ------------------------------------------------------------------ */
bool WebView::loadUrl(const std::string& url) {
	if(view == NULL || url.empty())
		return false;
	ewebview_load(view, url.c_str());
	return true;
}

bool WebView::loadHtml(const std::string& html) {
	if(view == NULL)
		return false;
	currentUrl = "inline:html";
	title = extractHtmlTitle(html);
	if(onUrlChanged)
		onUrlChanged(currentUrl);
	if(onTitleChanged)
		onTitleChanged(title);
	std::string url = htmlDataUrl(html);
	ewebview_load(view, url.c_str());
	return true;
}

std::string WebView::wrapMarkdown(const std::string& fragment) const {
	std::string doc;
	doc.reserve(fragment.size() + 4096);
	doc += "<!DOCTYPE html><html><head><meta charset=\"utf-8\">";
	std::string base = normalizeBaseHref(basePath);
	if(!base.empty())
		doc += "<base href=\"" + htmlAttrEscape(base) + "\">";
	doc += "<style>";
	doc += kMarkdownCss;
	doc += "</style></head><body>";
	doc += fragment;
	doc += "</body></html>";
	return doc;
}

bool WebView::loadMarkdown(const std::string& markdown) {
	if(view == NULL)
		return false;
	currentUrl = "inline:markdown";
	title = "EWUI WebView × Markdown";
	if(onUrlChanged)
		onUrlChanged(currentUrl);
	if(onTitleChanged)
		onTitleChanged(title);
	std::string fragment = markdownToHtml(markdown);
	std::string doc = wrapMarkdown(fragment);
	std::string url = htmlDataUrl(doc);
	ewebview_load(view, url.c_str());
	return true;
}

void WebView::stopLoading() {
	if(view != NULL)
		ewebview_stop(view);
}

void WebView::reload() {
	if(view != NULL)
		ewebview_reload(view);
}

void WebView::evalJS(const std::string& js) {
	if(view != NULL)
		ewebview_eval_js(view, js.c_str());
}

void WebView::setDefaultCSS(const std::string& url) {
	if(view != NULL)
		ewebview_set_default_css(view, url.c_str());
}

void WebView::setJSEnabled(bool enabled) {
	jsEnabled = enabled;
	if(view != NULL)
		ewebview_set_js_enabled(view, enabled);
}

bool WebView::isIdle() const {
	return view != NULL && ewebview_is_idle(view);
}

/* ------------------------------------------------------------------ */
/* ewebview listener trampolines (UI thread, inside ewebview_tick)     */
/* ------------------------------------------------------------------ */
void WebView::cbFrame(void* ud, eweb_surface* frame,
		int frameScrollX, int frameScrollY, int docW, int docH) {
	WebView* self = (WebView*)ud;
	if(self != NULL)
		self->adoptFrame(frame, frameScrollX, frameScrollY, docW, docH);
}

void WebView::cbScroll(void* ud, int x, int y, int docW, int docH) {
	WebView* self = (WebView*)ud;
	if(self == NULL)
		return;
	self->scrollX = x;
	self->scrollY = y;
	self->docW = docW;
	self->docH = docH;
	self->updateScroller();
	self->update();
}

void WebView::cbUrl(void* ud, const char* url) {
	WebView* self = (WebView*)ud;
	if(self == NULL || url == NULL)
		return;
	std::string u(url);
	/* Don't expose huge data: URLs generated for loadHtml/loadMarkdown. */
	if(u.compare(0, 5, "data:") == 0)
		return;
	self->currentUrl = u;
	if(self->onUrlChanged)
		self->onUrlChanged(u);
}

void WebView::cbTitle(void* ud, const char* title) {
	WebView* self = (WebView*)ud;
	if(self == NULL)
		return;
	self->title = (title != NULL) ? title : "";
	if(self->onTitleChanged)
		self->onTitleChanged(self->title);
}

void WebView::cbStatus(void* ud, const char* text, int progress) {
	WebView* self = (WebView*)ud;
	if(self == NULL)
		return;
	self->statusText = (text != NULL) ? text : "";
	if(self->onStatusChanged)
		self->onStatusChanged(self->statusText);
}

void WebView::cbBuildStatus(void* ud, const char* text, int progress, bool overlay) {
	WebView* self = (WebView*)ud;
	if(self == NULL)
		return;
	self->buildStatus = (text != NULL) ? text : "";
	self->buildProgress = progress;
	self->buildOverlay = overlay;
	if(self->onBuildStatus)
		self->onBuildStatus(self->buildStatus, progress);
	self->update();
}

void WebView::cbDialog(void* ud, const char* text) {
	WebView* self = (WebView*)ud;
	if(self == NULL)
		return;
	if(self->onDialog)
		self->onDialog((text != NULL) ? text : "");
}

void WebView::cbTaskStart(void* ud, const char* url, int type) {
	WebView* self = (WebView*)ud;
	if(self != NULL && self->onTaskStart)
		self->onTaskStart((url != NULL) ? url : "", type);
}

void WebView::cbTaskEnd(void* ud, const char* url, int type) {
	WebView* self = (WebView*)ud;
	if(self != NULL && self->onTaskEnd)
		self->onTaskEnd((url != NULL) ? url : "", type);
}

void WebView::cbTaskFailed(void* ud, const char* url, int type) {
	WebView* self = (WebView*)ud;
	if(self != NULL && self->onTaskFailed)
		self->onTaskFailed((url != NULL) ? url : "", type);
}

void WebView::cbTasksEnd(void* ud) {
	WebView* self = (WebView*)ud;
	if(self != NULL && self->onTasksEnd)
		self->onTasksEnd();
}

/* ------------------------------------------------------------------ */
/* Frame adoption + scrolling                                          */
/* ------------------------------------------------------------------ */
void WebView::adoptFrame(eweb_surface* frame, int renderX, int renderY,
		int docW, int docH) {
	if(frame == NULL || view == NULL)
		return;
	eweb_surface* old = displayCache;
	displayCache = frame;
	frameScrollX = renderX;
	frameScrollY = renderY;
	this->docW = docW;
	this->docH = docH;
	if(old != NULL)
		ewebview_release_frame(view, old);
	updateScroller();
	update();
}

void WebView::uiLocalScroll(int newX, int newY) {
	int viewW = (int)ceilf((float)area.w / dprValue);
	int viewH = (int)ceilf((float)area.h / dprValue);
	int maxX = docW - viewW;
	if(maxX < 0) maxX = 0;
	int maxY = docH - viewH;
	if(maxY < 0) maxY = 0;
	if(newX < 0) newX = 0; else if(newX > maxX) newX = maxX;
	if(newY < 0) newY = 0; else if(newY > maxY) newY = maxY;
	if(newX == scrollX && newY == scrollY)
		return;
	scrollX = newX;
	scrollY = newY;
	if(view != NULL)
		ewebview_scroll(view, newX, newY);
	updateScroller();
	update();
}

/* ------------------------------------------------------------------ */
/* Widget overrides                                                    */
/* ------------------------------------------------------------------ */
void WebView::onTimer(uint32_t timerFPS, uint32_t timerSteps) {
	(void)timerFPS;
	(void)timerSteps;
	if(view != NULL)
		ewebview_tick(view);
}

void WebView::onRepaint(graph_t* g, XTheme* theme, const grect_t& r) {
	if(g == NULL)
		return;
	if(hasStyle())
		paintStyle(g, theme, r, false);
	else
		graph_fill_rect(g, r.x, r.y, r.w, r.h, 0xffffffff);

	graph_t* frame = frameGraph(displayCache);
	bool hasFrame = (frame != NULL && frame->buffer != NULL);
	if(hasFrame) {
		int overscan = (int)lroundf((float)EWEB_FRAME_OVERSCAN * dprValue);
		int shiftX = (int)lroundf((float)(frameScrollX - scrollX) * dprValue);
		int shiftY = (int)lroundf((float)(frameScrollY - scrollY) * dprValue);
		if(shiftX < -overscan) shiftX = -overscan;
		else if(shiftX > overscan) shiftX = overscan;
		if(shiftY < -overscan) shiftY = -overscan;
		else if(shiftY > overscan) shiftY = overscan;

		int sx = -shiftX;
		int sy = overscan - shiftY;
		int dx = r.x;
		int dy = r.y;
		if(sx < 0) { dx -= sx; sx = 0; }
		if(sy < 0) { dy -= sy; sy = 0; }
		int cw = frame->w - sx;
		int ch = frame->h - sy;
		if(cw > 0 && ch > 0) {
			grect_t oldClip = g->clip;
			graph_set_clip(g, r.x, r.y, r.w, r.h);
			graph_blt(frame, sx, sy, cw, ch, g, dx, dy, cw, ch);
			g->clip = oldClip;
		}
	}
	else {
		graph_fill_rect(g, r.x, r.y, r.w, r.h, 0xffffffff);
	}

	/* Build overlay (progress card shown while ewebview builds a page). */
	if(buildOverlay) {
		int bw = r.w / 3;
		if(bw < 220) bw = 220;
		if(bw > r.w - 16) bw = r.w - 16;
		int bh = 68;
		int bx = r.x + (r.w - bw) / 2;
		int by = r.y + (r.h - bh) / 2;
		if(bw > 40 && r.h > bh + 8) {
			ControlUtil::fillRound(g, bx, by, bw, bh, 12, 0xff0f172a);
			ControlUtil::contourRound(g, bx, by, bw, bh, 12, 1, 0xff334155);
			font_t* ft = theme != NULL ? theme->getFont() : NULL;
			if(ft != NULL)
				graph_draw_text_font(g, bx + 16, by + 14,
						buildStatus.empty() ? "Loading..." : buildStatus.c_str(),
						ft, 14, 0xffe2e8f0);
			int tx = bx + 16;
			int ty = by + bh - 26;
			int tw = bw - 32;
			int th = 8;
			if(tw > 8) {
				ControlUtil::fillRound(g, tx, ty, tw, th, 4, 0xff1e293b);
				int fill = tw * buildProgress / 100;
				if(fill > 0)
					ControlUtil::fillRound(g, tx, ty, fill, th, 4, 0xff6366f1);
			}
		}
	}
}

void WebView::onResize() {
	int viewW = (int)ceilf((float)area.w / dprValue);
	int viewH = (int)ceilf((float)area.h / dprValue);
	if(viewW < 1) viewW = 1;
	if(viewH < 1) viewH = 1;
	dragStep = (uint16_t)(viewH / 4);
	if(dragStep < 8)
		dragStep = 8;
	if(view != NULL)
		ewebview_set_viewport(view, viewW, viewH);
	updateScroller();
}

bool WebView::onScroll(int step, bool horizontal) {
	int oldX = scrollX;
	int oldY = scrollY;
	int newX = scrollX;
	int newY = scrollY;
	if(horizontal)
		newX -= step * dragStep;
	else
		newY -= step * dragStep;
	uiLocalScroll(newX, newY);
	return (scrollX != oldX || scrollY != oldY);
}

void WebView::updateScroller() {
	int viewW = (int)ceilf((float)area.w / dprValue);
	int viewH = (int)ceilf((float)area.h / dprValue);
	setScrollerInfo(docW > 0 ? (uint32_t)docW : 0,
			scrollX > 0 ? (uint32_t)scrollX : 0,
			viewW > 0 ? (uint32_t)viewW : 0, true);
	setScrollerInfo(docH > 0 ? (uint32_t)docH : 0,
			scrollY > 0 ? (uint32_t)scrollY : 0,
			viewH > 0 ? (uint32_t)viewH : 0, false);
}

bool WebView::onMouse(xevent_t* ev) {
	if(ev == NULL)
		return false;

	if(ev->type == XEVT_MOUSE && ev->state == MOUSE_STATE_DOWN) {
		RootWidget* root = getRoot();
		if(root != NULL)
			root->focus(this);
		if(getWin() != NULL)
			getWin()->callXIM(true);
	}

	if(view != NULL && ev->type == XEVT_MOUSE) {
		int state = -1;
		switch(ev->state) {
		case MOUSE_STATE_MOVE:
		case MOUSE_STATE_DRAG: state = EWEB_MOUSE_MOVE; break;
		case MOUSE_STATE_DOWN: state = EWEB_MOUSE_DOWN; break;
		case MOUSE_STATE_UP: state = EWEB_MOUSE_UP; break;
		case MOUSE_STATE_CLICK: state = EWEB_MOUSE_CLICK; break;
		case MOUSE_STATE_DOUBLE_CLICK: state = EWEB_MOUSE_DOUBLE_CLICK; break;
		default: break;
		}
		int32_t btn = ev->value.mouse.button;
		bool isWheel = (ev->state == MOUSE_STATE_MOVE &&
			(btn == MOUSE_BUTTON_SCROLL_UP || btn == MOUSE_BUTTON_SCROLL_DOWN ||
			 btn == MOUSE_BUTTON_SCROLL_LEFT || btn == MOUSE_BUTTON_SCROLL_RIGHT));
		if(isWheel &&
				(btn == MOUSE_BUTTON_SCROLL_UP || btn == MOUSE_BUTTON_SCROLL_DOWN)) {
			gpos_t ip = getInsidePos(ev->value.mouse.x, ev->value.mouse.y);
			eweb_event_t fev;
			memset(&fev, 0, sizeof(fev));
			fev.mouse_state = EWEB_MOUSE_WHEEL;
			fev.button = EWEB_BUTTON_NONE;
			fev.cx = (int)lroundf((float)ip.x / dprValue);
			fev.cy = (int)lroundf((float)ip.y / dprValue);
			fev.wheel = (btn == MOUSE_BUTTON_SCROLL_DOWN) ? 1 : -1;
			ewebview_post_event(view, &fev);
			return true;
		}
		if(state == EWEB_MOUSE_MOVE && isWheel)
			state = -1; /* horizontal wheel: UI-local scroll */
		if(state >= 0) {
			gpos_t ip = getInsidePos(ev->value.mouse.x, ev->value.mouse.y);
			eweb_event_t fev;
			memset(&fev, 0, sizeof(fev));
			fev.mouse_state = state;
			fev.button = (btn == MOUSE_BUTTON_LEFT) ? EWEB_BUTTON_LEFT :
					(btn == MOUSE_BUTTON_MID) ? EWEB_BUTTON_MIDDLE :
					(btn == MOUSE_BUTTON_RIGHT) ? EWEB_BUTTON_RIGHT :
					EWEB_BUTTON_NONE;
			if(ev->state == MOUSE_STATE_DRAG)
				fev.button = EWEB_BUTTON_LEFT;
			fev.cx = (int)lroundf((float)ip.x / dprValue);
			fev.cy = (int)lroundf((float)ip.y / dprValue);
			fev.wheel = 0;
			ewebview_post_event(view, &fev);
		}
	}

	bool handled = Scrollable::onMouse(ev);
	if(handled)
		return true;

	if(ev->state == MOUSE_STATE_MOVE) {
		if(ev->value.mouse.button == MOUSE_BUTTON_SCROLL_UP) {
			scroll(-1, false);
			return true;
		}
		else if(ev->value.mouse.button == MOUSE_BUTTON_SCROLL_DOWN) {
			scroll(1, false);
			return true;
		}
		else if(ev->value.mouse.button == MOUSE_BUTTON_SCROLL_LEFT) {
			scroll(-1, true);
			return true;
		}
		else if(ev->value.mouse.button == MOUSE_BUTTON_SCROLL_RIGHT) {
			scroll(1, true);
			return true;
		}
	}
	return false;
}

static int mapSpecialKey(int v) {
	switch(v) {
	case KEY_BACKSPACE:
	case CONSOLE_LEFT: return EWEB_KEY_BACKSPACE;
	case KEY_TAB: return EWEB_KEY_TAB;
	case KEY_ENTER: return EWEB_KEY_ENTER;
	case KEY_ESC: return EWEB_KEY_ESCAPE;
	case KEY_LEFT: return EWEB_KEY_LEFT;
	case KEY_RIGHT: return EWEB_KEY_RIGHT;
	case KEY_UP: return EWEB_KEY_UP;
	case KEY_DOWN: return EWEB_KEY_DOWN;
	case KEY_HOME: return EWEB_KEY_HOME;
	case KEY_END: return EWEB_KEY_END;
	default: return -1;
	}
}

bool WebView::onIM(xevent_t* ev) {
	if(ev == NULL || ev->type != XEVT_IM)
		return false;
	if(view == NULL)
		return true;
	if(ev->state != XIM_STATE_PRESS && ev->state != XIM_STATE_RELEASE)
		return true;

	int v = ev->value.im.value;
	if(v == KEY_LSHIFT || v == KEY_RSHIFT || v == KEY_CTRL)
		return true;

	bool down = (ev->state == XIM_STATE_PRESS);
	unsigned mods = 0;
	if(ev->value.im.shift)
		mods |= EWEB_MOD_SHIFT;
	if(ev->value.im.ctrl)
		mods |= EWEB_MOD_CTRL;

	eweb_key_event_t kev;
	memset(&kev, 0, sizeof(kev));
	kev.type = down ? EWEB_KEYSTATE_DOWN : EWEB_KEYSTATE_UP;
	kev.mods = (int)mods;

	int special = mapSpecialKey(v);
	if(special >= 0) {
		kev.key = special;
	}
	else if(v >= 32 && v <= 126) {
		if(down && (mods & (EWEB_MOD_CTRL | EWEB_MOD_ALT))) {
			/* physical key path for shortcuts (Ctrl+A/C/V, Alt+...) */
			kev.key = v;
		}
		else if(down) {
			kev.key = EWEB_KEY_CHAR;
			kev.text[0] = (char)v;
			kev.text[1] = 0;
		}
		else {
			/* keyup mirrors the printable physical key (same as SDL port) */
			kev.key = v;
		}
	}
	else {
		return true;
	}
	ewebview_post_key(view, &kev);
	return true;
}

void WebView::setAttr(const string& attr, json_var_t* value) {
	Scrollable::setAttr(attr, value);
	if(attr == "url") {
		const char* url = json_var_get_str(value);
		if(url != NULL)
			loadUrl(url);
	}
	else if(attr == "html") {
		const char* html = json_var_get_str(value);
		if(html != NULL)
			loadHtml(html);
	}
	else if(attr == "markdown") {
		const char* md = json_var_get_str(value);
		if(md != NULL)
			loadMarkdown(md);
	}
	else if(attr == "basePath") {
		const char* path = json_var_get_str(value);
		if(path != NULL)
			setBasePath(path);
	}
}
