#ifndef WIDGET_WEBVIEW_HH
#define WIDGET_WEBVIEW_HH

#include <ewui/Scrollable.h>
#include <graph/graph.h>
#include <x++/XTheme.h>
#include <functional>
#include <string>
#include <stdint.h>

/* Opaque ewebview handles (defined in <ewebview.h>/<ewebview_port.h>, included
 * only by WebView.cc so this public header stays lightweight). */
struct ewebview;
struct eweb_surface;

namespace Ewok {

/* WebView - an embedded HTML/CSS/JavaScript view for EWUI.
 *
 * It wraps libewebview (the EwokOS xBrowser engine) as a normal EWUI widget:
 * pages are rendered by ewebview on its engine thread into a pooled surface,
 * and WebView blits the latest adopted frame in onRepaint(). The EWUI widget
 * only translates input/scroll/resize and pumps ewebview_tick() in onTimer().
 *
 * Sources can be:
 *   - URLs: http(s)://, file://, res://, data:
 *   - raw HTML: loadHtml() / setHtml()
 *   - Markdown: loadMarkdown() / setMarkdown() (converted to styled HTML using
 *     the same CommonMark/GFM parser as the EWUI Markdown widget)
 *
 * JavaScript runs by default (EWEB JS VM + DOM/Canvas bridges). Disable it with
 * setJSEnabled(false). Optional std::function callbacks report navigation,
 * title, status, build progress and sub-resource activity on the UI thread.
 */
class WebView: public Scrollable {
public:
	/* dpr = device pixels per CSS pixel. <= 0 follows the X HiDPI ratio. */
	explicit WebView(float dpr = 0.0f);
	virtual ~WebView();

	float getDpr() const { return dprValue; }

	/* Navigation (UI thread; queues work and returns immediately). */
	bool loadUrl(const std::string& url);
	bool loadHtml(const std::string& html);
	bool loadMarkdown(const std::string& markdown);
	void setHtml(const std::string& html) { loadHtml(html); }
	void setMarkdown(const std::string& markdown) { loadMarkdown(markdown); }
	void stopLoading();
	void reload();
	void evalJS(const std::string& js);

	/* Configuration. */
	void setDefaultCSS(const std::string& url);
	void setJSEnabled(bool enabled);
	bool isJSEnabled() const { return jsEnabled; }
	/* Base directory/URL used for relative resources in loadMarkdown(). */
	void setBasePath(const std::string& path) { basePath = path; }

	/* State mirrors (UI thread). */
	const std::string& getCurrentUrl() const { return currentUrl; }
	const std::string& getUrl() const { return currentUrl; }
	const std::string& getTitle() const { return title; }
	const std::string& getStatus() const { return statusText; }
	int getProgress() const { return buildProgress; }
	bool isBuilding() const { return buildOverlay; }
	bool isIdle() const;

	/* Optional callbacks, fired on the UI thread inside onTimer(). */
	std::function<void(const std::string&)> onUrlChanged;
	std::function<void(const std::string&)> onTitleChanged;
	std::function<void(const std::string&)> onStatusChanged;
	std::function<void(const std::string&, int)> onBuildStatus;
	std::function<void(const std::string&)> onDialog;
	std::function<void(const std::string&, int)> onTaskStart;
	std::function<void(const std::string&, int)> onTaskEnd;
	std::function<void(const std::string&, int)> onTaskFailed;
	std::function<void()> onTasksEnd;

	const char* styleType() const override { return "WebView"; }

protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) override;
	void onResize() override;
	void onTimer(uint32_t timerFPS, uint32_t timerSteps) override;
	bool onScroll(int step, bool horizontal) override;
	void updateScroller() override;
	bool onMouse(xevent_t* ev) override;
	bool onIM(xevent_t* ev) override;
	void setAttr(const string& attr, json_var_t* value) override;

private:
	static void cbFrame(void* ud, eweb_surface* frame,
			int frameScrollX, int frameScrollY, int docW, int docH);
	static void cbScroll(void* ud, int x, int y, int docW, int docH);
	static void cbUrl(void* ud, const char* url);
	static void cbTitle(void* ud, const char* title);
	static void cbStatus(void* ud, const char* text, int progress);
	static void cbBuildStatus(void* ud, const char* text, int progress, bool overlay);
	static void cbDialog(void* ud, const char* text);
	static void cbTaskStart(void* ud, const char* url, int type);
	static void cbTaskEnd(void* ud, const char* url, int type);
	static void cbTaskFailed(void* ud, const char* url, int type);
	static void cbTasksEnd(void* ud);

	void adoptFrame(eweb_surface* frame, int renderX, int renderY, int docW, int docH);
	void uiLocalScroll(int newX, int newY);
	std::string wrapMarkdown(const std::string& fragment) const;

	ewebview* view;
	bool jsEnabled;

	/* HiDPI: device pixels per logical CSS pixel. */
	float dprValue;

	/* Last adopted frame from the engine (opaque surface handle; its native
	 * device-pixel graph_t* is recovered through the EwokOS port accessor). */
	eweb_surface* displayCache;
	int frameScrollX;
	int frameScrollY;
	int docW;
	int docH;
	int scrollX;
	int scrollY;

	std::string currentUrl;
	std::string title;
	std::string statusText;
	std::string buildStatus;
	std::string basePath;
	int buildProgress;
	bool buildOverlay;
	uint64_t lastStatLogAt;
};

}

#endif
