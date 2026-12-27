#include <ewui/Container.h>
#include <ewui/RootWidget.h>
#include <ewui/WidgetWin.h>
#include <vector>

namespace Ewok {

void Container::layoutV() {
	int asize = area.h;
	int anum = 0;
	Widget* wd = children;
	while(wd != NULL) {
		if(wd->visible) {
			if(wd->fixed)
				asize -= wd->area.h;
			else
				anum++;
		}
		wd = wd->next;
	}
	if(asize < 0)
		asize = 0;
	else if(anum > 0)
		asize = (float)asize / (float)anum;

	wd = children;
	int h = 0;
	while(wd != NULL) {
		if(wd->visible) {
			int wh = asize;
			if(wd->fixed)
				wh = wd->area.h;
			wd->setArea(0, h, area.w, wh);
			h += wh;//wd->area.h;
		}
		wd = wd->next;
	}
}

void  Container::layoutH() {
	int asize = area.w;
	int anum = 0;
	Widget* wd = children;
	while(wd != NULL) {
		if(wd->visible) {
			if(wd->fixed)
				asize -= wd->area.w;
			else
				anum++;
		}
		wd = wd->next;
	}
	if(asize < 0)
		asize = 0;
	else if(anum > 0)
		asize = (float)asize / (float)anum;

	wd = children;
	int w = 0;
	while(wd != NULL) {
		if(wd->visible) {
			int ww = asize;
			if(wd->fixed)
				ww = wd->area.w;
			wd->setArea(w, 0, ww, area.h);
			w += wd->area.w;
		}
		wd = wd->next;
	}
}

void  Container::layoutO() {
	Widget* wd = children;
	while(wd != NULL) {
		wd->setArea(0, 0, area.w, area.h);
		wd = wd->next;
	}
}

bool  Container::has(Widget* w) {
	Widget* wd = children;
	while(wd != NULL) {
		if(wd == w)
			return true;
		if(wd->isContainer() && ((Container*)wd)->has(w))
			return true;
		wd = wd->next;
	}
	wd = overlays;
	while(wd != NULL) {
		if(wd == w)
			return true;
		if(wd->isContainer() && ((Container*)wd)->has(w))
			return true;
		wd = wd->next;
	}
	return false;
}

void  Container::onLayout() {
}

void  Container::layout() {
	if(area.w <= 0 || area.h <= 0) {
		return;
	}

	if(type == FIXED) {
		onLayout();
		return;
	}
	bool useStyles = hasStyle();
	if(styledTree && !useStyles)
		for(Widget* child = children; child != NULL; child = child->next)
			if(child->hasStyle() || child->styledTree) {
				useStyles = true;
				break;
			}
	if(useStyles && (type == VERTICAL || type == HORIZONTAL)) {
		if(arranging)
			return;
		arranging = true;
		layoutStyled();
		arranging = false;
	}
	else if(type == VERTICAL)
		layoutV();
	else if(type == HORIZONTAL)
		layoutH();
	else if(type == OVERLAP)
		layoutO();
	onLayout();
}

void  Container::onResize() { 
	if(beRoot && styledTree)
		relayoutStyles();
	else
		layout();
	/* overlays own their area but may anchor to it (drop-down lists clamp
	   to the workspace): let them react to the container's new size */
	Widget* wd = overlays;
	while(wd != NULL) {
		wd->onResize();
		wd = wd->next;
	}
}

static bool widgetDisplayNone(Widget* wd) {
	if(wd == NULL)
		return false;
	const Style* s = wd->computedStyle();
	return s != NULL && s->display == Style::DisplayNone;
}

bool  Container::onEvent(xevent_t* ev) {
	if(!visible || disabled)
		return false;
	if(hasStyle()) {
		const Style* sp = computedStyle();
		if(sp != NULL && sp->pointerEvents == 0 && ev->type == XEVT_MOUSE)
			return false;
	}
	/* overlays float above everything: they get the event first */
	Widget* wd = overlaysEnd;
	while(wd != NULL) {
		if(!widgetDisplayNone(wd) && wd->onEvent(ev)) {
			return true;
		}
		wd = wd->prev;
	}
	wd = childrenEnd;
	while(wd != NULL) {
		if(!widgetDisplayNone(wd) && wd->onEvent(ev)) {
			return true;
		}
		wd = wd->prev;
	}
	return false;
}

void  Container::add(Widget* child) {
	child->father = this;
	if(child->hasStyle() || child->styledTree)
		for(Widget* p = this; p != NULL; p = p->father)
			p->styledTree = true;
	if(childrenEnd != NULL) {
		childrenEnd->next = child;
		child->prev = childrenEnd;
	}
	else
		children = child;
	childrenEnd = child;
	num++;
	child->onAdd();

	layout();
	if(styledTree) {
		RootWidget* root = getRoot();
		if(root != NULL)
			root->markFull();
	}
}

void  Container::addOverlay(Widget* child) {
	child->father = this;
	if(overlaysEnd != NULL) {
		overlaysEnd->next = child;
		child->prev = overlaysEnd;
	}
	else
		overlays = child;
	overlaysEnd = child;
	child->onAdd();
	/* no layout(): an overlay owns its area, the regular children keep theirs */
	update();
}

void  Container::removeOverlay(Widget* child) {
	if(child == NULL || child->father != this)
		return;
	if(child->prev != NULL)
		child->prev->next = child->next;
	else
		overlays = child->next;
	if(child->next != NULL)
		child->next->prev = child->prev;
	else
		overlaysEnd = child->prev;
	child->next = NULL;
	child->prev = NULL;
	child->father = NULL;

	RootWidget* root = getRoot();
	if(root != NULL) {
		root->release(child);
		if(root->isPartialRepaint())
			root->markFull();
	}
	update();
}

void  Container::doTimer(uint32_t fps, uint32_t timerSteps) {
	Widget::doTimer(fps, timerSteps);

	Widget* wd = children;
	while(wd != NULL) {
		wd->doTimer(fps, timerSteps);
		wd = wd->next;
	}
	wd = overlays;
	while(wd != NULL) {
		wd->doTimer(fps, timerSteps);
		wd = wd->next;
	}
}

void Container::repaintChild(graph_t* g, XTheme* theme, Widget* wd,
		const grect_t& r, const grect_t& clip, bool partial,
		const grect_t& bounds, bool clipKids) {
	if(widgetDisplayNone(wd))
		return;
	if(dirty)
		wd->dirty = true;
	bool doRepaint = true;
	if(partial) {
		grect_t wa = wd->getRootArea(false);
		doRepaint = (wd->isVisible() && grect_insect(&clip, &wa));
	}
	if(doRepaint) {
		/* a child-only update leaves our surface beneath it stale:
		   opaque widgets that don't cover their whole rect (rounded
		   corners, ink-only draws) would repaint over old pixels.
		   Restore our own background clipped to the child first, so
		   the surface stays owned by whoever paints it, not guessed
		   by the child. Alpha children dirty us on update (legacy
		   propagation) or manage their own canvas (ConsoleWidget). */
		if(!dirty && !wd->isAlpha() && wd->isDirty() && wd->isVisible()) {
			grect_t wa = wd->getRootArea(false);
			graph_set_clip(g, wa.x, wa.y, wa.w, wa.h);
			onRepaint(g, theme, r);
		}
		if(clipKids) {
			wd->hasPaintClip = true;
			wd->paintClip = bounds;
		}
		wd->repaint(g, theme);
	}
}

void  Container::repaint(graph_t* g, XTheme* theme) {
	if(!visible)
		return;
	if(this->themePrivate != NULL)
		theme = this->themePrivate;
	else if(theme == NULL) {
		WidgetWin* win = getWin();
		if(win != NULL)
			theme = win->getTheme();
	}
	if(g == NULL || theme == NULL)
		return;

	const Style* sp = computedStyle();
	if(sp != NULL && sp->display == Style::DisplayNone) {
		dirty = false;
		return;
	}
	RootWidget* root = getRoot();
	bool partial = (root != NULL && root->isPartialRepaint() && !root->isDmgFull());
	grect_t r = getRootArea();
	grect_t bounds = r;
	bool inheritedClip = hasPaintClip;
	if(inheritedClip && (!grect_insect(&bounds, &paintClip) ||
			bounds.w <= 0 || bounds.h <= 0))
		return;
	int ox = sp != NULL ? (sp->overflowX >= 0 ? sp->overflowX :
			(sp->overflowHidden >= 0 ? sp->overflowHidden : 0)) : 0;
	int oy = sp != NULL ? (sp->overflowY >= 0 ? sp->overflowY :
			(sp->overflowHidden >= 0 ? sp->overflowHidden : 0)) : 0;
	bool clipX = ox > 0;
	bool clipY = oy > 0;
	grect_t kidsBounds = bounds;
	if(inheritedClip || clipX || clipY) {
		int ix0 = inheritedClip ? paintClip.x : 0;
		int iy0 = inheritedClip ? paintClip.y : 0;
		int ix1 = inheritedClip ? paintClip.x + paintClip.w : g->w;
		int iy1 = inheritedClip ? paintClip.y + paintClip.h : g->h;
		int rx0 = r.x, ry0 = r.y, rx1 = r.x + r.w, ry1 = r.y + r.h;
		int kx0 = clipX ? (ix0 > rx0 ? ix0 : rx0) : ix0;
		int kx1 = clipX ? (ix1 < rx1 ? ix1 : rx1) : ix1;
		int ky0 = clipY ? (iy0 > ry0 ? iy0 : ry0) : iy0;
		int ky1 = clipY ? (iy1 < ry1 ? iy1 : ry1) : iy1;
		if(kx1 < kx0) kx1 = kx0;
		if(ky1 < ky0) ky1 = ky0;
		kidsBounds.x = kx0;
		kidsBounds.y = ky0;
		kidsBounds.w = kx1 - kx0;
		kidsBounds.h = ky1 - ky0;
	}
	bool clipKids = clipChildren || inheritedClip || clipX || clipY;
	grect_t clip = bounds;
	if(partial) {
		if(!root->hasDamage() || !grect_insect(&root->getDamage(), &clip))
			return;   /* outside the damage: stay dirty for a later frame */
	}

	if(dirty) {
		graph_set_clip(g, clip.x, clip.y, clip.w, clip.h);
		onRepaint(g, theme, r);
	}

	Widget* wd = children;
	while(wd != NULL) {
		repaintChild(g, theme, wd, r, clip, partial, kidsBounds, clipKids);
		wd = wd->next;
	}
	/* overlays paint above every regular child, in add order */
	wd = overlays;
	while(wd != NULL) {
		repaintChild(g, theme, wd, r, clip, partial, kidsBounds, clipKids);
		wd = wd->next;
	}
	dirty = false;
}

Widget* Container::getChild(uint32_t id) {
	Widget* wd = children;
	while(wd != NULL) {
		if(wd->id != 0 && wd->id == id)
			return wd;

		if(wd->isContainer()) {
			Widget* w = ((Container*)wd)->getChild(id);
			if(w != NULL)
				return w;
		}
		wd = wd->next;
	}
	wd = overlays;
	while(wd != NULL) {
		if(wd->id != 0 && wd->id == id)
			return wd;

		if(wd->isContainer()) {
			Widget* w = ((Container*)wd)->getChild(id);
			if(w != NULL)
				return w;
		}
		wd = wd->next;
	}
	return NULL;
}

Widget* Container::getChild(const string& name) {
	Widget* wd = children;
	while(wd != NULL) {
		if(wd->name == name)
			return wd;

		if(wd->isContainer()) {
			Widget* w = ((Container*)wd)->getChild(name);
			if(w != NULL)
				return w;
		}
		wd = wd->next;
	}
	wd = overlays;
	while(wd != NULL) {
		if(wd->name == name)
			return wd;

		if(wd->isContainer()) {
			Widget* w = ((Container*)wd)->getChild(name);
			if(w != NULL)
				return w;
		}
		wd = wd->next;
	}
	return NULL;
}

Container::Container() {
	beContainer = true;
	arranging = false;
	clipChildren = false;
	children = NULL;
	childrenEnd = NULL;
	overlays = NULL;
	overlaysEnd = NULL;
	type = HORIZONTAL;
	alpha = true;
	num = 0;
}

void  Container::setType(uint8_t type) {
	this->type = type;
	layout();
}

void Container::setAttr(const string& attr, json_var_t*value) {
	Widget::setAttr(attr, value);
	if(attr == "layout") {
		string str = json_var_get_str(value);
		if(str == "horizontal")
			setType(HORIZONTAL);
		else if(str == "verticle")
			setType(VERTICAL);
		else if(str == "fixed")
			setType(FIXED);
		else if(str == "overlap")
			setType(OVERLAP);
	}
}

void  Container::clear() {
	RootWidget* root = getRoot();
	Widget* wd = children;
	while(wd != NULL) {
		Widget* next = wd->next;
		if(root != NULL)
			root->release(wd);
		delete wd;
		wd = next;
	}
	children = NULL;
	childrenEnd = NULL;
	num = 0;
	/* overlays outlive their owners only if nobody unlinked them first
	   (a ComboBox destructor removes its own popup); drop the rest */
	wd = overlays;
	while(wd != NULL) {
		Widget* next = wd->next;
		if(root != NULL)
			root->release(wd);
		delete wd;
		wd = next;
	}
	overlays = NULL;
	overlaysEnd = NULL;
}

Container::~Container() {
	clear();
}
void Container::pointerStyles(xevent_t* ev) {
	if(!visible || !styledTree)
		return;
	pointerStyle(ev);
	for(Widget* w = children; w != NULL; w = w->next) {
		if(w->beContainer)
			static_cast<Container*>(w)->pointerStyles(ev);
		else if(w->binding != NULL)
			w->pointerStyle(ev);
	}
	for(Widget* w = overlays; w != NULL; w = w->next) {
		if(w->beContainer)
			static_cast<Container*>(w)->pointerStyles(ev);
		else if(w->binding != NULL)
			w->pointerStyle(ev);
	}
}

void Container::relayoutStyles() {
	if(!styledTree)
		return;
	layout();
	for(Widget* w = children; w != NULL; w = w->next)
		if(w->beContainer)
			static_cast<Container*>(w)->relayoutStyles();
}

static int stylePositive(int n) { return n < 0 ? 0 : n; }

static bool styleSpecified(int v) {
	return Style::isDimensionSpecified(v);
}

static int styleResolve(int v, int available, int rootW = 0, int rootH = 0) {
	if(v == Style::DimensionViewportW)
		return rootW > 0 ? rootW : available;
	if(v == Style::DimensionViewportH)
		return rootH > 0 ? rootH : available;
	if(v == Style::DimensionFit)
		return available;
	if(styleSpecified(v))
		return Style::resolveDimension(v, available);
	return 0;
}

static int styleResolveChild(Widget* child, int v, int available,
		int rootW, int rootH, bool widthAxis) {
	if(v == Style::DimensionFit) {
		if(child != NULL) {
			gsize_t sz = child->getPreferredSize();
			int d = widthAxis ? sz.w : sz.h;
			if(d >= 0)
				return d;
		}
		return 0;
	}
	return styleResolve(v, available, rootW, rootH);
}

static int styleLimit(int n, int minLimit, int maxLimit) {
	if(maxLimit >= 0 && n > maxLimit)
		n = maxLimit;
	if(n < minLimit)
		n = minLimit;
	return n < 0 ? 0 : n;
}

static int styleMarginValue(int v) { return v == -1 ? 0 : v; }
static int styleMarginNonAuto(int v) {
	return v == Style::MarginAuto ? 0 : styleMarginValue(v);
}

static int styleBorderSide(const Style* s, int side) {
	if(s == NULL)
		return 0;
	int v = side == 0 ? s->borderTopWidth :
		side == 1 ? s->borderRightWidth :
		side == 2 ? s->borderBottomWidth : s->borderLeftWidth;
	if(v < 0)
		v = s->borderWidth;
	return stylePositive(v);
}

static int styleRadiusCorner(const Style* s, int corner) {
	if(s == NULL)
		return 0;
	int v = corner == 0 ? s->radiusTL :
		corner == 1 ? s->radiusTR :
		corner == 2 ? s->radiusBR : s->radiusBL;
	if(v < 0)
		v = s->radius;
	return v < 0 ? 0 : v;
}

static int styleOffset(int v, int available) {
	if(v == -32768)
		return 0;
	if(v == Style::DimensionFull)
		return available;
	if(Style::isDimensionPercent(v))
		return (int)((long long)available * (-v - 100000) / 1000);
	return v;
}

static int gridTrackPos(int trackAvail, int index, int count, int gap) {
	if(count <= 0)
		return 0;
	return (int)((long long)trackAvail * index / count) + index * gap;
}


struct GridTrack {
	int kind;   /* 0 px, 1 fr, 2 auto, 3 percent */
	int value;
};

static void parseGridTrackToken(const char* tok, size_t len, std::vector<GridTrack>& out);

static void parseGridTrackList(const char* s, std::vector<GridTrack>& out) {
	if(s == NULL)
		return;
	/* split by '_' at paren depth 0 */
	const char* p = s;
	while(*p && (int)out.size() < 64) {
		while(*p == '_' || *p == ' ')
			p++;
		if(!*p)
			break;
		const char* start = p;
		int depth = 0;
		while(*p) {
			if(*p == '(') depth++;
			else if(*p == ')') { if(depth > 0) depth--; }
			else if((*p == '_' || *p == ' ') && depth == 0)
				break;
			p++;
		}
		size_t len = (size_t)(p - start);
		if(len > 0)
			parseGridTrackToken(start, len, out);
	}
}

static void parseGridTrackToken(const char* tok, size_t len, std::vector<GridTrack>& out) {
	char buf[96];
	if(len >= sizeof(buf)) len = sizeof(buf) - 1;
	memcpy(buf, tok, len);
	buf[len] = 0;
	/* repeat(n, tracks...) */
	if(strncmp(buf, "repeat(", 7) == 0 && buf[len - 1] == ')') {
		char inner[96];
		size_t n = len - 8;
		if(n >= sizeof(inner)) n = sizeof(inner) - 1;
		memcpy(inner, buf + 7, n);
		inner[n] = 0;
		char* comma = strchr(inner, ',');
		if(comma != NULL) {
			*comma = 0;
			int count = atoi(inner);
			if(count < 1) count = 1;
			if(count > 64) count = 64;
			std::vector<GridTrack> child;
			parseGridTrackList(comma + 1, child);
			for(int i = 0; i < count; ++i)
				for(size_t j = 0; j < child.size() && out.size() < 64; ++j)
					out.push_back(child[j]);
		}
		return;
	}
	/* minmax(a, b) -> use the max (second) when definite, otherwise min */
	if(strncmp(buf, "minmax(", 7) == 0 && buf[len - 1] == ')') {
		char inner[96];
		size_t n = len - 8;
		if(n >= sizeof(inner)) n = sizeof(inner) - 1;
		memcpy(inner, buf + 7, n);
		inner[n] = 0;
		char* comma = strchr(inner, ',');
		if(comma != NULL) {
			const char* second = comma + 1;
			while(*second == ' ') second++;
			parseGridTrackToken(second, strlen(second), out);
			if(!out.empty())
				return;
			parseGridTrackToken(inner, (size_t)(comma - inner), out);
			return;
		}
	}
	if(strcmp(buf, "auto") == 0 || strcmp(buf, "min-content") == 0 ||
			strcmp(buf, "max-content") == 0 || strcmp(buf, "min") == 0 ||
			strcmp(buf, "max") == 0) {
		GridTrack t = { 2, 0 };
		out.push_back(t);
		return;
	}
	char* end = NULL;
	long value = strtol(buf, &end, 10);
	if(end != buf) {
		if(strcmp(end, "fr") == 0) {
			GridTrack t = { 1, (int)(value > 0 ? value : 1) };
			out.push_back(t);
			return;
		}
		if(strcmp(end, "%") == 0) {
			GridTrack t = { 3, (int)(value > 0 ? value : 0) };
			out.push_back(t);
			return;
		}
		if(strcmp(end, "px") == 0 || *end == 0) {
			GridTrack t = { 0, (int)(value >= 0 ? value : 0) };
			out.push_back(t);
			return;
		}
	}
	{
		GridTrack t = { 2, 0 };
		out.push_back(t);
	}
}

static void resolveGridTracks(const std::vector<GridTrack>& tracks,
		const std::vector<int>& prefs, int available, int gap, std::vector<int>& sizes) {
	int n = (int)tracks.size();
	sizes.assign((size_t)n, 0);
	if(n <= 0)
		return;
	int gaps = (n - 1) * gap;
	int fixed = 0, frTotal = 0, autoTotal = 0;
	for(int i = 0; i < n; ++i) {
		const GridTrack& t = tracks[i];
		if(t.kind == 0) fixed += t.value;
		else if(t.kind == 3) fixed += available * t.value / 100;
		else if(t.kind == 2) {
			int pref = i < (int)prefs.size() ? prefs[i] : 0;
			fixed += pref;
			autoTotal += pref;
		}
		else if(t.kind == 1) frTotal += (t.value > 0 ? t.value : 1);
	}
	int remaining = available - fixed - gaps;
	if(remaining < 0) remaining = 0;
	(void)autoTotal;
	for(int i = 0; i < n; ++i) {
		const GridTrack& t = tracks[i];
		if(t.kind == 0) sizes[i] = t.value;
		else if(t.kind == 3) sizes[i] = available * t.value / 100;
		else if(t.kind == 2) sizes[i] = i < (int)prefs.size() ? prefs[i] : 0;
		else {
			int v = t.value > 0 ? t.value : 1;
			sizes[i] = frTotal > 0 ? remaining * v / frTotal : 0;
		}
	}
}

/* Tailwind layout engine.
 *
 * Supports:
 *  - flex row/col (+ reverse), wrap/wrap-reverse, grow/shrink/basis/flex-*,
 *    gap-x/gap-y, order, align/justify/self/content, auto margins, percentages
 *    and fractions (w-1/2, basis-1/3, top-1/2, ...)
 *  - grid-cols/grid-rows, col-span/row-span, col-start/row-start,
 *    align/justify-items, justify-self
 *  - absolute positioning with inset-* and top/right/bottom/left
 *
 * Intrinsic content sizing is not available in Widget++, so auto-sized items
 * fall back to zero (grow items) or their current area (fixed/absolute); this
 * preserves the original layoutStyled behavior for unstyled children.
 */
void Container::layoutStyled() {
	const Style* p = computedStyle();
	if(p != NULL && p->display == Style::DisplayNone)
		return;
	if(p != NULL && (p->display == Style::DisplayTableRow ||
			p->display == Style::DisplayTableRowGroup ||
			p->display == Style::DisplayTableHeaderGroup ||
			p->display == Style::DisplayTableFooterGroup)) {
		const Style* fs = father != NULL ? father->computedStyle() : NULL;
		if(fs != NULL && (fs->display == Style::DisplayTable ||
				fs->display == Style::DisplayInlineTable ||
				fs->display == Style::DisplayTableRowGroup ||
				fs->display == Style::DisplayTableHeaderGroup ||
				fs->display == Style::DisplayTableFooterGroup))
			return;
	}
	bool reverseMain = p != NULL && p->rowReverse > 0;
	bool isFlexDisplay = p != NULL && (p->display == Style::DisplayFlex ||
			p->display == Style::DisplayInlineFlex);
	bool row;
	if(p != NULL && p->row >= 0)
		row = p->row != 0;
	else if(p != NULL && (p->display == Style::DisplayBlock ||
			p->display == Style::DisplayInlineBlock || p->display == Style::DisplayInline))
		row = false;
	else if(isFlexDisplay)
		row = true;
	else
		row = type == HORIZONTAL;
	RootWidget* root = getRoot();
	grect_t rootArea = root != NULL ? root->getRootArea(false) : area;
	int rootW = rootArea.w > 0 ? rootArea.w : area.w;
	int rootH = rootArea.h > 0 ? rootArea.h : area.h;
	int bT = styleBorderSide(p, 0);
	int bR = styleBorderSide(p, 1);
	int bB = styleBorderSide(p, 2);
	int bL = styleBorderSide(p, 3);
	int padL = p != NULL ? stylePositive(p->paddingLeft) : 0;
	int padR = p != NULL ? stylePositive(p->paddingRight) : 0;
	int padT = p != NULL ? stylePositive(p->paddingTop) : 0;
	int padB = p != NULL ? stylePositive(p->paddingBottom) : 0;
	int left = bL + padL;
	int top = bT + padT;
	int w = stylePositive(area.w - left - bR - padR);
	int h = stylePositive(area.h - top - bB - padB);

	int specGapX = p != NULL ? (styleSpecified(p->gapX) ? p->gapX : (styleSpecified(p->gap) ? p->gap : -1)) : -1;
	int specGapY = p != NULL ? (styleSpecified(p->gapY) ? p->gapY : (styleSpecified(p->gap) ? p->gap : -1)) : -1;
	int gapX = styleSpecified(specGapX) ? stylePositive(styleResolve(specGapX, w, rootW, rootH)) : 0;
	int gapY = styleSpecified(specGapY) ? stylePositive(styleResolve(specGapY, h, rootW, rootH)) : 0;

	/* Absolute children are removed from normal flow and positioned against
	   this container's padding box (border inset, including padding). */
	auto layoutAbsolute = [&](Widget* child, const Style* s) {
		int cbX = bL;
		int cbY = bT;
		int cbW = stylePositive(area.w - bL - bR);
		int cbH = stylePositive(area.h - bT - bB);
		int mlRaw = styleMarginValue(s->marginLeft);
		int mrRaw = styleMarginValue(s->marginRight);
		int mtRaw = styleMarginValue(s->marginTop);
		int mbRaw = styleMarginValue(s->marginBottom);
		bool mlA = mlRaw == Style::MarginAuto, mrA = mrRaw == Style::MarginAuto;
		bool mtA = mtRaw == Style::MarginAuto, mbA = mbRaw == Style::MarginAuto;
		int ml = mlA ? 0 : mlRaw, mr = mrA ? 0 : mrRaw;
		int mt = mtA ? 0 : mtRaw, mb = mbA ? 0 : mbRaw;
		bool hasL = s->left != -32768, hasR = s->right != -32768;
		bool hasT = s->top != -32768, hasB = s->bottom != -32768;
		int l = hasL ? styleOffset(s->left, cbW) : 0;
		int r = hasR ? styleOffset(s->right, cbW) : 0;
		int t = hasT ? styleOffset(s->top, cbH) : 0;
		int b = hasB ? styleOffset(s->bottom, cbH) : 0;
		int aw = -1, ah = -1;
		if(styleSpecified(s->width))
			aw = styleResolveChild(child, s->width, cbW, rootW, rootH, true);
		else if(hasL && hasR) aw = cbW - l - r - ml - mr;
		else if(child->area.w > 0) aw = child->area.w;
		else aw = cbW - (hasL ? l : 0) - (hasR ? r : 0) - ml - mr;
		if(styleSpecified(s->height))
			ah = styleResolveChild(child, s->height, cbH, rootW, rootH, false);
		else if(hasT && hasB) ah = cbH - t - b - mt - mb;
		else if(child->area.h > 0) ah = child->area.h;
		else ah = cbH - (hasT ? t : 0) - (hasB ? b : 0) - mt - mb;
		int minW = styleSpecified(s->minWidth) ? styleResolveChild(child, s->minWidth, cbW, rootW, rootH, true) : 0;
		int maxW = styleSpecified(s->maxWidth) ? styleResolveChild(child, s->maxWidth, cbW, rootW, rootH, true) : -1;
		int minH = styleSpecified(s->minHeight) ? styleResolveChild(child, s->minHeight, cbH, rootW, rootH, false) : 0;
		int maxH = styleSpecified(s->maxHeight) ? styleResolveChild(child, s->maxHeight, cbH, rootW, rootH, false) : -1;
		aw = styleLimit(aw, minW, maxW);
		ah = styleLimit(ah, minH, maxH);
		int x;
		if(hasL && hasR) {
			int free = cbW - l - r - aw - ml - mr;
			int autoCnt = (mlA ? 1 : 0) + (mrA ? 1 : 0);
			int rml = ml, rmr = mr;
			if(autoCnt > 0 && free > 0) {
				int share = free / autoCnt;
				if(mlA) rml += share;
				if(mrA) rmr += share;
			}
			x = cbX + l + rml;
		}
		else if(hasL)
			x = cbX + l + ml;
		else if(hasR)
			x = cbX + cbW - r - mr - aw;
		else if(mlA && mrA)
			x = cbX + (cbW - aw) / 2;
		else if(mlA)
			x = cbX + cbW - mr - aw;
		else
			x = cbX + padL + ml;
		int y;
		if(hasT && hasB) {
			int free = cbH - t - b - ah - mt - mb;
			int autoCnt = (mtA ? 1 : 0) + (mbA ? 1 : 0);
			int rmt = mt, rmb = mb;
			if(autoCnt > 0 && free > 0) {
				int share = free / autoCnt;
				if(mtA) rmt += share;
				if(mbA) rmb += share;
			}
			y = cbY + t + rmt;
		}
		else if(hasT)
			y = cbY + t + mt;
		else if(hasB)
			y = cbY + cbH - b - mb - ah;
		else if(mtA && mbA)
			y = cbY + (cbH - ah) / 2;
		else if(mtA)
			y = cbY + cbH - mb - ah;
		else
			y = cbY + padT + mt;
		child->setArea(x, y, aw, ah);
	};

	for(Widget* ch = children; ch != NULL; ch = ch->next) {
		if(!ch->visible)
			continue;
		const Style* s = ch->computedStyle();
		if(s != NULL && s->absolute == 1)
			layoutAbsolute(ch, s);
	}

	auto applyArea = [&](Widget* child, const Style* s, int x, int y, int cw, int chh) {
		if(s != NULL && s->absolute == 0) {
			if(s->left != -32768)
				x += styleOffset(s->left, w);
			else if(s->right != -32768)
				x -= styleOffset(s->right, w);
			if(s->top != -32768)
				y += styleOffset(s->top, h);
			else if(s->bottom != -32768)
				y -= styleOffset(s->bottom, h);
		}
		child->setArea(x, y, cw, chh);
	};


	/* Table layout */
	if(p != NULL && (p->display == Style::DisplayTable ||
			p->display == Style::DisplayInlineTable)) {
		struct TCell {
			Widget* cell;
			const Style* s;
			int col;
		};
		struct TRow {
			Widget* row;
			Widget* group;
			std::vector<TCell> cells;
		};
		std::vector<TRow> rows;
		std::vector<Widget*> captions;
		auto childList = [](Widget* w) -> Container* {
			return (w != NULL && w->isContainer()) ? (Container*)w : NULL;
		};
		auto collectCells = [&](Widget* rowW, std::vector<TCell>& cells) {
			Container* rc = childList(rowW);
			if(rc == NULL)
				return;
			int col = 0;
			for(Widget* c = rc->children; c != NULL; c = c->next) {
				if(!c->visible)
					continue;
				const Style* cs = c->computedStyle();
				if(cs != NULL && cs->display == Style::DisplayNone)
					continue;
				if(cs != NULL && cs->absolute == 1)
					continue;
				TCell tc;
				tc.cell = c;
				tc.s = cs;
				tc.col = col++;
				cells.push_back(tc);
			}
		};
		for(Widget* ch = children; ch != NULL; ch = ch->next) {
			if(!ch->visible)
				continue;
			const Style* cs = ch->computedStyle();
			if(cs != NULL && cs->display == Style::DisplayNone)
				continue;
			if(cs != NULL && cs->absolute == 1)
				continue;
			if(cs != NULL && cs->display == Style::DisplayTableCaption) {
				captions.push_back(ch);
				continue;
			}
			if(cs != NULL && (cs->display == Style::DisplayTableRowGroup ||
					cs->display == Style::DisplayTableHeaderGroup ||
					cs->display == Style::DisplayTableFooterGroup)) {
				Container* gc = childList(ch);
				if(gc == NULL)
					continue;
				for(Widget* r = gc->children; r != NULL; r = r->next) {
					if(!r->visible)
						continue;
					const Style* rs = r->computedStyle();
					if(rs != NULL && (rs->display == Style::DisplayNone || rs->absolute == 1))
						continue;
					TRow tr;
					tr.row = r;
					tr.group = ch;
					collectCells(r, tr.cells);
					rows.push_back(tr);
				}
				continue;
			}
			if(cs != NULL && cs->display == Style::DisplayTableRow) {
				TRow tr;
				tr.row = ch;
				tr.group = NULL;
				collectCells(ch, tr.cells);
				rows.push_back(tr);
				continue;
			}
			/* Treat any other direct child as a single-cell row. */
			TRow tr;
			tr.row = NULL;
			tr.group = NULL;
			TCell tc;
			tc.cell = ch;
			tc.s = cs;
			tc.col = 0;
			tr.cells.push_back(tc);
			rows.push_back(tr);
		}
		int cols = 0;
		for(size_t i = 0; i < rows.size(); ++i)
			if((int)rows[i].cells.size() > cols)
				cols = (int)rows[i].cells.size();
		int sx = p->borderSpacingX >= 0 ? p->borderSpacingX : 0;
		int sy = p->borderSpacingY >= 0 ? p->borderSpacingY : 0;
		if(p->borderCollapse == 1) { sx = 0; sy = 0; }
		if(sx != 0) sx = stylePositive(styleResolve(sx, w, rootW, rootH));
		if(sy != 0) sy = stylePositive(styleResolve(sy, h, rootW, rootH));
		int capH = 0;
		std::vector<int> capHeights;
		for(size_t i = 0; i < captions.size(); ++i) {
			gsize_t ps = captions[i]->getPreferredSize();
			int chh = ps.h > 0 ? ps.h : 18;
			capHeights.push_back(chh);
			capH += chh;
		}
		int tableAvailH = stylePositive(h - capH);
		int bodyY = top;
		int capY = p->captionSide == 1 ? top + tableAvailH : top;
		if(p->captionSide != 1)
			bodyY = top + capH;
		if(!captions.empty()) {
			int cy = capY;
			int idx = 0;
			for(Widget* ch = children; ch != NULL; ch = ch->next) {
				if(!ch->visible)
					continue;
				const Style* cs = ch->computedStyle();
				if(cs == NULL || cs->display != Style::DisplayTableCaption)
					continue;
				int chh = idx < (int)capHeights.size() ? capHeights[idx++] : 18;
				ch->setArea(left, cy, w, chh);
				cy += chh;
			}
		}
		if(rows.empty() || cols <= 0)
			return;
		/* Preferred column widths and row heights. */
		std::vector<int> colPref((size_t)cols, 0);
		std::vector<int> rowPref(rows.size(), 0);
		for(size_t ri = 0; ri < rows.size(); ++ri) {
			for(size_t ci = 0; ci < rows[ri].cells.size(); ++ci) {
				const TCell& tc = rows[ri].cells[ci];
				if(tc.col >= cols)
					continue;
				gsize_t ps = tc.cell->getPreferredSize();
				if(ps.w > colPref[tc.col]) colPref[tc.col] = ps.w;
				if(ps.h > rowPref[ri]) rowPref[ri] = ps.h;
			}
		}
		int prefWSum = 0;
		for(int c = 0; c < cols; ++c)
			prefWSum += colPref[c];
		bool fixedLayout = p->tableLayout == 1;
		std::vector<int> colSizes((size_t)cols, 0);
		int availForCols = stylePositive(w - (cols - 1) * sx);
		if(fixedLayout || prefWSum <= 0) {
			int eq = availForCols / cols;
			for(int c = 0; c < cols; ++c)
				colSizes[c] = eq;
		}
		else {
			int used = 0;
			for(int c = 0; c < cols - 1; ++c) {
				colSizes[c] = (int)((long long)availForCols * colPref[c] / prefWSum);
				used += colSizes[c];
			}
			colSizes[cols - 1] = stylePositive(availForCols - used);
		}
		std::vector<int> rowSizes(rows.size(), 0);
		int totalPrefH = 0;
		for(size_t r = 0; r < rows.size(); ++r)
			totalPrefH += rowPref[r];
		int gapsY = ((int)rows.size() - 1) * sy;
		int availForRows = stylePositive(tableAvailH - gapsY);
		if(totalPrefH <= 0) {
			int eq = availForRows / (int)rows.size();
			for(size_t r = 0; r < rows.size(); ++r)
				rowSizes[r] = eq;
		}
		else {
			for(size_t r = 0; r < rows.size(); ++r)
				rowSizes[r] = rowPref[r];
			if(totalPrefH > availForRows && availForRows > 0) {
				int used = 0;
				for(size_t r = 0; r + 1 < rows.size(); ++r) {
					rowSizes[r] = rowSizes[r] * availForRows / totalPrefH;
					used += rowSizes[r];
				}
				if(!rows.empty())
					rowSizes[rows.size() - 1] = stylePositive(availForRows - used);
			}
		}
		/* Position rows and cells. Grouped rows use local coordinates
		   inside their row-group container. */
		int y = bodyY;
		size_t idx = 0;
		while(idx < rows.size()) {
			Widget* group = rows[idx].group;
			if(group == NULL) {
				TRow& tr = rows[idx];
				if(tr.row != NULL) {
					tr.row->setArea(left, y, w, rowSizes[idx]);
					for(size_t ci = 0; ci < tr.cells.size(); ++ci) {
						TCell& tc = tr.cells[ci];
						if(tc.col >= cols)
							continue;
						int xpos = 0;
						for(int cc = 0; cc < tc.col; ++cc)
							xpos += colSizes[cc] + sx;
						tc.cell->setArea(xpos, 0, colSizes[tc.col], rowSizes[idx]);
					}
				}
				else if(!tr.cells.empty()) {
					TCell& tc = tr.cells[0];
					if(tc.col < cols)
						tc.cell->setArea(left, y, colSizes[tc.col], rowSizes[idx]);
				}
				y += rowSizes[idx] + sy;
				idx++;
				continue;
			}
			size_t j = idx;
			int groupH = 0;
			while(j < rows.size() && rows[j].group == group) {
				if(j > idx) groupH += sy;
				groupH += rowSizes[j];
				j++;
			}
			group->setArea(left, y, w, groupH);
			int gy = 0;
			for(size_t k = idx; k < j; ++k) {
				TRow& tr = rows[k];
				if(tr.row != NULL) {
					tr.row->setArea(0, gy, w, rowSizes[k]);
					for(size_t ci = 0; ci < tr.cells.size(); ++ci) {
						TCell& tc = tr.cells[ci];
						if(tc.col >= cols)
							continue;
						int xpos = 0;
						for(int cc = 0; cc < tc.col; ++cc)
							xpos += colSizes[cc] + sx;
						tc.cell->setArea(xpos, 0, colSizes[tc.col], rowSizes[k]);
					}
				}
				else if(!tr.cells.empty()) {
					TCell& tc = tr.cells[0];
					if(tc.col < cols)
						tc.cell->setArea(0, gy, colSizes[tc.col], rowSizes[k]);
				}
				gy += rowSizes[k] + sy;
			}
			y += groupH + sy;
			idx = j;
		}
		return;
	}

	/* Grid layout */
	bool isGridDisplay = p != NULL && (p->display == Style::DisplayGrid ||
			p->display == Style::DisplayInlineGrid);
	if(p != NULL && (p->columns > 0 || p->gridColsId > 0 || isGridDisplay) && num > 0) {
		std::vector<GridTrack> colTracks;
		if(p->gridColsId > 0) {
			const char* tmpl = Style::gridTemplateString(p->gridColsId);
			if(tmpl != NULL)
				parseGridTrackList(tmpl, colTracks);
		}
		if(colTracks.empty()) {
			int n = p->columns > 0 ? p->columns : 1;
			for(int i = 0; i < n; ++i)
				colTracks.push_back(GridTrack{ 1, 1 });
		}
		int explicitCols = (int)colTracks.size();
		std::vector<GridTrack> rowTracks;
		if(p->gridRowsId > 0) {
			const char* tmpl = Style::gridTemplateString(p->gridRowsId);
			if(tmpl != NULL)
				parseGridTrackList(tmpl, rowTracks);
		}
		if(rowTracks.empty() && p->gridRows > 0) {
			for(int i = 0; i < p->gridRows; ++i)
				rowTracks.push_back(GridTrack{ 1, 1 });
		}
		int explicitRows = (int)rowTracks.size();
		int autoFlow = p->gridAutoFlow > 0 ? p->gridAutoFlow : 0;
		bool flowCol = (autoFlow == 1 || autoFlow == 3);
		bool dense = (autoFlow == 2 || autoFlow == 3);
		int maxCols = flowCol ? 64 : explicitCols;

		struct GridItem {
			Widget* w;
			const Style* s;
			int order;
			int col, row, colSpan, rowSpan;
			bool explicitCol, explicitRow;
		};
		std::vector<GridItem> items;
		for(Widget* ch = children; ch != NULL; ch = ch->next) {
			if(!ch->visible)
				continue;
			const Style* s = ch->computedStyle();
			if(s != NULL && s->absolute == 1)
				continue;
			if(s != NULL && s->display == Style::DisplayNone)
				continue;
			GridItem it;
			it.w = ch;
			it.s = s;
			it.order = (s != NULL && s->order != -1) ? s->order : 0;
			it.col = 0;
			it.row = 0;
			it.colSpan = 1;
			it.rowSpan = 1;
			it.explicitCol = false;
			it.explicitRow = false;
			if(s != NULL) {
				if(s->colSpan == -2) it.colSpan = explicitCols;
				else if(s->colSpan > 0) it.colSpan = s->colSpan;
				if(it.colSpan > explicitCols && !flowCol) it.colSpan = explicitCols;
				if(it.colSpan < 1) it.colSpan = 1;
				if(s->colStart > 0 && s->colEnd > 0) {
					int sp = s->colEnd - s->colStart;
					if(sp > 0) it.colSpan = sp;
				}
				if(s->rowSpan == -2) {
					it.rowSpan = p->gridRows > 0 ? p->gridRows :
						(explicitRows > 0 ? explicitRows : 1);
				}
				else if(s->rowSpan > 0) {
					it.rowSpan = s->rowSpan;
				}
				if(s->rowStart > 0 && s->rowEnd > 0) {
					int sp = s->rowEnd - s->rowStart;
					if(sp > 0) it.rowSpan = sp;
				}
				if(it.rowSpan < 1) it.rowSpan = 1;
			}
			items.push_back(it);
		}
		if(items.empty())
			return;
		for(size_t i = 1; i < items.size(); ++i) {
			GridItem key = items[i];
			size_t j = i;
			while(j > 0 && items[j - 1].order > key.order) {
				items[j] = items[j - 1];
				--j;
			}
			items[j] = key;
		}
		int rowsLimit = explicitRows > 0 ? explicitRows : (p->gridRows > 0 ? p->gridRows : (flowCol ? 1 : 100000));
		std::vector<unsigned char> occ;
		auto used = [&](int r, int c) -> bool {
			if(c < 0 || c >= maxCols || r < 0)
				return false;
			int idx = r * maxCols + c;
			return idx >= 0 && idx < (int)occ.size() && occ[idx] != 0;
		};
		auto ensureRow = [&](int r) {
			int need = (r + 1) * maxCols;
			if((int)occ.size() < need)
				occ.resize(need, 0);
		};
		auto freeRect = [&](int r, int c, int rs, int cs) -> bool {
			if(r < 0 || c < 0 || c + cs > maxCols)
				return false;
			for(int rr = r; rr < r + rs; ++rr)
				for(int cc = c; cc < c + cs; ++cc)
					if(used(rr, cc))
						return false;
			return true;
		};
		auto markRect = [&](int r, int c, int rs, int cs) {
			ensureRow(r + rs - 1);
			for(int rr = r; rr < r + rs; ++rr)
				for(int cc = c; cc < c + cs; ++cc)
					occ[rr * maxCols + cc] = 1;
		};
		int curRow = 0, curCol = 0;
		int rowsUsed = 0;
		for(size_t i = 0; i < items.size(); ++i) {
			GridItem& it = items[i];
			int c0 = -1, r0 = -1;
			if(it.s != NULL) {
				if(it.s->colStart > 0)
					c0 = it.s->colStart - 1;
				else if(it.s->colEnd > 0) {
					int endExclusive = it.s->colEnd - 1;
					c0 = endExclusive - it.colSpan;
					if(c0 < 0) c0 = 0;
				}
				if(it.s->rowStart > 0)
					r0 = it.s->rowStart - 1;
				else if(it.s->rowEnd > 0) {
					int endExclusive = it.s->rowEnd - 1;
					r0 = endExclusive - it.rowSpan;
					if(r0 < 0) r0 = 0;
				}
			}
			if(c0 >= 0 && c0 + it.colSpan > maxCols)
				c0 = maxCols - it.colSpan;
			if(c0 < 0)
				c0 = -1;
			if(r0 >= 0 && !flowCol && r0 + it.rowSpan > rowsLimit)
				rowsLimit = r0 + it.rowSpan;
			int r = -1, c = -1;
			if(r0 >= 0 && c0 >= 0) {
				r = r0;
				c = c0;
				if(!freeRect(r, c, it.rowSpan, it.colSpan)) {
					for(r = r0; r < 100000 && !freeRect(r, c, it.rowSpan, it.colSpan); ++r) {}
				}
			}
			else if(c0 >= 0) {
				int rEnd = flowCol ? rowsLimit : 100000;
				for(r = 0; r < rEnd; ++r) {
					if(freeRect(r, c0, it.rowSpan, it.colSpan)) {
						c = c0;
						break;
					}
				}
				if(r >= rEnd) r = -1;
			}
			else if(r0 >= 0) {
				r = r0;
				bool found = false;
				for(c = 0; c + it.colSpan <= maxCols; ++c) {
					if(freeRect(r, c, it.rowSpan, it.colSpan)) {
						found = true;
						break;
					}
				}
				if(!found) {
					for(r = r0 + 1; r < 100000 && !found; ++r) {
						for(c = 0; c + it.colSpan <= maxCols; ++c) {
							if(freeRect(r, c, it.rowSpan, it.colSpan)) {
								found = true;
								break;
							}
						}
						if(found)
							break;
					}
				}
			}
			else if(flowCol) {
				/* Column flow: fill down the current column, then move right. */
				bool found = false;
				int startC = dense ? 0 : curCol;
				int startR = dense ? 0 : curRow;
				for(c = startC; c + it.colSpan <= maxCols && !found; ++c) {
					int rStart = (c == startC && !dense) ? startR : 0;
					for(r = rStart; r + it.rowSpan <= rowsLimit; ++r) {
						if(freeRect(r, c, it.rowSpan, it.colSpan)) {
							found = true;
							break;
						}
					}
					if(!found && rStart > 0) {
						for(r = 0; r + it.rowSpan <= rStart; ++r) {
							if(freeRect(r, c, it.rowSpan, it.colSpan)) {
								found = true;
								break;
							}
						}
					}
					if(found)
						break;
				}
				if(!found) {
					/* grow implicit columns */
					for(c = maxCols; c < 64 && !found; ++c) {
						if(c + it.colSpan > 64) break;
						for(r = 0; r + it.rowSpan <= rowsLimit; ++r) {
							if(freeRect(r, c, it.rowSpan, it.colSpan)) {
								found = true;
								break;
							}
						}
					}
					if(c + it.colSpan > 64) { c = 0; r = 0; }
				}
			}
			else {
				bool found = false;
				int startR = dense ? 0 : curRow;
				int startC = dense ? 0 : curCol;
				for(r = startR; r < 100000 && !found; ++r) {
					int sc = (r == startR) ? startC : 0;
					for(c = sc; c + it.colSpan <= maxCols; ++c) {
						if(freeRect(r, c, it.rowSpan, it.colSpan)) {
							found = true;
							break;
						}
					}
					if(found)
						break;
				}
			}
			if(r < 0) r = 0;
			if(c < 0) c = 0;
			it.row = r;
			it.col = c;
			it.explicitCol = c0 >= 0;
			it.explicitRow = r0 >= 0;
			markRect(r, c, it.rowSpan, it.colSpan);
			if(flowCol) {
				/* Column flow advances down the current column first. */
				curCol = c;
				curRow = r + it.rowSpan;
				if(curRow >= rowsLimit) {
					curRow = 0;
					curCol = c + it.colSpan;
				}
			}
			else {
				curRow = r;
				curCol = c + it.colSpan;
				if(curCol >= explicitCols) {
					curRow++;
					curCol = 0;
				}
			}
			if(r + it.rowSpan > rowsUsed)
				rowsUsed = r + it.rowSpan;
		}
		int colsUsed = explicitCols;
		for(size_t i = 0; i < items.size(); ++i)
			if(items[i].col + items[i].colSpan > colsUsed)
				colsUsed = items[i].col + items[i].colSpan;
		int cols = flowCol ? colsUsed : explicitCols;
		int rows = explicitRows > 0 ? (explicitRows > rowsUsed ? explicitRows : rowsUsed) : rowsUsed;
		if(rows < 1) rows = 1;
		/* Complete implicit tracks. */
		for(int c = (int)colTracks.size(); c < cols; ++c) {
			GridTrack t = { 1, 1 };
			if(p->autoColsKind == 0) { t.kind = 0; t.value = p->autoColsValue; }
			else if(p->autoColsKind == 1) { t.kind = 1; t.value = p->autoColsValue > 0 ? p->autoColsValue : 1; }
			colTracks.push_back(t);
		}
		for(int r = (int)rowTracks.size(); r < rows; ++r) {
			GridTrack t = { 1, 1 };
			if(p->autoRowsKind == 0) { t.kind = 0; t.value = p->autoRowsValue; }
			else if(p->autoRowsKind == 1) { t.kind = 1; t.value = p->autoRowsValue > 0 ? p->autoRowsValue : 1; }
			rowTracks.push_back(t);
		}
		/* Preferred sizes for auto tracks. */
		std::vector<int> colPref((size_t)cols, 0);
		std::vector<int> rowPref((size_t)rows, 0);
		for(size_t i = 0; i < items.size(); ++i) {
			const GridItem& it = items[i];
			gsize_t ps = it.w->getPreferredSize();
			if(it.col < cols) {
				int span = it.colSpan > 0 ? it.colSpan : 1;
				int per = ps.w / span;
				for(int k = 0; k < span && it.col + k < cols; ++k)
					if(per > colPref[it.col + k]) colPref[it.col + k] = per;
				if(span == 1 && ps.w > colPref[it.col]) colPref[it.col] = ps.w;
			}
			for(int k = 0; k < it.rowSpan && it.row + k < rows; ++k)
				if(ps.h > rowPref[it.row + k]) rowPref[it.row + k] = ps.h;
		}
		std::vector<int> colSizes, rowSizes;
		resolveGridTracks(colTracks, colPref, w, gapX, colSizes);
		resolveGridTracks(rowTracks, rowPref, h, gapY, rowSizes);
		std::vector<int> colPos((size_t)cols + 1, left);
		for(int c = 0; c < cols; ++c)
			colPos[c + 1] = colPos[c] + colSizes[c] + gapX;
		std::vector<int> rowPos((size_t)rows + 1, top);
		for(int r = 0; r < rows; ++r)
			rowPos[r + 1] = rowPos[r] + rowSizes[r] + gapY;
		int justifyItems = p->justifyItems;
		int alignItems = p->align;
		for(size_t i = 0; i < items.size(); ++i) {
			const GridItem& it = items[i];
			const Style* s = it.s;
			int x0 = colPos[it.col];
			int x1 = colPos[(it.col + it.colSpan < cols ? it.col + it.colSpan : cols)] - gapX;
			int y0 = rowPos[it.row];
			int y1 = rowPos[(it.row + it.rowSpan < rows ? it.row + it.rowSpan : rows)] - gapY;
			int cw = stylePositive(x1 - x0);
			int chh = stylePositive(y1 - y0);
			int mlRaw = s ? styleMarginValue(s->marginLeft) : 0;
			int mrRaw = s ? styleMarginValue(s->marginRight) : 0;
			int mtRaw = s ? styleMarginValue(s->marginTop) : 0;
			int mbRaw = s ? styleMarginValue(s->marginBottom) : 0;
			if(i > 0 && p->spaceX != -1) {
				if(p->spaceXReverse > 0) { if(mrRaw != Style::MarginAuto) mrRaw += p->spaceX; }
				else { if(mlRaw != Style::MarginAuto) mlRaw += p->spaceX; }
			}
			if(i > 0 && p->spaceY != -1) {
				if(p->spaceYReverse > 0) { if(mbRaw != Style::MarginAuto) mbRaw += p->spaceY; }
				else { if(mtRaw != Style::MarginAuto) mtRaw += p->spaceY; }
			}
			bool mlA = mlRaw == Style::MarginAuto, mrA = mrRaw == Style::MarginAuto;
			bool mtA = mtRaw == Style::MarginAuto, mbA = mbRaw == Style::MarginAuto;
			int ml = mlA ? 0 : mlRaw, mr = mrA ? 0 : mrRaw;
			int mt = mtA ? 0 : mtRaw, mb = mbA ? 0 : mbRaw;
			int cellW = stylePositive(cw - ml - mr);
			int cellH = stylePositive(chh - mt - mb);
			int iw;
			if(s != NULL && styleSpecified(s->width))
				iw = styleResolveChild(it.w, s->width, cellW, rootW, rootH, true);
			else if(cellW > 0)
				iw = cellW;
			else
				iw = 0;
			int ih;
			if(s != NULL && styleSpecified(s->height))
				ih = styleResolveChild(it.w, s->height, cellH, rootW, rootH, false);
			else
				ih = cellH;
			int minW = (s != NULL && styleSpecified(s->minWidth)) ? styleResolveChild(it.w, s->minWidth, cellW, rootW, rootH, true) : 0;
			int maxW = (s != NULL && styleSpecified(s->maxWidth)) ? styleResolveChild(it.w, s->maxWidth, cellW, rootW, rootH, true) : -1;
			int minH = (s != NULL && styleSpecified(s->minHeight)) ? styleResolveChild(it.w, s->minHeight, cellH, rootW, rootH, false) : 0;
			int maxH = (s != NULL && styleSpecified(s->maxHeight)) ? styleResolveChild(it.w, s->maxHeight, cellH, rootW, rootH, false) : -1;
			iw = styleLimit(iw, minW, maxW);
			ih = styleLimit(ih, minH, maxH);
			int ji = (s != NULL && s->justifySelf >= 0) ? s->justifySelf : justifyItems;
			int ai = (s != NULL && s->alignSelf >= 0) ? s->alignSelf : alignItems;
			int freeW = cw - ml - mr - iw;
			int autoW = (mlA ? 1 : 0) + (mrA ? 1 : 0);
			int ix = x0 + ml;
			if(autoW > 0) {
				if(freeW > 0) {
					int share = freeW / autoW;
					if(mlA) ix += share;
				}
			}
			else if(ji == Style::Center)
				ix += freeW / 2;
			else if(ji == Style::End)
				ix += freeW;
			int freeH = chh - mt - mb - ih;
			int autoH = (mtA ? 1 : 0) + (mbA ? 1 : 0);
			int iy = y0 + mt;
			if(autoH > 0) {
				if(freeH > 0) {
					int share = freeH / autoH;
					if(mtA) iy += share;
				}
			}
			else if(ai == Style::Center)
				iy += freeH / 2;
			else if(ai == Style::End)
				iy += freeH;
			applyArea(it.w, s, ix, iy, iw, ih);
		}
		return;
	}

	/* Flex layout (also handles legacy unstyled vertical/horizontal by using
	   the container type as the default direction). */
	int mainAvail = row ? w : h;
	int crossAvail = row ? h : w;
	struct Item {
		Widget* w;
		const Style* s;
		int order;
		int ml, mr, mt, mb;         // raw physical margins (auto/negative)
		int mBefore, mAfter;        // raw logical main margins
		int rBefore, rAfter;        // resolved main margins (auto expanded)
		int cBefore, cAfter;        // raw logical cross margins
		int baseMain, main, mainStart;
		int cross;
		int minMainLimit, maxMainLimit;
		int minCrossLimit, maxCrossLimit;
		int grow, shrink;
		int alignSelf;
	};
	std::vector<Item> items;
	for(Widget* ch = children; ch != NULL; ch = ch->next) {
		if(!ch->visible)
			continue;
		const Style* s = ch->computedStyle();
		if(s != NULL && s->absolute == 1)
			continue;
		if(s != NULL && s->display == Style::DisplayNone)
			continue;
		Item it = {};
		it.w = ch;
		it.s = s;
		it.order = (s != NULL && s->order != -1) ? s->order : 0;
		it.mainStart = 0;
		it.cross = -1;
		it.alignSelf = s != NULL ? s->alignSelf : -1;
		it.ml = s ? styleMarginValue(s->marginLeft) : 0;
		it.mr = s ? styleMarginValue(s->marginRight) : 0;
		it.mt = s ? styleMarginValue(s->marginTop) : 0;
		it.mb = s ? styleMarginValue(s->marginBottom) : 0;
		int mainV = s ? (row ? s->width : s->height) : -1;
		int crossV = s ? (row ? s->height : s->width) : -1;
		int minMainV = s ? (row ? s->minWidth : s->minHeight) : -1;
		int maxMainV = s ? (row ? s->maxWidth : s->maxHeight) : -1;
		int minCrossV = s ? (row ? s->minHeight : s->minWidth) : -1;
		int maxCrossV = s ? (row ? s->maxHeight : s->maxWidth) : -1;
		it.minMainLimit = styleSpecified(minMainV) ? styleResolveChild(ch, minMainV, mainAvail, rootW, rootH, row) : 0;
		it.maxMainLimit = styleSpecified(maxMainV) ? styleResolveChild(ch, maxMainV, mainAvail, rootW, rootH, row) : -1;
		if(it.maxMainLimit >= 0 && it.minMainLimit > it.maxMainLimit)
			it.minMainLimit = it.maxMainLimit;
		it.minCrossLimit = styleSpecified(minCrossV) ? styleResolveChild(ch, minCrossV, crossAvail, rootW, rootH, !row) : 0;
		it.maxCrossLimit = styleSpecified(maxCrossV) ? styleResolveChild(ch, maxCrossV, crossAvail, rootW, rootH, !row) : -1;
		if(it.maxCrossLimit >= 0 && it.minCrossLimit > it.maxCrossLimit)
			it.minCrossLimit = it.maxCrossLimit;
		bool hasBasis = s != NULL && styleSpecified(s->flexBasis);
		bool hasMain = styleSpecified(mainV);
		bool autoMain = !hasBasis && !hasMain;
		bool fixedMain = false;
		it.baseMain = 0;
		if(hasBasis)
			it.baseMain = styleResolveChild(ch, s->flexBasis, mainAvail, rootW, rootH, row);
		else if(hasMain)
			it.baseMain = styleResolveChild(ch, mainV, mainAvail, rootW, rootH, row);
		else if(ch->fixed) {
			it.baseMain = row ? ch->area.w : ch->area.h;
			fixedMain = true;
		}
		it.baseMain = styleLimit(it.baseMain, it.minMainLimit, it.maxMainLimit);
		int flexVal = s != NULL ? s->flex : -1;
		if(s != NULL && s->flexGrow >= 0)
			it.grow = s->flexGrow;
		else if(flexVal >= 0)
			it.grow = flexVal;
		else if(autoMain && !fixedMain)
			it.grow = 1;
		else
			it.grow = 0;
		if(s != NULL && s->flexShrink >= 0)
			it.shrink = s->flexShrink;
		else if(flexVal == 0 && s != NULL && s->flexGrow < 0)
			it.shrink = 0;
		else
			it.shrink = 1;
		if(styleSpecified(crossV))
			it.cross = styleResolveChild(ch, crossV, crossAvail, rootW, rootH, !row);
		else
			it.cross = -1;
		items.push_back(it);
	}
	if(items.empty())
		return;
	for(size_t i = 1; i < items.size(); ++i) {
		Item key = items[i];
		size_t j = i;
		while(j > 0 && items[j - 1].order > key.order) {
			items[j] = items[j - 1];
			--j;
		}
		items[j] = key;
	}
	/* space-x/y-* adds margin to every following sibling; apply before
	   mapping physical margins onto logical axes. */
	for(size_t i = 0; i < items.size(); ++i) {
		Item& it = items[i];
		if(i > 0 && p != NULL) {
			if(p->spaceX != -1) {
				if(p->spaceXReverse > 0) {
					if(it.mr != Style::MarginAuto) it.mr += p->spaceX;
				}
				else if(it.ml != Style::MarginAuto) it.ml += p->spaceX;
			}
			if(p->spaceY != -1) {
				if(p->spaceYReverse > 0) {
					if(it.mb != Style::MarginAuto) it.mb += p->spaceY;
				}
				else if(it.mt != Style::MarginAuto) it.mt += p->spaceY;
			}
		}
		if(row) {
			if(reverseMain) { it.mBefore = it.mr; it.mAfter = it.ml; }
			else { it.mBefore = it.ml; it.mAfter = it.mr; }
			it.cBefore = it.mt;
			it.cAfter = it.mb;
		}
		else {
			if(reverseMain) { it.mBefore = it.mb; it.mAfter = it.mt; }
			else { it.mBefore = it.mt; it.mAfter = it.mb; }
			it.cBefore = it.ml;
			it.cAfter = it.mr;
		}
		it.rBefore = styleMarginNonAuto(it.mBefore);
		it.rAfter = styleMarginNonAuto(it.mAfter);
	}
	int gapMain = row ? gapX : gapY;
	int gapCross = row ? gapY : gapX;
	bool wrap = p != NULL && p->wrap > 0;
	bool wrapReverse = p != NULL && p->wrap == 2;
	int justify = p != NULL ? p->justify : -1;

	/* Wrap into lines using the hypothetical base main size. */
	std::vector<int> lineStart;
	std::vector<int> lineCount;
	{
		int i = 0;
		int count = (int)items.size();
		while(i < count) {
			int start = i;
			int used = 0;
			int inLine = 0;
			while(i < count) {
				int outer = styleMarginNonAuto(items[i].mBefore) + items[i].baseMain +
					styleMarginNonAuto(items[i].mAfter);
				int add = outer + (inLine > 0 ? gapMain : 0);
				if(wrap && inLine > 0 && used + add > mainAvail)
					break;
				used += add;
				inLine++;
				i++;
			}
			if(inLine == 0) {
				inLine = 1;
				i++;
			}
			lineStart.push_back(start);
			lineCount.push_back(inLine);
		}
	}
	int lineTotal = (int)lineStart.size();
	std::vector<int> lineCross(lineTotal, 0);
	std::vector<int> lineOffset(lineTotal, 0);

	/* Per-line flex resolution, main positions and line cross sizing. */
	for(int li = 0; li < lineTotal; ++li) {
		int start = lineStart[li];
		int count = lineCount[li];
		int end = start + count;
		long long usedBase = 0;
		for(int j = start; j < end; ++j) {
			Item& it = items[j];
			it.main = it.baseMain;
			usedBase += styleMarginNonAuto(it.mBefore) + it.baseMain +
				styleMarginNonAuto(it.mAfter);
		}
		if(count > 1)
			usedBase += (long long)(count - 1) * gapMain;
		int free = mainAvail - (int)usedBase;
		if(free > 0) {
			int remaining = free;
			for(int iter = 0; iter < 32 && remaining > 0; ++iter) {
				long long totalGrow = 0;
				for(int j = start; j < end; ++j) {
					Item& it = items[j];
					if(it.grow > 0 && (it.maxMainLimit < 0 || it.main < it.maxMainLimit))
						totalGrow += it.grow;
				}
				if(totalGrow <= 0)
					break;
				int given = 0;
				for(int j = start; j < end; ++j) {
					Item& it = items[j];
					if(it.grow <= 0 || (it.maxMainLimit >= 0 && it.main >= it.maxMainLimit))
						continue;
					int delta = (int)((long long)remaining * it.grow / totalGrow);
					if(delta <= 0)
						continue;
					if(it.maxMainLimit >= 0 && it.main + delta > it.maxMainLimit)
						delta = it.maxMainLimit - it.main;
					if(delta <= 0)
						continue;
					it.main += delta;
					given += delta;
				}
				if(given <= 0)
					break;
				remaining -= given;
			}
		}
		else if(free < 0) {
			int remaining = -free;
			for(int iter = 0; iter < 32 && remaining > 0; ++iter) {
				long long totalShrink = 0;
				for(int j = start; j < end; ++j) {
					Item& it = items[j];
					if(it.shrink > 0 && it.main > it.minMainLimit)
						totalShrink += (long long)it.shrink * (it.baseMain > 0 ? it.baseMain : 1);
				}
				if(totalShrink <= 0)
					break;
				int given = 0;
				for(int j = start; j < end; ++j) {
					Item& it = items[j];
					if(it.shrink <= 0 || it.main <= it.minMainLimit)
						continue;
					long long scaled = (long long)it.shrink * (it.baseMain > 0 ? it.baseMain : 1);
					int delta = (int)((long long)remaining * scaled / totalShrink);
					if(delta <= 0)
						continue;
					if(it.main - delta < it.minMainLimit)
						delta = it.main - it.minMainLimit;
					if(delta <= 0)
						continue;
					it.main -= delta;
					given += delta;
				}
				if(given <= 0)
					break;
				remaining -= given;
			}
		}
		long long usedFinal = 0;
		for(int j = start; j < end; ++j) {
			Item& it = items[j];
			if(it.main < 0) it.main = 0;
			usedFinal += styleMarginNonAuto(it.mBefore) + it.main +
				styleMarginNonAuto(it.mAfter);
		}
		if(count > 1)
			usedFinal += (long long)(count - 1) * gapMain;
		int justifyFree = mainAvail - (int)usedFinal;
		int autoMain = 0;
		for(int j = start; j < end; ++j) {
			if(items[j].mBefore == Style::MarginAuto) autoMain++;
			if(items[j].mAfter == Style::MarginAuto) autoMain++;
		}
		if(autoMain > 0) {
			int availFree = justifyFree > 0 ? justifyFree : 0;
			int share = availFree / autoMain;
			for(int j = start; j < end; ++j) {
				Item& it = items[j];
				it.rBefore = it.mBefore == Style::MarginAuto ? share : it.mBefore;
				it.rAfter = it.mAfter == Style::MarginAuto ? share : it.mAfter;
			}
			justifyFree = 0;
		}
		else {
			for(int j = start; j < end; ++j) {
				items[j].rBefore = items[j].mBefore;
				items[j].rAfter = items[j].mAfter;
			}
			if(justifyFree < 0)
				justifyFree = 0;
		}
		int pos = 0;
		int extraGap = 0;
		if(justify == Style::Center)
			pos += justifyFree / 2;
		else if(justify == Style::End)
			pos += justifyFree;
		else if(justify == Style::Between) {
			if(count > 1)
				extraGap = justifyFree / (count - 1);
		}
		else if(justify == Style::Around) {
			if(count > 0) {
				int unit = justifyFree / count;
				pos += unit / 2;
				extraGap = unit;
			}
		}
		else if(justify == Style::Evenly) {
			if(count > 0) {
				int unit = justifyFree / (count + 1);
				pos += unit;
				extraGap = unit;
			}
		}
		int cursor = pos;
		int lineCrossNeed = 0;
		for(int j = start; j < end; ++j) {
			Item& it = items[j];
			cursor += it.rBefore;
			it.mainStart = cursor;
			cursor += it.main + it.rAfter + gapMain + extraGap;
			int outerCross = styleMarginNonAuto(it.cBefore) + styleMarginNonAuto(it.cAfter) +
				(it.cross > 0 ? it.cross : 0);
			if(outerCross > lineCrossNeed)
				lineCrossNeed = outerCross;
		}
		lineCross[li] = lineCrossNeed;
	}

	/* Cross-axis line sizing and align-content. */
	if(lineTotal == 1) {
		lineCross[0] = crossAvail;
		lineOffset[0] = 0;
	}
	else {
		long long total = (long long)(lineTotal - 1) * gapCross;
		for(int i = 0; i < lineTotal; ++i)
			total += lineCross[i];
		int freeCross = crossAvail - (int)total;
		int alignContent = p != NULL ? p->alignContent : -1;
		if(alignContent < 0 || alignContent == Style::Stretch) {
			if(freeCross > 0) {
				int extra = freeCross / lineTotal;
				for(int i = 0; i < lineTotal; ++i)
					lineCross[i] += extra;
			}
		}
		else {
			int availFree = freeCross > 0 ? freeCross : 0;
			int pos = 0;
			int extraGap = 0;
			if(alignContent == Style::Center)
				pos += availFree / 2;
			else if(alignContent == Style::End)
				pos += availFree;
			else if(alignContent == Style::Between) {
				if(lineTotal > 1)
					extraGap = availFree / (lineTotal - 1);
			}
			else if(alignContent == Style::Around) {
				int unit = availFree / lineTotal;
				pos += unit / 2;
				extraGap = unit;
			}
			else if(alignContent == Style::Evenly) {
				int unit = availFree / (lineTotal + 1);
				pos += unit;
				extraGap = unit;
			}
			int cursor = pos;
			for(int i = 0; i < lineTotal; ++i) {
				lineOffset[i] = cursor;
				cursor += lineCross[i] + gapCross + extraGap;
			}
		}
		if(alignContent < 0 || alignContent == Style::Stretch) {
			int cursor = 0;
			for(int i = 0; i < lineTotal; ++i) {
				lineOffset[i] = cursor;
				cursor += lineCross[i] + gapCross;
			}
		}
	}
	if(wrapReverse) {
		for(int i = 0; i < lineTotal; ++i)
			lineOffset[i] = crossAvail - lineOffset[i] - lineCross[i];
	}

	int originMain = row ? left : top;
	int originCross = row ? top : left;
	for(int li = 0; li < lineTotal; ++li) {
		int start = lineStart[li];
		int end = start + lineCount[li];
		for(int j = start; j < end; ++j) {
			Item& it = items[j];
			int align = it.alignSelf >= 0 ? it.alignSelf : (p != NULL ? p->align : -1);
			bool cBA = it.cBefore == Style::MarginAuto;
			bool cAA = it.cAfter == Style::MarginAuto;
			int cB = cBA ? 0 : it.cBefore;
			int cA = cAA ? 0 : it.cAfter;
			int room = lineCross[li] - cB - cA;
			if(room < 0)
				room = 0;
			int cs = it.cross;
			if(cs < 0)
				cs = room;
			cs = styleLimit(cs, it.minCrossLimit, it.maxCrossLimit);
			int crossOff = cB;
			int autoCross = (cBA ? 1 : 0) + (cAA ? 1 : 0);
			if(autoCross > 0) {
				int freeRoom = room - cs;
				if(freeRoom > 0) {
					int share = freeRoom / autoCross;
					if(cBA)
						crossOff += share;
				}
			}
			else if(align == Style::Center)
				crossOff += (room - cs) / 2;
			else if(align == Style::End)
				crossOff += room - cs;
			int physicalCross = originCross + lineOffset[li] + crossOff;
			int physicalMain;
			if(reverseMain)
				physicalMain = originMain + mainAvail - (it.mainStart + it.main);
			else
				physicalMain = originMain + it.mainStart;
			if(row)
				applyArea(it.w, it.s, physicalMain, physicalCross, it.main, cs);
			else
				applyArea(it.w, it.s, physicalCross, physicalMain, cs, it.main);
		}
	}
}

gsize_t Container::getPreferredSize(void) {
	const Style* p = computedStyle();
	bool isGrid = p != NULL && (p->columns > 0 || p->display == Style::DisplayGrid ||
			p->display == Style::DisplayInlineGrid);
	bool isFlex = p != NULL && (p->display == Style::DisplayFlex || p->display == Style::DisplayInlineFlex);
	bool row;
	if(p != NULL && p->row >= 0)
		row = p->row != 0;
	else if(p != NULL && (p->display == Style::DisplayBlock ||
			p->display == Style::DisplayInlineBlock || p->display == Style::DisplayInline))
		row = false;
	else if(isFlex)
		row = true;
	else
		row = type == HORIZONTAL;
	int contentW = 0, contentH = 0;
	int count = 0;
	int gapX = 0, gapY = 0;
	if(p != NULL) {
		int gx = styleSpecified(p->gapX) ? p->gapX : (styleSpecified(p->gap) ? p->gap : -1);
		int gy = styleSpecified(p->gapY) ? p->gapY : (styleSpecified(p->gap) ? p->gap : -1);
		if(styleSpecified(gx)) gapX = stylePositive(styleResolve(gx, area.w, area.w, area.h));
		if(styleSpecified(gy)) gapY = stylePositive(styleResolve(gy, area.h, area.w, area.h));
	}
	for(Widget* ch = children; ch != NULL; ch = ch->next) {
		if(!ch->visible)
			continue;
		const Style* s = ch->computedStyle();
		if(s != NULL && (s->absolute == 1 || s->display == Style::DisplayNone))
			continue;
		gsize_t pref = ch->getPreferredSize();
		int ml = s ? styleMarginNonAuto(s->marginLeft) : 0;
		int mr = s ? styleMarginNonAuto(s->marginRight) : 0;
		int mt = s ? styleMarginNonAuto(s->marginTop) : 0;
		int mb = s ? styleMarginNonAuto(s->marginBottom) : 0;
		int cw = pref.w + ml + mr;
		int chh = pref.h + mt + mb;
		if(isGrid) {
			int cols = p->columns > 0 ? p->columns : 1;
			int rowH = chh;
			if(rowH > contentH) contentH = rowH;
			if(count % cols == 0)
				contentW += cw;
			else if(cw > contentW) contentW = cw;
		}
		else if(row) {
			contentW += cw + (count > 0 ? gapX : 0);
			if(chh > contentH) contentH = chh;
		}
		else {
			contentH += chh + (count > 0 ? gapY : 0);
			if(cw > contentW) contentW = cw;
		}
		count++;
	}
	if(isGrid && count > 0) {
		int cols = p->columns > 0 ? p->columns : 1;
		int perColW = 0;
		// conservative: use total width divided across cols via max item + gaps
		for(Widget* ch = children; ch != NULL; ch = ch->next) {
			if(!ch->visible) continue;
			const Style* s = ch->computedStyle();
			if(s != NULL && (s->absolute == 1 || s->display == Style::DisplayNone)) continue;
			int w = ch->getPreferredSize().w;
			if(w > perColW) perColW = w;
		}
		contentW = perColW * cols + (cols - 1) * gapX;
		int rows = (count + cols - 1) / cols;
		if(rows > 1)
			contentH += 0; // contentH already max row height; add gaps
		contentH = 0;
		for(Widget* ch = children; ch != NULL; ch = ch->next) {
			if(!ch->visible) continue;
			const Style* s = ch->computedStyle();
			if(s != NULL && (s->absolute == 1 || s->display == Style::DisplayNone)) continue;
			int h = ch->getPreferredSize().h;
			if(h > contentH) contentH = h;
		}
		contentH = contentH * rows + (rows > 1 ? (rows - 1) * gapY : 0);
	}
	int bL = styleBorderSide(p, 3), bR = styleBorderSide(p, 1);
	int bT = styleBorderSide(p, 0), bB = styleBorderSide(p, 2);
	int pl = p != NULL ? stylePositive(p->paddingLeft) : 0;
	int pr = p != NULL ? stylePositive(p->paddingRight) : 0;
	int pt = p != NULL ? stylePositive(p->paddingTop) : 0;
	int pb = p != NULL ? stylePositive(p->paddingBottom) : 0;
	gsize_t sz = { contentW + pl + pr + bL + bR, contentH + pt + pb + bT + bB };
	if(sz.w <= 0 && sz.h <= 0) {
		sz.w = area.w;
		sz.h = area.h;
	}
	return sz;
}

}
