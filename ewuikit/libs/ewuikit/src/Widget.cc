#include <ewui/Widget.h>
#include <ewui/RootWidget.h>
#include <ewui/WidgetWin.h>
#include <x++/X.h>
#include <ewui/Style.h>
#include <ewui/TextDraw.h>
#include <graph/graph_image.h>
#include <map>
#include <string>
#include <vector>

namespace Ewok {

struct Widget::Binding {
	Style style{};
	Style target{};
	Style from{};
	unsigned pointer;
	unsigned elapsedMs;
	unsigned animMs;
	bool hasTarget;
	bool transitioning;
	Binding(): pointer(0), elapsedMs(0), animMs(0), hasTarget(false), transitioning(false) {}
};

Widget::Widget(void)  { 
	binding = NULL;
	styledTree = false;
	dirty = true;
	fixed = false;
	alpha = false;
	father = NULL;
	next = NULL;
	prev = NULL;
	area = {0, 0, 0, 0};
	marginH = 0;
	marginV = 0;
	id = 0;
	beContainer = false;
	beRoot = false;
	disabled = false;
	themePrivate = NULL;
	visible = true;
	hasPaintClip = false;
	paintClip = {0, 0, 0, 0};

	onEventFunc = NULL;
	onEventFuncArg = NULL;
}

Widget::~Widget(void)  { 
	delete binding;
	if(themePrivate != NULL)
		delete themePrivate;
}

void Widget::setAttr(const string& attr, json_var_t*value) {
	if(attr == "class") {
		setClass(json_var_get_str(value));
	}
	else if(attr == "id") {
		setID(json_var_get_int(value));
	}
	else if(attr == "name") {
		setName(json_var_get_str(value));
	}
	else if(attr == "marginH") {
		setMarginH(X::hidpiSize(json_var_get_int(value)));
	}
	else if(attr == "marginV") {
		setMarginV(X::hidpiSize(json_var_get_int(value)));
	}
	else if(attr == "w") {
		fix(X::hidpiSize(json_var_get_int(value)), area.h);
	}
	else if(attr == "h") {
		fix(area.w, X::hidpiSize(json_var_get_int(value)));
	}
	else if(attr == "alpha") {
		setAlpha(json_var_get_int(value));
	}
}

json_var_t* Widget::getAttr(const string& attr) {
	if(attr == "id") {
		return json_var_new_int(id);
	}
	else if(attr == "name") {
		return json_var_new_str(name.c_str());
	}
	else if(attr == "marginH") {
		return json_var_new_int(marginH);
	}
	else if(attr == "marginV") {
		return json_var_new_int(marginV);
	}
	else if(attr == "w") {
		return json_var_new_int(area.w);
	}
	else if(attr == "h") {
		return json_var_new_int(area.h);
	}
	else if(attr == "alpha") {
		return json_var_new_bool(alpha);
	}
	return NULL;
}

void Widget::dupTheme(XTheme* theme)  {
	if(themePrivate != NULL)
		delete themePrivate;
	themePrivate = XTheme::dup(theme); 
	update();
}

bool Widget::onMouse(xevent_t* ev) {
	return false;
}

bool Widget::onIM(xevent_t* ev) {
	return false;
}

bool Widget::onTouch(xevent_t* ev) {
	return false;
}

void Widget::doTimer(uint32_t fps, uint32_t timerSteps) {
	unsigned delta = fps > 0 ? (1000 + fps / 2) / fps : 16;
	if(delta == 0)
		delta = 1;
	if(binding != NULL) {
		binding->animMs += delta;
		if(binding->transitioning)
			binding->elapsedMs += delta;
	}
	if(binding != NULL && binding->hasTarget && visible &&
			(binding->transitioning || binding->target.animation != Style::None))
		update();
	onTimer(fps, timerSteps);
}

void Widget::setEventFunc(WidgetEventFuncT func, void* arg) {
	onEventFunc = func;
	onEventFuncArg = arg;
}

void Widget::setOnClick(const std::function<void()>& fn) {
	onClickFunc = fn;
}

bool Widget::onEvent(xevent_t* ev) { 
	if(!visible)
		return false;
	if(binding != NULL) {
		const Style* sp = computedStyle();
		if(sp != NULL && sp->display == Style::DisplayNone)
			return false;
		if(sp != NULL && sp->pointerEvents == 0 && ev->type == XEVT_MOUSE)
			return false;
	}

	bool ret = false;
	if(ev->type == XEVT_MOUSE) {
		grect_t r = getScreenArea();
		if(ev->value.mouse.x > r.x && ev->value.mouse.x < (r.x+r.w) &&
				ev->value.mouse.y > r.y && ev->value.mouse.y < (r.y+r.h)) {
			if(ev->state == MOUSE_STATE_DOWN) {
				getRoot()->drag(this);
				ret = true;
			}
			if(!disabled && 
					ev->state != MOUSE_STATE_UP &&
					ev->state != MOUSE_STATE_DRAG) {
				if(ev->state == MOUSE_STATE_CLICK && onClickFunc)
					onClickFunc();
				if(onEventFunc != NULL)
					onEventFunc(this, ev, onEventFuncArg);
				return onMouse(ev);
			}
		}
		if(!disabled && 
				(ev->state == MOUSE_STATE_UP || ev->state == MOUSE_STATE_DRAG) &&
				getRoot()->getDraged() == this) {
			if(onEventFunc != NULL)
				onEventFunc(this, ev, onEventFuncArg);
			return onMouse(ev);
		}
	}
	else if(!disabled &&
			ev->type == XEVT_IM && getRoot()->getFocused() == this) {
		if(onEventFunc != NULL)
			onEventFunc(this, ev, onEventFuncArg);
		return onIM(ev);
	}
	else if(!disabled && ev->type == XEVT_TOUCH_MT) {
		/* a frame nobody owns yet is offered by position: the widget under
		   its first live contact takes it (frames of an owned gesture never
		   get here, see RootWidget::sendEvent). onEventFunc stays out of it:
		   those callbacks read ev->state as a mouse/IM state. */
		int32_t num = ev->state;
		if(num > X_TOUCH_MAX)
			num = X_TOUCH_MAX;
		for(int32_t i = 0; i < num; i++) {
			const touch_evt_t* t = &ev->value.touch.touchs[i];
			if(t->state == TOUCH_STATE_RELEASE)
				continue;
			grect_t r = getScreenArea();
			if(t->x > r.x && t->x < (r.x+r.w) &&
					t->y > r.y && t->y < (r.y+r.h) && onTouch(ev)) {
				getRoot()->touch(this);
				return true;
			}
			break;
		}
	}
	return ret; 
}

Container* Widget::getRootContainer(void) {
	if(father == NULL) {
		return NULL;
	}

	Container* wd = father;
	while(wd != NULL && wd->father != NULL)
		wd = wd->father;
	if(wd == NULL)
		return NULL;
	return wd;
}

RootWidget* Widget::getRoot(void) {
	Container* wd = getRootContainer();
	if(wd == NULL || wd->isRoot() == false) {
		return NULL;
	}
	return (RootWidget*)wd;
}

WidgetWin* Widget::getWin(void) {
	RootWidget* root = getRoot();
	if(root == NULL)
		return NULL;
	return root->getWin();
}

void Widget::setAlpha(bool alpha) {
	this->alpha = alpha;
	WidgetWin* win = getWin();
	if(win == NULL)
		return;

	if(win->getRoot() == this) {
		win->setAlpha(alpha);
	}
}

void Widget::repaint(graph_t* g, XTheme* theme) {
	if(!dirty || !visible)
		return;
	if(this->themePrivate != NULL)
		theme = this->themePrivate;

	if(color_a(theme->basic.bgColor) != 0xff)
		setAlpha(true);

	grect_t r = getRootArea();
	if(r.w <= 0 || r.h <= 0) {
		dirty = false;
		return;
	}
	grect_t visible = r;
	if(hasPaintClip && !grect_insect(&visible, &paintClip)) {
		dirty = false;
		return;
	}
	if(visible.w <= 0 || visible.h <= 0) {
		dirty = false;
		return;
	}

	RootWidget* root = getRoot();
	if(root != NULL && root->isPartialRepaint() && !root->isDmgFull()) {
		grect_t clip = visible;
		if(!root->hasDamage() || !grect_insect(&root->getDamage(), &clip)) {
			/* outside the damage: stay dirty for a frame that covers it */
			return;
		}
		graph_set_clip(g, clip.x, clip.y, clip.w, clip.h);
		/* the container restores its own surface beneath a dirty opaque
		 * child before calling us (Container::repaint), so ink-only widgets
		 * don't ghost; widgets that manage their own canvas (ConsoleWidget)
		 * override repaint. */
		onRepaint(g, theme, r);
		dirty = false;
		return;
	}

	graph_set_clip(g, visible.x, visible.y, visible.w, visible.h);
	onRepaint(g, theme, r);
	dirty = false;
}

void Widget::update() {
	dirty = true;
	RootWidget* root = getRoot();
	if(hasStyle() && root != NULL) {
		/* Restore the surface beneath translucent fills and rounded corners. */
		if(root->isPartialRepaint()) {
			root->dirty = true;
			root->addDamage(getRootArea(false));
		}
		else
			root->markFull();
		return;
	}
	if(root != NULL && root->isPartialRepaint()) {
		/* damage-rect mode: only this widget's area is damaged; the parent
		 * background under a translucent child is static, no propagation */
		root->addDamage(getRootArea(false));
		return;
	}
	if(father != NULL) {
		if(isAlpha())
			father->update();
	}

	if(root != NULL) {
		/*full mode paints only dirty widgets too, so the union of updated
		  rects is exactly what changes on the canvas: record it so the
		  compositor can shrink its recomposite to the band instead of
		  redrawing the whole frame on every press/hover*/
		root->addDamage(getRootArea(false));
		root->refresh();
	}
}

void Widget::update(const grect_t& sub) {
	RootWidget* root = getRoot();
	if(root == NULL || !root->isPartialRepaint()) {
		update();
		return;
	}
	dirty = true;
	gpos_t pos = getRootPos();
	grect_t r = {pos.x + sub.x, pos.y + sub.y, sub.w, sub.h};
	root->addDamage(r);
}

void Widget::disable() {
	disabled = true;
	if(binding) binding->pointer = 0;
	update();
}

void Widget::enable() {
	disabled = false;
	update();
}

bool Widget::focused() {
	RootWidget* root = getRoot();
	if(root == NULL)
		return false;	
	return this == root->getFocused();
}

gsize_t Widget::getMinSize(void) {
	gsize_t sz = { marginH*2, marginV*2 };
	return sz;
}

gsize_t Widget::getPreferredSize(void) {
	gsize_t sz = { area.w, area.h };
	return sz;
}

void Widget::fix(uint32_t w, uint32_t h) {
	setFixed(true);
	resizeTo(w, h);
}

void Widget::fix(const gsize_t& size) {
	fix(size.w, size.h);
}

void Widget::resizeTo(int w, int h) {
	/*clamp before the no-op check: a negative request that clamps to the
	  current size must early-return too, otherwise onResize + father
	  layout re-run forever on degenerate (too small) layouts*/
	if(w < 0)
		w = 0;
	if(h < 0)
		h = 0;
	if(area.w == w && area.h == h)
		return;

	area.w = w;
	area.h = h;
	onResize();
	update();
	if(father != NULL) {
		father->layout();
		father->update();
	}
	/* layout moved siblings: the whole window must redraw */
	RootWidget* root = getRoot();
	if(root != NULL && root->isPartialRepaint())
		root->markFull();
}

void Widget::resize(int dw, int dh) {
	resizeTo(area.w + dw, area.h + dh);
}

void Widget::show() {
	if(visible)
		return;
	visible = true;
	if(father != NULL) {
		father->layout();
		father->update();
	}
	RootWidget* root = getRoot();
	if(root != NULL && root->isPartialRepaint())
		root->markFull();
}

void Widget::hide() {
	if(!visible)
		return;
	visible = false;
	if(father != NULL) {
		father->layout();
		father->update();
	}
	RootWidget* root = getRoot();
	if(root != NULL && root->isPartialRepaint())
		root->markFull();
}

void Widget::moveTo(int x, int y) {
	if(area.x == x && area.y == y)
		return;
	area.x = x;
	area.y = y;
	onMove();
	if(father != NULL) {
		father->layout();
		father->update();
	}
	RootWidget* root = getRoot();
	if(root != NULL && root->isPartialRepaint())
		root->markFull();
}

void Widget::move(int dx, int dy) {
	moveTo(area.x + dx, area.y + dy);
}

void Widget::setArea(int x, int y, int w, int h) {
	resizeTo(w, h);
	moveTo(x, y);
}

gpos_t Widget::getRootPos(int32_t x, int32_t y) {
	gpos_t pos = {area.x+x, area.y+y};
	Widget* wd = father;
	while(wd != NULL) {
		pos.x += wd->area.x;
		pos.y += wd->area.y;
		wd = wd->father;
	}
	return pos;
}

gpos_t Widget::getScreenPos(int32_t x, int32_t y) {
	gpos_t pos = getRootPos(x, y);
	RootWidget*  root = getRoot();
	if(root == NULL)
		return pos;

	WidgetWin* win = root->getWin();
	if(win == NULL)
		return pos;

	xwin_t* cwin = win->getCWin();
	if(cwin == NULL || cwin->xinfo == NULL)
		return pos;

	pos.x += cwin->xinfo->wsr.x;
	pos.y += cwin->xinfo->wsr.y;
	return pos;
}

gpos_t Widget::getInsidePos(int32_t screenX, int32_t screenY) {
	gpos_t ret;
	gpos_t pos = getScreenPos();
	ret.x = screenX - pos.x;
	ret.y = screenY - pos.y;
	return ret;
}

grect_t Widget::getRootArea(bool margin) {
	gpos_t pos = getRootPos();
	if(margin)
		return {pos.x+marginH, pos.y+marginV, area.w-marginH*2, area.h-marginV*2};
	return {pos.x, pos.y, area.w, area.h};
}

grect_t Widget::getScreenArea(bool margin) {
	gpos_t pos = getScreenPos();
	if(margin)
		return {pos.x+marginH, pos.y+marginV, area.w-marginH*2, area.h-marginV*2};
	return {pos.x, pos.y, area.w, area.h};
}

bool Widget::hasStyle() const {
	return binding != NULL && !classes.empty();
}

void Widget::setClass(const char* value) {
	if(value == NULL || *value == 0) {
		if(!binding && classes.empty())
			return;
		classes.clear();
		delete binding;
		binding = NULL;
	}
	else {
		if(binding == NULL)
			binding = new Binding();
		classes = value;
	}
	invalidateStyle();
}

void Widget::addClass(const char* value) {
	if(value == NULL || *value == 0)
		return;
	if(binding == NULL)
		binding = new Binding();
	if(!classes.empty())
		classes += ' ';
	classes += value;
	invalidateStyle();
}

static bool stylePaintDiff(const Style& a, const Style& b) {
	if(a.hasBackground != b.hasBackground || a.background != b.background)
		return true;
	if(a.hasColor != b.hasColor || a.color != b.color)
		return true;
	if(a.hasBorderColor != b.hasBorderColor || a.borderColor != b.borderColor)
		return true;
	if(a.borderWidth != b.borderWidth ||
			a.borderTopWidth != b.borderTopWidth || a.borderRightWidth != b.borderRightWidth ||
			a.borderBottomWidth != b.borderBottomWidth || a.borderLeftWidth != b.borderLeftWidth)
		return true;
	if(a.hasBorderTopColor != b.hasBorderTopColor || a.borderTopColor != b.borderTopColor ||
			a.hasBorderRightColor != b.hasBorderRightColor || a.borderRightColor != b.borderRightColor ||
			a.hasBorderBottomColor != b.hasBorderBottomColor || a.borderBottomColor != b.borderBottomColor ||
			a.hasBorderLeftColor != b.hasBorderLeftColor || a.borderLeftColor != b.borderLeftColor)
		return true;
	if(a.radius != b.radius || a.radiusTL != b.radiusTL || a.radiusTR != b.radiusTR ||
			a.radiusBR != b.radiusBR || a.radiusBL != b.radiusBL)
		return true;
	if(a.shadow != b.shadow || a.shadowX != b.shadowX || a.shadowY != b.shadowY ||
			a.shadowSpread != b.shadowSpread || a.shadowColor != b.shadowColor ||
			a.hasShadowColor != b.hasShadowColor || a.insetShadow != b.insetShadow)
		return true;
	if(a.opacity != b.opacity || a.rotate != b.rotate || a.scale != b.scale ||
			a.translateX != b.translateX || a.translateY != b.translateY ||
			a.skewX != b.skewX || a.skewY != b.skewY)
		return true;
	if(a.gradient != b.gradient || a.hasGradient() != b.hasGradient() ||
			a.from != b.from || a.via != b.via || a.to != b.to ||
			a.hasFrom != b.hasFrom || a.hasVia != b.hasVia || a.hasTo != b.hasTo)
		return true;
	if(a.outlineWidth != b.outlineWidth || a.outlineOffset != b.outlineOffset ||
			a.hasOutlineColor != b.hasOutlineColor || a.outlineColor != b.outlineColor ||
			a.ringWidth != b.ringWidth || a.ringInset != b.ringInset ||
			a.ringOffsetWidth != b.ringOffsetWidth ||
			a.hasRingColor != b.hasRingColor || a.ringColor != b.ringColor ||
			a.hasRingOffsetColor != b.hasRingOffsetColor || a.ringOffsetColor != b.ringOffsetColor)
		return true;
	return false;
}

static Style styleInterpolate(const Style& from, const Style& to,
		unsigned elapsed, unsigned duration) {
	Style out = to;
	if(duration == 0)
		return out;
	unsigned e = elapsed > duration ? duration : elapsed;
	int mask = to.transitionMask;
	auto mix = [&](uint32_t a, uint32_t b) { return Style::mix(a, b, e, duration); };
	auto lerp = [&](int a, int b) {
		return a + (int)((long long)(b - a) * (long long)e / (long long)duration);
	};
	if(mask & Style::TransitionColors) {
		if(out.hasBackground)
			out.background = mix(from.hasBackground ? from.background : (to.background & 0x00ffffffu),
					to.background);
		if(out.hasColor)
			out.color = mix(from.hasColor ? from.color : (to.color & 0x00ffffffu), to.color);
		if(out.hasBorderColor)
			out.borderColor = mix(from.hasBorderColor ? from.borderColor : (to.borderColor & 0x00ffffffu),
					to.borderColor);
		if(out.hasBorderTopColor)
			out.borderTopColor = mix(from.hasBorderTopColor ? from.borderTopColor : (to.borderTopColor & 0x00ffffffu),
					to.borderTopColor);
		if(out.hasBorderRightColor)
			out.borderRightColor = mix(from.hasBorderRightColor ? from.borderRightColor : (to.borderRightColor & 0x00ffffffu),
					to.borderRightColor);
		if(out.hasBorderBottomColor)
			out.borderBottomColor = mix(from.hasBorderBottomColor ? from.borderBottomColor : (to.borderBottomColor & 0x00ffffffu),
					to.borderBottomColor);
		if(out.hasBorderLeftColor)
			out.borderLeftColor = mix(from.hasBorderLeftColor ? from.borderLeftColor : (to.borderLeftColor & 0x00ffffffu),
					to.borderLeftColor);
		if(out.hasShadowColor)
			out.shadowColor = mix(from.hasShadowColor ? from.shadowColor : (to.shadowColor & 0x00ffffffu),
					to.shadowColor);
		if(out.hasOutlineColor)
			out.outlineColor = mix(from.hasOutlineColor ? from.outlineColor : (to.outlineColor & 0x00ffffffu),
					to.outlineColor);
		if(out.hasRingColor)
			out.ringColor = mix(from.hasRingColor ? from.ringColor : (to.ringColor & 0x00ffffffu),
					to.ringColor);
		if(out.hasRingOffsetColor)
			out.ringOffsetColor = mix(from.hasRingOffsetColor ? from.ringOffsetColor : (to.ringOffsetColor & 0x00ffffffu),
					to.ringOffsetColor);
		if(out.hasTextDecorationColor)
			out.textDecorationColor = mix(from.hasTextDecorationColor ? from.textDecorationColor : (to.textDecorationColor & 0x00ffffffu),
					to.textDecorationColor);
		if(out.hasFrom) out.from = mix(from.hasFrom ? from.from : (to.from & 0x00ffffffu), to.from);
		if(out.hasVia) out.via = mix(from.hasVia ? from.via : (to.via & 0x00ffffffu), to.via);
		if(out.hasTo) out.to = mix(from.hasTo ? from.to : (to.to & 0x00ffffffu), to.to);
	}
	if(mask & Style::TransitionTransform) {
		out.rotate = lerp(from.rotate, to.rotate);
		out.scale = lerp(from.scale, to.scale);
		out.translateX = lerp(from.translateX, to.translateX);
		out.translateY = lerp(from.translateY, to.translateY);
		out.skewX = lerp(from.skewX, to.skewX);
		out.skewY = lerp(from.skewY, to.skewY);
	}
	if(mask & Style::TransitionOpacity) {
		int fo = from.opacity < 0 ? 100 : from.opacity;
		int toO = to.opacity < 0 ? 100 : to.opacity;
		out.opacity = lerp(fo, toO);
	}
	if(mask & Style::TransitionShadow) {
		int fs = from.shadow < 0 ? 0 : from.shadow;
		int ts = to.shadow < 0 ? 0 : to.shadow;
		out.shadow = lerp(fs, ts);
		out.shadowX = lerp(from.shadowX, to.shadowX);
		out.shadowY = lerp(from.shadowY, to.shadowY);
		out.shadowSpread = lerp(from.shadowSpread, to.shadowSpread);
	}
	return out;
}

uint64_t Widget::computedState() {
	uint64_t state = binding != NULL ? binding->pointer : 0;
	if(disabled) state |= Style::Disabled;
	if(styleChecked()) state |= Style::Checked;
	if(styleIndeterminate()) state |= Style::Indeterminate;
	if(styleSelected()) state |= Style::Selected;
	if(styleExpanded()) state |= Style::Expanded;
	if(stylePressed()) state |= Style::Pressed;
	if(styleOpen()) state |= Style::Open;
	if(styleInvalid()) state |= Style::Invalid;
	if(styleRequired()) state |= Style::Required;
	if(styleReadOnly()) state |= Style::ReadOnly;
	if(stylePlaceholderShown()) state |= Style::PlaceholderShown;
	if(styleVisited()) state |= Style::Visited;
	if(styleTarget()) state |= Style::Target;
	if(styleAutofill()) state |= Style::Autofill;
	if(styleUserValid()) state |= Style::UserValid;
	if(styleUserInvalid()) state |= Style::UserInvalid;
	RootWidget* root = getRoot();
	state |= Style::MotionSafe;
	if(root != NULL) {
		if(root->isStyleDark()) state |= Style::Dark;
		if(root->isStyleReducedMotion()) {
			state &= ~Style::MotionSafe;
			state |= Style::MotionReduce;
		}
		if(root->isStyleRtl()) state |= Style::Rtl;
		else state |= Style::Ltr;
		if(root->isStylePrintMode()) state |= Style::Print;
		if(root->isStyleForcedColors()) state |= Style::ForcedColors;
		Widget* focused = root->getFocused();
		if(focused == this) {
			state |= Style::Focus | Style::FocusVisible;
		}
		for(Widget* p = focused; p != NULL; p = p->father) {
			if(p == this) {
				state |= Style::FocusWithin;
				break;
			}
		}
	}
	else
		state |= Style::Ltr;
	return state;
}

static bool classHasToken(const string& s, const char* token) {
	size_t tlen = strlen(token);
	size_t i = 0;
	while(i < s.size()) {
		while(i < s.size() && (unsigned char)s[i] <= 32) i++;
		size_t start = i;
		while(i < s.size() && (unsigned char)s[i] > 32) i++;
		if(i - start == tlen && s.compare(start, tlen, token) == 0)
			return true;
	}
	return false;
}

const Style* Widget::computedStyle() {
	if(!hasStyle())
		return NULL;
	RootWidget* root = getRoot();
	Style::setHidpiScale(x_hidpi_ratio());
	int containerW = 0;
	for(Widget* p = father; p != NULL; p = p->father) {
		if(p->hasStyle() && classHasToken(p->getClasses(), "@container")) {
			containerW = p->area.w;
			break;
		}
	}
	Style next = Style::resolve(classes.c_str(), computedState(),
			root ? root->area.w : 0, root ? root->styleTheme() : NULL, containerW);
	Binding* b = binding;
	if(!b->hasTarget) {
		b->target = next;
		b->style = next;
		b->hasTarget = true;
		return &b->style;
	}
	if(stylePaintDiff(b->target, next)) {
		Style current = b->transitioning ?
				styleInterpolate(b->from, b->target, b->elapsedMs,
					b->target.duration > 0 ? (unsigned)b->target.duration : 1) :
				b->target;
		b->from = current;
		b->elapsedMs = 0;
		unsigned dur = next.duration > 0 ? (unsigned)next.duration : 0;
		b->transitioning = next.transitionMask != 0 && dur > 0;
		b->target = next;
	}
	else {
		b->target = next;
		if(b->transitioning && (next.transitionMask == 0 || next.duration <= 0))
			b->transitioning = false;
	}
	if(b->transitioning) {
		unsigned dur = b->target.duration > 0 ? (unsigned)b->target.duration : 0;
		if(dur == 0 || b->elapsedMs >= dur) {
			b->transitioning = false;
			b->style = b->target;
		}
		else
			b->style = styleInterpolate(b->from, b->target, b->elapsedMs, dur);
	}
	else
		b->style = b->target;
	return &b->style;
}

Style Widget::resolveStyle(const char* value) {
	RootWidget* root = getRoot();
	Style::setHidpiScale(x_hidpi_ratio());
	return Style::resolve(value, computedState(), root ? root->area.w : 0,
			root ? root->styleTheme() : NULL);
}

void Widget::invalidateStyle() {
	if(hasStyle())
		for(Widget* w = this; w != NULL; w = w->father)
			w->styledTree = true;
	if(father != NULL)
		father->layout();
	if(beContainer)
		static_cast<Container*>(this)->layout();
	dirty = true;
	RootWidget* root = getRoot();
	if(root != NULL)
		root->markFull();
}

void Widget::pointerStyle(xevent_t* ev) {
	if(binding == NULL || disabled)
		return;
	grect_t r = getScreenArea();
	int x = ev->value.mouse.x;
	int y = ev->value.mouse.y;
	unsigned flags = binding->pointer & Style::Active;
	if(ev->state == MOUSE_STATE_UP || ev->state == MOUSE_STATE_CLICK)
		flags = 0;
	if(x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h) {
		flags |= Style::Hover;
		if(ev->state == MOUSE_STATE_DOWN)
			flags |= Style::Active;
	}
	if(flags == binding->pointer)
		return;
	binding->pointer = flags;
	update();
}

static int styleNonnegative(int v) { return v < 0 ? 0 : v; }

static uint32_t styleOp(uint32_t c, int percent) {
	if(percent < 0 || percent >= 100)
		return c;
	return (c & 0xffffffu) | ((((c >> 24) * percent + 50) / 100) << 24);
}

/* Fixed-domain sine approximation: avoid pulling libm into every app. */
static float styleSine(int degrees) {
	int d = degrees % 360;
	if(d < 0) d += 360;
	bool negative = d > 180;
	if(negative) d -= 180;
	float t = d * (180 - d);
	float value = 4 * t / (40500 - t);
	return negative ? -value : value;
}

static float styleTangent(int d) {
	if(d > 80) d = 80;
	if(d < -80) d = -80;
	return styleSine(d) / styleSine(90 - d);
}

static float styleMagnitude(float x) { return x < 0 ? -x : x; }
static float styleLimit(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static float styleBoxDistance(float x, float y, float w, float h, const float r[4]) {
	float rx = x >= 0 ? (y >= 0 ? r[2] : r[1]) : (y >= 0 ? r[3] : r[0]);
	x = styleMagnitude(x) - w + rx;
	y = styleMagnitude(y) - h + rx;
	if(x <= 0 || y <= 0)
		return (x > y ? x : y) - rx;
	float a = x > y ? x : y;
	float b = (x > y ? y : x) / a;
	float n = 1 + b * b;
	float v = (1 + n) * .5f;
	return a * (v + n / v) * .5f - rx;
}

static int styleBorderWidthOf(const Style& s, int side) {
	int v = side == 0 ? s.borderTopWidth : side == 1 ? s.borderRightWidth :
		side == 2 ? s.borderBottomWidth : s.borderLeftWidth;
	if(v < 0)
		v = s.borderWidth;
	return v > 0 ? v : 0;
}

static uint32_t styleBorderColorOf(const Style& s, int side) {
	bool has = side == 0 ? s.hasBorderTopColor : side == 1 ? s.hasBorderRightColor :
		side == 2 ? s.hasBorderBottomColor : s.hasBorderLeftColor;
	uint32_t c = side == 0 ? s.borderTopColor : side == 1 ? s.borderRightColor :
		side == 2 ? s.borderBottomColor : s.borderLeftColor;
	if(has)
		return c;
	if(s.hasBorderColor)
		return s.borderColor;
	return 0xff000000;
}

static int styleCornerRadiusOf(const Style& s, int corner) {
	int v = corner == 0 ? s.radiusTL : corner == 1 ? s.radiusTR :
		corner == 2 ? s.radiusBR : s.radiusBL;
	if(v < 0)
		v = s.radius;
	return v < 0 ? 0 : v;
}

static int styleMaxRadius(const Style& s, int w, int h) {
	int lim = (w < h ? w : h) / 2;
	int m = 0;
	for(int i = 0; i < 4; ++i) {
		int v = styleCornerRadiusOf(s, i);
		if(v > lim) v = lim;
		if(v > m) m = v;
	}
	return m;
}

static uint32_t styleBlendPixel(uint32_t dst, uint32_t src) {
	unsigned sa = (src >> 24) & 0xff;
	if(sa == 0) return dst;
	if(sa == 255) return src;
	unsigned da = (dst >> 24) & 0xff;
	unsigned oa = sa + da * (255 - sa) / 255;
	if(oa == 0) return 0;
	unsigned r = (((src >> 16) & 0xff) * sa + ((dst >> 16) & 0xff) * da * (255 - sa) / 255) / oa;
	unsigned g = (((src >> 8) & 0xff) * sa + ((dst >> 8) & 0xff) * da * (255 - sa) / 255) / oa;
	unsigned b = ((src & 0xff) * sa + (dst & 0xff) * da * (255 - sa) / 255) / oa;
	return (oa << 24) | (r << 16) | (g << 8) | b;
}

struct StyleBgImage {
	graph_t* img;
	int dw, dh, ox, oy, repeat;
	bool valid;
};

static std::map<std::string, graph_t*>& styleImageCache() {
	static std::map<std::string, graph_t*> cache;
	return cache;
}

static graph_t* styleLoadBgImage(const char* path) {
	if(path == NULL || !*path)
		return NULL;
	std::string full = X::getResFullName(path);
	std::map<std::string, graph_t*>& cache = styleImageCache();
	std::map<std::string, graph_t*>::iterator it = cache.find(full);
	if(it != cache.end())
		return it->second;
	graph_t* img = graph_image_new(full.c_str());
	if(img == NULL)
		return NULL;
	if(cache.size() >= 32) {
		for(auto& e: cache)
			if(e.second != NULL) graph_free(e.second);
		cache.clear();
	}
	cache[full] = img;
	return img;
}

static StyleBgImage stylePrepareBgImage(const Style& s, int w, int h) {
	StyleBgImage bg;
	bg.img = NULL;
	bg.dw = bg.dh = 0;
	bg.ox = bg.oy = 0;
	bg.repeat = s.bgRepeat < 0 ? 0 : s.bgRepeat;
	bg.valid = false;
	if(s.bgImage <= 0 || w <= 0 || h <= 0)
		return bg;
	const char* path = Style::backgroundImagePath(s.bgImage);
	if(path == NULL)
		return bg;
	graph_t* img = styleLoadBgImage(path);
	if(img == NULL || img->w <= 0 || img->h <= 0)
		return bg;
	int dw = img->w, dh = img->h;
	int mode = s.bgSize < 0 ? 0 : s.bgSize;
	if(mode == 1 || mode == 2) {
		long long wRatio = (long long)w * img->h;
		long long hRatio = (long long)h * img->w;
		bool widthLimits = wRatio <= hRatio;
		bool useWidth = mode == 2 ? widthLimits : !widthLimits;
		if(useWidth) {
			dw = w;
			dh = (int)((long long)img->h * w / img->w);
		}
		else {
			dh = h;
			dw = (int)((long long)img->w * h / img->h);
		}
		if(dw < 1) dw = 1;
		if(dh < 1) dh = 1;
	}
	int px = s.bgPosX >= 0 ? s.bgPosX : 0;
	int py = s.bgPosY >= 0 ? s.bgPosY : 0;
	bg.img = img;
	bg.dw = dw;
	bg.dh = dh;
	bg.ox = (w - dw) * px / 100;
	bg.oy = (h - dh) * py / 100;
	bg.valid = true;
	return bg;
}

static bool styleSampleBgImage(const StyleBgImage& bg, int x, int y, uint32_t& out) {
	if(!bg.valid)
		return false;
	int relx = x - bg.ox;
	int rely = y - bg.oy;
	bool repX = bg.repeat == 0 || bg.repeat == 2;
	bool repY = bg.repeat == 0 || bg.repeat == 3;
	int sx, sy;
	if(repX) {
		sx = relx % bg.dw;
		if(sx < 0) sx += bg.dw;
	}
	else {
		if(relx < 0 || relx >= bg.dw)
			return false;
		sx = relx;
	}
	if(repY) {
		sy = rely % bg.dh;
		if(sy < 0) sy += bg.dh;
	}
	else {
		if(rely < 0 || rely >= bg.dh)
			return false;
		sy = rely;
	}
	int ix = sx * bg.img->w / bg.dw;
	int iy = sy * bg.img->h / bg.dh;
	if(ix >= bg.img->w) ix = bg.img->w - 1;
	if(iy >= bg.img->h) iy = bg.img->h - 1;
	out = graph_get_pixel(bg.img, ix, iy);
	return true;
}

static void styleBandRound(graph_t* g, const grect_t& r, int baseRadius,
		int innerOffset, int thickness, uint32_t color) {
	if(thickness <= 0 || r.w <= 0 || r.h <= 0)
		return;
	int expand = innerOffset + thickness;
	int x = r.x - expand, y = r.y - expand;
	int w = r.w + expand * 2, h = r.h + expand * 2;
	int rad = baseRadius + expand;
	int lim = (w < h ? w : h) / 2;
	if(rad > lim) rad = lim;
	if(rad > 1)
		graph_round(g, x, y, w, h, rad, thickness, color);
	else {
		for(int i = innerOffset; i < innerOffset + thickness; ++i) {
			int d = i + 1;
			graph_rect(g, r.x - d, r.y - d, r.w + 2 * d, r.h + 2 * d, color);
		}
	}
}

static void styleBandInset(graph_t* g, const grect_t& r, int radius,
		int thickness, uint32_t color) {
	if(thickness <= 0 || r.w <= 0 || r.h <= 0)
		return;
	if(radius > 1) {
		int lim = (r.w < r.h ? r.w : r.h) / 2;
		int rad = radius > lim ? lim : radius;
		graph_round(g, r.x, r.y, r.w, r.h, rad, thickness, color);
	}
	else {
		for(int i = 0; i < thickness; ++i)
			graph_rect(g, r.x + i, r.y + i, r.w - 2 * i, r.h - 2 * i, color);
	}
}

static void styleDrawRingOutline(graph_t* g, XTheme* theme, const grect_t& r,
		const Style& s, int opacity) {
	int radius = styleMaxRadius(s, r.w, r.h);
	if(s.ringWidth > 0) {
		uint32_t rc = s.hasRingColor ? s.ringColor :
			(s.hasColor ? s.color : (theme != NULL ? theme->basic.fgColor : 0xff000000));
		if(s.ringInset > 0)
			styleBandInset(g, r, radius, s.ringWidth, styleOp(rc, opacity));
		else {
			int off = s.ringOffsetWidth > 0 ? s.ringOffsetWidth : 0;
			if(off > 0) {
				uint32_t oc = s.hasRingOffsetColor ? s.ringOffsetColor :
					(theme != NULL ? theme->basic.bgColor : 0xffffffff);
				styleBandRound(g, r, radius, 0, off, styleOp(oc, opacity));
			}
			styleBandRound(g, r, radius, off, s.ringWidth, styleOp(rc, opacity));
		}
	}
	if(s.outlineWidth > 0) {
		uint32_t oc = s.hasOutlineColor ? s.outlineColor :
			(s.hasColor ? s.color : (theme != NULL ? theme->basic.fgColor : 0xff000000));
		int off = s.outlineOffset > 0 ? s.outlineOffset : 0;
		styleBandRound(g, r, radius, off, s.outlineWidth, styleOp(oc, opacity));
	}
}

struct StyleMaskImage {
	graph_t* img;
	int dw, dh, ox, oy, repeat;
	int mode;
	bool valid;
};

static StyleMaskImage stylePrepareMaskImage(const Style& s, int w, int h) {
	StyleMaskImage m;
	m.img = NULL; m.dw = m.dh = 0; m.ox = m.oy = 0;
	m.repeat = s.maskRepeat < 0 ? 0 : s.maskRepeat;
	m.mode = s.maskMode >= 0 ? s.maskMode : (s.maskType >= 0 ? s.maskType : 0);
	m.valid = false;
	if(s.maskImage <= 0 || w <= 0 || h <= 0)
		return m;
	const char* path = Style::backgroundImagePath(s.maskImage);
	if(path == NULL)
		return m;
	graph_t* img = styleLoadBgImage(path);
	if(img == NULL || img->w <= 0 || img->h <= 0)
		return m;
	int dw = img->w, dh = img->h;
	int mode = s.maskSize < 0 ? 0 : s.maskSize;
	if(mode == 1 || mode == 2) {
		long long wRatio = (long long)w * img->h;
		long long hRatio = (long long)h * img->w;
		bool widthLimits = wRatio <= hRatio;
		bool useWidth = mode == 2 ? widthLimits : !widthLimits;
		if(useWidth) { dw = w; dh = (int)((long long)img->h * w / img->w); }
		else { dh = h; dw = (int)((long long)img->w * h / img->h); }
		if(dw < 1) dw = 1;
		if(dh < 1) dh = 1;
	}
	int px = s.maskPosX >= 0 ? s.maskPosX : 0;
	int py = s.maskPosY >= 0 ? s.maskPosY : 0;
	m.img = img;
	m.dw = dw; m.dh = dh;
	m.ox = (w - dw) * px / 100;
	m.oy = (h - dh) * py / 100;
	m.valid = true;
	return m;
}

static int styleMaskFactor(const StyleMaskImage& m, int x, int y) {
	if(!m.valid)
		return 255;
	int relx = x - m.ox, rely = y - m.oy;
	bool repX = m.repeat == 0 || m.repeat == 2;
	bool repY = m.repeat == 0 || m.repeat == 3;
	int sx, sy;
	if(repX) { sx = relx % m.dw; if(sx < 0) sx += m.dw; }
	else { if(relx < 0 || relx >= m.dw) return 0; sx = relx; }
	if(repY) { sy = rely % m.dh; if(sy < 0) sy += m.dh; }
	else { if(rely < 0 || rely >= m.dh) return 0; sy = rely; }
	int ix = sx * m.img->w / m.dw;
	int iy = sy * m.img->h / m.dh;
	if(ix >= m.img->w) ix = m.img->w - 1;
	if(iy >= m.img->h) iy = m.img->h - 1;
	uint32_t p = graph_get_pixel(m.img, ix, iy);
	int a = (int)((p >> 24) & 0xff);
	int r = (int)((p >> 16) & 0xff);
	int g = (int)((p >> 8) & 0xff);
	int b = (int)(p & 0xff);
	int lum = (r * 77 + g * 150 + b * 29) >> 8;
	if(m.mode == 0)
		return a;
	if(m.mode == 1)
		return lum;
	return a < 255 ? a : lum;
}

static void styleApplyBackdrop(graph_t* g, const grect_t& r, const Style& s) {
	if(!s.hasBackdropFilter() || g == NULL || g->buffer == NULL)
		return;
	int x0 = r.x, y0 = r.y, x1 = r.x + r.w, y1 = r.y + r.h;
	if(g->clip.w > 0 && g->clip.h > 0) {
		if(x0 < g->clip.x) x0 = g->clip.x;
		if(y0 < g->clip.y) y0 = g->clip.y;
		if(x1 > g->clip.x + g->clip.w) x1 = g->clip.x + g->clip.w;
		if(y1 > g->clip.y + g->clip.h) y1 = g->clip.y + g->clip.h;
	}
	if(x0 < 0) x0 = 0;
	if(y0 < 0) y0 = 0;
	if(x1 > g->w) x1 = g->w;
	if(y1 > g->h) y1 = g->h;
	int w = x1 - x0, h = y1 - y0;
	if(w <= 0 || h <= 0)
		return;
	std::vector<uint32_t> buf((size_t)w * h);
	for(int y = 0; y < h; ++y)
		for(int x = 0; x < w; ++x)
			buf[(size_t)y * w + x] = graph_get_pixel(g, x0 + x, y0 + y);
	int radius = s.backdropBlur > 0 ? (s.backdropBlur + 1) / 2 : 0;
	if(radius > 24) radius = 24;
	if(radius > 0) {
		std::vector<uint32_t> tmp(buf.size());
		for(int y = 0; y < h; ++y) {
			for(int x = 0; x < w; ++x) {
				unsigned sa=0,sr=0,sg=0,sb=0; int cnt=0;
				for(int k = -radius; k <= radius; ++k) {
					int xx = x + k;
					if(xx < 0) xx = 0;
					if(xx >= w) xx = w - 1;
					uint32_t p = buf[(size_t)y * w + xx];
					sa += (p >> 24) & 0xff; sr += (p >> 16) & 0xff;
					sg += (p >> 8) & 0xff; sb += p & 0xff;
					cnt++;
				}
				tmp[(size_t)y * w + x] =
					((sa/cnt) << 24) | ((sr/cnt) << 16) | ((sg/cnt) << 8) | (sb/cnt);
			}
		}
		for(int y = 0; y < h; ++y) {
			for(int x = 0; x < w; ++x) {
				unsigned sa=0,sr=0,sg=0,sb=0; int cnt=0;
				for(int k = -radius; k <= radius; ++k) {
					int yy = y + k;
					if(yy < 0) yy = 0;
					if(yy >= h) yy = h - 1;
					uint32_t p = tmp[(size_t)yy * w + x];
					sa += (p >> 24) & 0xff; sr += (p >> 16) & 0xff;
					sg += (p >> 8) & 0xff; sb += p & 0xff;
					cnt++;
				}
				buf[(size_t)y * w + x] =
					((sa/cnt) << 24) | ((sr/cnt) << 16) | ((sg/cnt) << 8) | (sb/cnt);
			}
		}
	}
	for(int y = 0; y < h; ++y)
		for(int x = 0; x < w; ++x) {
			uint32_t p = s.applyFilterColor(buf[(size_t)y * w + x], true);
			graph_set_pixel(g, x0 + x, y0 + y, p);
		}
}

/* Rounded box with shadow, gradient, border, transform and optional filters. */
static void styleBox(graph_t* g, const grect_t& r, const Style& s, const Style::Frame& f) {
	if(g == NULL || g->buffer == NULL || r.w <= 0 || r.h <= 0 || f.opacity <= 0 || f.scale <= 0)
		return;
	float sx = styleLimit(f.scaleX, 1, 1600) * .01f;
	float sy = styleLimit(f.scaleY, 1, 1600) * .01f;
	if(s.rotateX != 0) {
		float c = styleMagnitude(styleSine(s.rotateX));
		sy *= c < .05f ? .05f : c;
	}
	if(s.rotateY != 0) {
		float c = styleMagnitude(styleSine(s.rotateY));
		sx *= c < .05f ? .05f : c;
	}
	const float sn = styleSine(f.rotate);
	const float cs = styleSine(90 - (f.rotate % 360));
	const float tx = styleTangent(f.skewX);
	const float ty = styleTangent(f.skewY);
	const float det = 1 - tx * ty;
	if(styleMagnitude(det) < .0001f)
		return;
	const float hw = r.w * .5f;
	const float hh = r.h * .5f;
	float ox = (s.originX >= 0 ? s.originX : 50) / 100.0f;
	float oy = (s.originY >= 0 ? s.originY : 50) / 100.0f;
	float plx = (ox - .5f) * r.w;
	float ply = (oy - .5f) * r.h;
	float pu = sx * plx + sy * ply * tx;
	float pv = sy * ply + sx * plx * ty;
	float pdx = pu * cs - pv * sn;
	float pdy = pu * sn + pv * cs;
	float deltaX = plx - pdx;
	float deltaY = ply - pdy;
	const float cx = r.x + hw + f.translateX + deltaX;
	const float cy = r.y + hh + f.translateY + deltaY;
	float lim = hw < hh ? hw : hh;
	float radii[4];
	for(int i = 0; i < 4; ++i) {
		int rv = styleCornerRadiusOf(s, i);
		if(rv < 0) rv = 0;
		if((float)rv > lim) rv = (int)lim;
		radii[i] = (float)rv;
	}
	int bw[4] = { styleBorderWidthOf(s, 0), styleBorderWidthOf(s, 1),
		styleBorderWidthOf(s, 2), styleBorderWidthOf(s, 3) };
	uint32_t bc[4] = { styleBorderColorOf(s, 0), styleBorderColorOf(s, 1),
		styleBorderColorOf(s, 2), styleBorderColorOf(s, 3) };
	bool anyBorder = bw[0] > 0 || bw[1] > 0 || bw[2] > 0 || bw[3] > 0;
	const float blur = styleLimit(s.shadow, 0, 96);
	const float spread = styleLimit(s.shadowSpread, -96, 96);
	bool shadow = s.shadow > 0 || (s.shadow == 0 && (s.shadowX || s.shadowY || s.shadowSpread));
	bool drop = s.filterDropEnabled > 0;
	float shadowPad = shadow && !s.insetShadow ? blur + styleMagnitude(spread) +
			styleMagnitude(s.shadowX) + styleMagnitude(s.shadowY) : 0;
	if(drop) {
		float dp = s.filterDropBlur + styleMagnitude(s.filterDropX) + styleMagnitude(s.filterDropY);
		if(dp > shadowPad) shadowPad = dp;
	}
	float pad = shadowPad;
	float smax = sx > sy ? sx : sy;
	const float ex = smax * (styleMagnitude(cs - sn * ty) * (hw + pad) +
			styleMagnitude(cs * tx - sn) * (hh + pad)) + 1 + styleMagnitude(deltaX);
	const float ey = smax * (styleMagnitude(sn + cs * ty) * (hw + pad) +
			styleMagnitude(sn * tx + cs) * (hh + pad)) + 1 + styleMagnitude(deltaY);
	grect_t clip = {0, 0, g->w, g->h};
	if(g->clip.w > 0 && g->clip.h > 0 && !grect_insect(&g->clip, &clip))
		return;
	int left = (int)styleLimit(cx - ex, clip.x, clip.x + clip.w);
	int top = (int)styleLimit(cy - ey, clip.y, clip.y + clip.h);
	int right = (int)styleLimit(cx + ex, clip.x, clip.x + clip.w);
	int bottom = (int)styleLimit(cy + ey, clip.y, clip.y + clip.h);
	int outW = right - left, outH = bottom - top;
	if(outW <= 0 || outH <= 0)
		return;
	float kx = 1 / (sx * det);
	float ky = 1 / (sy * det);
	StyleBgImage bgImage = stylePrepareBgImage(s, r.w, r.h);
	StyleMaskImage maskImage = stylePrepareMaskImage(s, r.w, r.h);
	bool useBuf = s.filterBlur > 0;
	std::vector<uint32_t> out;
	if(useBuf)
		out.assign((size_t)outW * outH, 0);
	auto paintPixel = [&](int x, int y, uint32_t color, int lx, int ly) {
		if(color == 0 || (color >> 24) == 0)
			return;
		if(useBuf) {
			uint32_t& dst = out[(size_t)(y - top) * outW + (x - left)];
			dst = styleBlendPixel(dst, color);
			return;
		}
		int mf = styleMaskFactor(maskImage, lx, ly);
		if(mf < 255) {
			int a = (int)(((color >> 24) & 0xff) * mf / 255);
			if(a <= 0) return;
			color = (color & 0x00ffffffu) | ((uint32_t)a << 24);
		}
		color = s.applyFilterColor(color, false);
		if(s.mixBlendMode >= 0) {
			uint32_t dst = graph_get_pixel(g, x, y);
			color = Style::blendPixels(dst, color, s.mixBlendMode);
			graph_set_pixel(g, x, y, color);
		}
		else
			graph_pixel(g, x, y, color);
	};
	for(int y = top; y < bottom; y++) {
		for(int x = left; x < right; x++) {
			float u = (x + .5f - cx) * cs + (y + .5f - cy) * sn;
			float v = (y + .5f - cy) * cs - (x + .5f - cx) * sn;
			float a = (u - v * tx) * kx;
			float b = (v - u * ty) * ky;
			float dist = styleBoxDistance(a, b, hw, hh, radii);
			if(dist <= 0) {
				uint32_t color = s.hasGradient() ?
					s.gradientColor((int)(a + hw), (int)(b + hh), r.w, r.h) :
					(s.hasBackground ? s.background : 0);
				if(bgImage.valid) {
					uint32_t ipx = 0;
					if(styleSampleBgImage(bgImage, (int)(a + hw), (int)(b + hh), ipx)) {
						if(s.bgBlendMode >= 0 && s.hasBackground)
							ipx = Style::blendPixels(s.background, ipx, s.bgBlendMode);
						color = styleBlendPixel(color, ipx);
					}
				}
				if(color >> 24) {
					if(f.opacity < 100)
						color = styleOp(color, f.opacity);
					paintPixel(x, y, color, (int)(a + hw), (int)(b + hh));
				}
			}
			if(shadow && ((dist <= 0) == s.insetShadow)) {
				float d = styleBoxDistance(a - s.shadowX, b - s.shadowY, hw, hh, radii);
				d = (s.insetShadow ? -d : d) - spread;
				float falloff = blur > 0 ? styleLimit(.5f - d / (2 * blur), 0, 1) : (d <= 0 ? 1 : 0);
				int opacity = (int)(f.opacity * falloff * falloff * (3 - 2 * falloff) + .5f);
				if(opacity)
					paintPixel(x, y, styleOp(s.hasShadowColor ? s.shadowColor : 0x50000000, opacity),
							(int)(a + hw), (int)(b + hh));
			}
			if(drop && dist > 0) {
				float d = styleBoxDistance(a - s.filterDropX, b - s.filterDropY, hw, hh, radii);
				float db = s.filterDropBlur;
				float falloff = db > 0 ? styleLimit(.5f - d / (2 * db), 0, 1) : (d <= 0 ? 1 : 0);
				int opacity = (int)(f.opacity * falloff * falloff * (3 - 2 * falloff) + .5f);
				if(opacity)
					paintPixel(x, y, styleOp(s.hasFilterDropColor ? s.filterDropColor : 0x80000000,
							opacity), (int)(a + hw), (int)(b + hh));
			}
			if(dist <= 0 && anyBorder) {
				float depth[4] = { b + hh, hw - a, hh - b, a + hw };
				int side = 0;
				for(int i = 1; i < 4; ++i)
					if(depth[i] < depth[side]) side = i;
				if(bw[side] > 0 && -dist < (float)bw[side])
					paintPixel(x, y, styleOp(bc[side], f.opacity), (int)(a + hw), (int)(b + hh));
			}
		}
	}
	if(useBuf) {
		int radius = (s.filterBlur + 1) / 2;
		if(radius < 1) radius = 1;
		if(radius > 24) radius = 24;
		std::vector<uint32_t> tmp(out.size());
		for(int y = 0; y < outH; ++y) {
			for(int x = 0; x < outW; ++x) {
				unsigned sa=0,sr=0,sg=0,sb=0; int cnt=0;
				for(int k = -radius; k <= radius; ++k) {
					int xx = x + k;
					if(xx < 0) xx = 0;
					if(xx >= outW) xx = outW - 1;
					uint32_t p = out[(size_t)y * outW + xx];
					sa += (p >> 24) & 0xff; sr += (p >> 16) & 0xff;
					sg += (p >> 8) & 0xff; sb += p & 0xff;
					cnt++;
				}
				tmp[(size_t)y * outW + x] = ((sa/cnt)<<24)|((sr/cnt)<<16)|((sg/cnt)<<8)|(sb/cnt);
			}
		}
		for(int y = 0; y < outH; ++y) {
			for(int x = 0; x < outW; ++x) {
				unsigned sa=0,sr=0,sg=0,sb=0; int cnt=0;
				for(int k = -radius; k <= radius; ++k) {
					int yy = y + k;
					if(yy < 0) yy = 0;
					if(yy >= outH) yy = outH - 1;
					uint32_t p = tmp[(size_t)yy * outW + x];
					sa += (p >> 24) & 0xff; sr += (p >> 16) & 0xff;
					sg += (p >> 8) & 0xff; sb += p & 0xff;
					cnt++;
				}
				uint32_t color = ((sa/cnt)<<24)|((sr/cnt)<<16)|((sg/cnt)<<8)|(sb/cnt);
				if((color >> 24) == 0) continue;
				int gx = left + x, gy = top + y;
				float u = (gx + .5f - cx) * cs + (gy + .5f - cy) * sn;
				float v = (gy + .5f - cy) * cs - (gx + .5f - cx) * sn;
				float a = (u - v * tx) * kx;
				float b = (v - u * ty) * ky;
				int mf = styleMaskFactor(maskImage, (int)(a + hw), (int)(b + hh));
				if(mf < 255) {
					int al = (int)(((color >> 24) & 0xff) * mf / 255);
					if(al <= 0) continue;
					color = (color & 0x00ffffffu) | ((uint32_t)al << 24);
				}
				color = s.applyFilterColor(color, false);
				if(s.mixBlendMode >= 0) {
					uint32_t dst = graph_get_pixel(g, gx, gy);
					color = Style::blendPixels(dst, color, s.mixBlendMode);
					graph_set_pixel(g, gx, gy, color);
				}
				else
					graph_pixel(g, gx, gy, color);
			}
		}
	}
}

void Widget::paintStyle(graph_t* g, XTheme* theme, grect_t r, bool button) {
	if(r.w <= 0 || r.h <= 0)
		return;
	const Style* sp = computedStyle();
	if(sp == NULL)
		return;
	Style s = *sp;
	if(!s.hasBackground && button) {
		s.hasBackground = true;
		s.background = disabled ? theme->basic.bgDisableColor : theme->basic.bgColor;
	}
	if(!s.hasBorderColor)
		s.borderColor = theme->basic.fgColor;
	s.hasBorderColor = true;
	if(!s.hasColor)
		s.color = disabled ? theme->basic.fgDisableColor : theme->basic.fgColor;
	s.hasColor = true;

	unsigned animMs = binding != NULL ? binding->animMs : 0;
	Style::Frame frame = s.sample(animMs, r.w, r.h);
	int opacity = s.opacity < 0 ? 100 : s.opacity;
	bool perCorner = s.radiusTL >= 0 || s.radiusTR >= 0 || s.radiusBR >= 0 || s.radiusBL >= 0;
	bool perSide = s.borderTopWidth >= 0 || s.borderRightWidth >= 0 ||
		s.borderBottomWidth >= 0 || s.borderLeftWidth >= 0 ||
		s.hasBorderTopColor || s.hasBorderRightColor ||
		s.hasBorderBottomColor || s.hasBorderLeftColor;
	bool hasDecor = s.ringWidth > 0 || s.outlineWidth > 0;
	int baseOpacity = s.opacity < 0 ? 100 : s.opacity;
	int baseScaleX = s.scaleX >= 0 ? s.scaleX : s.scale;
	int baseScaleY = s.scaleY >= 0 ? s.scaleY : s.scale;
	bool frameActive = frame.rotate != s.rotate || frame.scale != s.scale ||
		frame.scaleX != baseScaleX || frame.scaleY != baseScaleY ||
		frame.translateX != Style::resolveTranslate(s.translateX, r.w) ||
		frame.translateY != Style::resolveTranslate(s.translateY, r.h) ||
		frame.skewX != s.skewX || frame.skewY != s.skewY ||
		frame.opacity != baseOpacity;
	bool complex = s.hasGradient() || s.shadow > 0 || s.shadowX || s.shadowY ||
		s.shadowSpread || s.rotate || s.scale != 100 || s.translateX ||
		s.translateY || s.skewX || s.skewY || s.bgImage > 0 ||
		perCorner || perSide || frameActive || s.hasFilter() || s.hasBackdropFilter() ||
		s.mixBlendMode >= 0 || s.bgBlendMode >= 0 || s.maskImage > 0 ||
		s.rotateX != 0 || s.rotateY != 0 || s.originX >= 0 || s.originY >= 0 ||
		s.scaleX >= 0 || s.scaleY >= 0 || s.translateZ != 0 || s.filterDropEnabled > 0;
	if(s.hasBackdropFilter())
		styleApplyBackdrop(g, r, s);

	auto drawDecor = [&]() {
		if(!hasDecor)
			return;
		grect_t old = g->clip;
		grect_t bounds = father != NULL ? father->getRootArea(false) :
			grect_t{0, 0, g->w, g->h};
		if(father != NULL && father->hasPaintClip && !grect_insect(&bounds, &father->paintClip))
			bounds.w = 0;
		if(hasPaintClip && !grect_insect(&bounds, &paintClip))
			bounds.w = 0;
		if(bounds.w > 0 && bounds.h > 0) {
			graph_set_clip(g, bounds.x, bounds.y, bounds.w, bounds.h);
			styleDrawRingOutline(g, theme, r, s, opacity);
		}
		g->clip = old;
	};

	if(complex) {
		grect_t old = g->clip;
		grect_t bounds = father != NULL ? father->getRootArea(false) : r;
		if(father != NULL && father->hasPaintClip)
			grect_insect(&bounds, &father->paintClip);
		if(hasPaintClip)
			grect_insect(&bounds, &paintClip);
		RootWidget* root = getRoot();
		if(root != NULL && root->isPartialRepaint() && !root->isDmgFull() &&
				!grect_insect(&root->getDamage(), &bounds))
			return;
		graph_set_clip(g, bounds.x, bounds.y, bounds.w, bounds.h);
		styleBox(g, r, s, frame);
		g->clip = old;
		drawDecor();
		return;
	}
	int radius = styleNonnegative(s.radius);
	int extent = (r.w < r.h ? r.w : r.h) / 2;
	if(radius > extent) radius = extent;
	if(s.hasBackground) {
		uint32_t bg = styleOp(s.background, opacity);
		if(radius) graph_fill_round(g, r.x, r.y, r.w, r.h, radius, bg);
		else graph_fill_rect(g, r.x, r.y, r.w, r.h, bg);
	}
	if(s.borderWidth > 0 && extent > 0) {
		uint32_t c = styleOp(s.borderColor, opacity);
		int edge = s.borderWidth > extent ? extent : s.borderWidth;
		if(radius) graph_round(g, r.x, r.y, r.w, r.h, radius, edge, c);
		else for(int i = 0; i < edge; ++i)
			graph_rect(g, r.x + i, r.y + i, r.w - 2 * i, r.h - 2 * i, c);
	}
	drawDecor();
}

void Widget::paintCaption(graph_t* g, XTheme* theme, grect_t r, const char* caption) {
	if(g == NULL || theme == NULL || caption == NULL)
		return;
	const Style* sp = computedStyle();
	if(sp == NULL)
		return;
	Style s = *sp;
	unsigned animMs = binding != NULL ? binding->animMs : 0;
	Style::Frame f = s.sample(animMs, r.w, r.h);
	int w = (int)((int64_t)r.w * f.scaleX / 100);
	int h = (int)((int64_t)r.h * f.scaleY / 100);
	r.x += f.translateX + (r.w - w) / 2;
	r.y += f.translateY + (r.h - h) / 2;
	r.w = w;
	r.h = h;
	int bT = styleBorderWidthOf(s, 0);
	int bR = styleBorderWidthOf(s, 1);
	int bB = styleBorderWidthOf(s, 2);
	int bL = styleBorderWidthOf(s, 3);
	int left = styleNonnegative(s.paddingLeft) + bL;
	int right = styleNonnegative(s.paddingRight) + bR;
	int top = styleNonnegative(s.paddingTop) + bT;
	int bottom = styleNonnegative(s.paddingBottom) + bB;
	r.x += left;
	r.y += top;
	r.w -= left + right;
	r.h -= top + bottom;
	if(r.w <= 0 || r.h <= 0)
		return;
	int fscale = f.scaleX < f.scaleY ? f.scaleX : f.scaleY;
	int size = (int)styleLimit((s.fontSize > 0 ? s.fontSize : theme->basic.fontSize) * fscale / 100, 1, 128);
	Style ts = s;
	ts.fontSize = size;
	int align = FONT_ALIGN_V_CENTER | (s.textAlign == Style::Start ? FONT_ALIGN_LEFT :
		s.textAlign == Style::End ? FONT_ALIGN_RIGHT : FONT_ALIGN_H_CENTER);
	uint32_t color = s.hasColor ? s.color : (disabled ? theme->basic.fgDisableColor : theme->basic.fgColor);
	if(s.opacity >= 0 && s.opacity < 100)
		color = styleOp(color, s.opacity);
	color = styleOp(color, f.opacity);
	drawStyledText(g, theme, r, caption, &ts, (uint32_t)align, color, disabled);
}

}
