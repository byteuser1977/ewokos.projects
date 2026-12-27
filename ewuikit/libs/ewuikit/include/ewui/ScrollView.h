#ifndef WIDGET_SCROLLVIEW_HH
#define WIDGET_SCROLLVIEW_HH

#include <ewui/Container.h>
#include <x++/X.h>

namespace Ewok {

/* Scrollable viewport with clipped content, wheel/drag scrolling and a
 * draggable scrollbar. Set the content widget with setContent() and its
 * total height with setContentHeight() (e.g. when accordions expand). */
class ScrollView: public Container {
	static const int32_t SCROLLBAR_SPACE = 14;
	static const int32_t SCROLLBAR_INSET = 4;
	Widget* content;
	int32_t contentHeight;
	int32_t scrollY;
	int32_t scrollStep;
	bool laying;
	bool barDrag;
	bool contentDrag;
	int32_t barGrab;
	int32_t dragStartY;
	int32_t dragStartScroll;

	int32_t maxScroll() const {
		return contentHeight > area.h ? contentHeight - area.h : 0;
	}
	int32_t insetPx() const { return X::hidpiSize(SCROLLBAR_INSET); }
	int32_t barSpace() const { return X::hidpiSize(SCROLLBAR_SPACE); }
	int32_t trackH() const { return area.h - insetPx() * 2; }
	int32_t thumbH() const {
		int32_t th = trackH();
		if(contentHeight <= 0 || th <= 0)
			return 0;
		th = (int32_t)((int64_t)th * area.h / contentHeight);
		if(th < X::hidpiSize(32))
			th = X::hidpiSize(32);
		if(th > trackH())
			th = trackH();
		return th;
	}
	int32_t thumbY() const {
		int32_t maxS = maxScroll();
		if(maxS <= 0)
			return insetPx();
		int32_t span = trackH() - thumbH();
		if(span < 0)
			span = 0;
		return insetPx() + (int32_t)((int64_t)span * scrollY / maxS);
	}
	void applyScroll() {
		RootWidget* root = getRoot();
		if(root != NULL)
			root->markFull();
		else
			update();
	}
	void barMove(int32_t localY) {
		int32_t maxS = maxScroll();
		int32_t span = trackH() - thumbH();
		if(span <= 0 || maxS <= 0)
			return;
		int32_t ty = localY - insetPx() - barGrab;
		if(ty < 0)
			ty = 0;
		if(ty > span)
			ty = span;
		scrollTo((int32_t)((int64_t)ty * maxS / span));
	}
public:
	ScrollView(): content(NULL), contentHeight(0), scrollY(0), scrollStep(X::hidpiSize(56)),
			laying(false), barDrag(false), contentDrag(false), barGrab(0),
			dragStartY(0), dragStartScroll(0) {
		setType(Container::FIXED);
		setClipChildren(true);
	}

	void clearContent() {
		Container::clear();
		content = NULL;
		scrollY = 0;
		contentHeight = 0;
		barDrag = false;
		contentDrag = false;
	}

	void setContent(Widget* w) {
		content = w;
		if(w != NULL)
			Container::add(w);
		layout();
	}

	/* Content height is specified in logical pixels and scaled for HiDPI. */
	void setContentHeight(int32_t h) {
		if(h < 0)
			h = 0;
		contentHeight = X::hidpiSize(h);
		if(scrollY > maxScroll())
			scrollY = maxScroll();
		layout();
		applyScroll();
	}

	void scrollTo(int32_t y) {
		int32_t maxS = maxScroll();
		if(y < 0)
			y = 0;
		if(y > maxS)
			y = maxS;
		if(y == scrollY)
			return;
		scrollY = y;
		if(content != NULL && !laying) {
			laying = true;
			content->moveTo(0, -scrollY);
			laying = false;
		}
		applyScroll();
	}

	void scrollBy(int32_t dy) { scrollTo(scrollY + dy); }

	/* Snap to the nearest snap-marked child after dragging, honouring
	   scroll-snap-type / scroll-snap-align and scroll-padding-*. */
	void snapScroll() {
		const Style* p = hasStyle() ? computedStyle() : NULL;
		if(p == NULL || (p->scrollSnapType != 2 && p->scrollSnapType != 3))
			return;
		if(content == NULL || !content->isContainer())
			return;
		Container* cc = (Container*)content;
		int padTop = p->scrollPaddingTop >= 0 ? p->scrollPaddingTop : 0;
		int padBottom = p->scrollPaddingBottom >= 0 ? p->scrollPaddingBottom : 0;
		int best = -1;
		int bestDist = 100000000;
		for(Widget* ch = cc->getChildren(); ch != NULL; ch = ch->getNext()) {
			if(!ch->isVisible() || !ch->hasStyle())
				continue;
			const Style* cs = ch->computedStyle();
			if(cs == NULL || cs->scrollSnapAlign <= 0)
				continue;
			int target = scrollY;
			grect_t ca = ch->getArea();
			int top = ca.y;
			int bottom = top + ca.h;
			if(cs->scrollSnapAlign == 1)
				target = top - padTop;
			else if(cs->scrollSnapAlign == 2)
				target = bottom + padBottom - area.h;
			else if(cs->scrollSnapAlign == 3)
				target = top + ca.h / 2 - area.h / 2;
			int dist = target - scrollY;
			if(dist < 0) dist = -dist;
			if(dist < bestDist) {
				bestDist = dist;
				best = target;
			}
		}
		if(best < 0)
			return;
		if(p->scrollSnapStrictness == 0 && bestDist > area.h / 4)
			return;
		scrollTo(best);
	}

protected:
	void onLayout() override {
		if(content == NULL || laying || area.w <= 0 || area.h <= 0)
			return;
		if(scrollY > maxScroll())
			scrollY = maxScroll();
		if(scrollY < 0)
			scrollY = 0;
		int32_t cw = area.w - barSpace();
		if(cw < 0)
			cw = 0;
		laying = true;
		content->setArea(0, -scrollY, cw, contentHeight);
		laying = false;
	}

	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) override {
		if(hasStyle())
			paintStyle(g, theme, r, false);
		if(maxScroll() <= 0 || area.h <= 0)
			return;
		const Style* sv = hasStyle() ? computedStyle() : NULL;
		int32_t barW = 6;
		uint32_t trackColor = 0xffe2e8f0;
		uint32_t thumbColor = 0xff94a3b8;
		barW = X::hidpiSize(barW);
		if(sv != NULL) {
			if(sv->scrollbarWidth == 1)
				barW = X::hidpiSize(4);
			if(sv->hasScrollbarColor) {
				if((sv->scrollbarColorThumb >> 24) != 0)
					thumbColor = sv->scrollbarColorThumb;
				if((sv->scrollbarColorTrack >> 24) != 0)
					trackColor = sv->scrollbarColorTrack;
			}
		}
		int32_t bx = r.x + r.w - barW - insetPx();
		int32_t th = trackH();
		int32_t hh = thumbH();
		if(th <= 0 || hh <= 0)
			return;
		graph_fill_round(g, bx, r.y + insetPx(), barW, th, barW / 2, trackColor);
		graph_fill_round(g, bx, r.y + thumbY(), barW, hh, barW / 2, thumbColor);
	}

	bool onEvent(xevent_t* ev) override {
		if(ev->type == XEVT_MOUSE) {
			gpos_t lp = getInsidePos(ev->value.mouse.x, ev->value.mouse.y);
			bool inside = (lp.x >= 0 && lp.x < area.w && lp.y >= 0 && lp.y < area.h);
			if(inside) {
				int32_t button = ev->value.mouse.button;
				if(ev->state == MOUSE_STATE_MOVE &&
						(button == MOUSE_BUTTON_SCROLL_UP || button == MOUSE_BUTTON_SCROLL_DOWN)) {
					scrollBy(button == MOUSE_BUTTON_SCROLL_UP ? -scrollStep : scrollStep);
					return true;
				}
				if(barDrag) {
					if(ev->state == MOUSE_STATE_DRAG) {
						barMove(lp.y);
						return true;
					}
					if(ev->state == MOUSE_STATE_UP || ev->state == MOUSE_STATE_CLICK) {
						barDrag = false;
						return true;
					}
				}
				if(contentDrag) {
					if(ev->state == MOUSE_STATE_DRAG) {
						scrollTo(dragStartScroll - (lp.y - dragStartY));
						return true;
					}
					if(ev->state == MOUSE_STATE_UP || ev->state == MOUSE_STATE_CLICK) {
						contentDrag = false;
						snapScroll();
						applyScroll();
						return true;
					}
				}
				if(ev->state == MOUSE_STATE_DOWN && maxScroll() > 0 &&
						lp.x >= area.w - barSpace()) {
					int32_t py = thumbY();
					int32_t hh = thumbH();
					barDrag = true;
					if(lp.y >= py && lp.y < py + hh)
						barGrab = lp.y - py;
					else {
						barGrab = hh / 2;
						barMove(lp.y);
					}
					return true;
				}
			}
			bool ret = Container::onEvent(ev);
			if(inside && ev->state == MOUSE_STATE_DOWN && !ret && maxScroll() > 0) {
				contentDrag = true;
				dragStartY = lp.y;
				dragStartScroll = scrollY;
			}
			return ret;
		}
		return Container::onEvent(ev);
	}
};

}

#endif
