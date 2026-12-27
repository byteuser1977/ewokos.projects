#include "Win98WM.h"
#include <graph/graph_ex.h>
#include <x++/X.h>
#include <x/x.h>
#include <stdlib.h>
#include <string.h>

using namespace Ewok;

/*Windows 98 appearance. The silver face below is the SAME value the x server
  theme (usr/x/themes/win98/x/theme.json) uses for "bg_color", so the window
  chrome and the client widgets share one identical base colour.

  The window edge and the three caption buttons are drawn with the authentic
  Win98 raised bevel (DrawEdge BDR_RAISEDOUTER|BDR_RAISEDINNER): a two-step 3D
  edge, white outer top/left + black outer bottom/right, then light-gray inner
  top/left + gray inner bottom/right, over the silver face. That two-tone edge
  is what gives the border its depth; a single highlight line reads flat. The
  frame ring and the caption buttons stroke the SAME win98Edge() primitive so
  their 3D feel is identical. Caption buttons are SQUARE. Square corners, no
  shadow. Caption bar: horizontal gradient navy->blue (focused) /
  gray->light-gray (unfocused), a small app glyph and a left-aligned title.*/
#define WIN98_FACE        0xffc0c0c0   /* classic silver button face          */
#define WIN98_HILITE      0xffffffff   /* raised bevel outer top/left (white) */
#define WIN98_SHADOW      0xff000000   /* raised bevel outer bottom/right     */
#define WIN98_LIGHT       0xffdfdfdf   /* raised bevel inner top/left         */
#define WIN98_GRAY        0xff808080   /* raised bevel inner bottom/right     */
#define WIN98_DESKTOP     0xff008080   /* classic teal desktop                */
#define WIN98_TITLE_L     0xff000080   /* active caption gradient left (navy) */
#define WIN98_TITLE_R     0xff1084d0   /* active caption gradient right       */
#define WIN98_INACT_L     0xff808080   /* inactive caption gradient left      */
#define WIN98_INACT_R     0xffb5b5b5   /* inactive caption gradient right     */
#define WIN98_TITLE_FG    0xffffffff   /* active caption text (white)         */
#define WIN98_INACT_FG    0xffc0c0c0   /* inactive caption text (silver)      */
#define WIN98_GLYPH       0xff000000   /* caption button glyphs (black)       */

/*logical (1x) metrics measured on the reference, scaled by the HiDPI factor*/
#define WIN98_FRAME_W     4
#define WIN98_TITLE_H     20
#define WIN98_BTN_W       16   /* caption button width  (square) */
#define WIN98_BTN_H       16   /* caption button height (square) */
#define WIN98_BTN_GAP     2    /* gap between caption buttons */
#define WIN98_BTN_PAD     2    /* right inset from the inner frame edge */
#define WIN98_GROW_SIDE   16   /* sizing grip corner span */

static inline int hs(int v) { return X::hidpiSize(v); }

static uint32_t mixc(uint32_t a, uint32_t b, int t) { /*t: 0..256 toward b*/
	uint32_t r = 0;
	for(int shift = 16; shift >= 0; shift -= 8) {
		int va = (a >> shift) & 0xff;
		int vb = (b >> shift) & 0xff;
		int v = va + (vb - va) * t / 256;
		r |= ((uint32_t)v << shift);
	}
	return 0xff000000 | r;
}

static void putClipped(graph_t* g, int x, int y, uint32_t c) {
	if(x < 0 || y < 0 || x >= g->w || y >= g->h)
		return;
	if(g->clip.w > 0 && g->clip.h > 0) {
		if(x < g->clip.x || y < g->clip.y ||
				x >= g->clip.x + g->clip.w || y >= g->clip.y + g->clip.h)
			return;
	}
	g->buffer[(uint32_t)y * g->w + x] = c;
}

/*The bevel highlight/shadow for the current theme face, read back through the
  SAME graph_get_3d_color() the widgets use. Keeping this in one place is what
  makes the window chrome and the client widgets bevel identically.*/
static void win98Bevel(uint32_t face, uint32_t* bright, uint32_t* dark) {
	graph_get_3d_color(face, dark, bright);
}

/*The authentic Win98 two-step 3D edge (DrawEdge raised/sunken). Strokes a
  border 2 logical px thick: an outer ring then an inner ring, each bright on
  top/left and dark on bottom/right for "raised", reversed for "sunken"
  (pressed). Bands are t physical px thick so the bevel scales with HiDPI.
  Top/left bands are laid first, bottom/right after, so the top-left corner
  takes the highlight and the bottom-right corner takes the shadow - the same
  corner convention as graph_box_3d. Used by BOTH the window frame and the
  caption buttons so their depth is identical.*/
static void win98Edge(graph_t* g, int x, int y, int w, int h, bool raised) {
	int t = hs(1);
	if(t < 1) t = 1;
	if(w < 4*t || h < 4*t)
		return;
	uint32_t o_tl = raised ? WIN98_HILITE : WIN98_GRAY;
	uint32_t o_br = raised ? WIN98_SHADOW : WIN98_HILITE;
	uint32_t i_tl = raised ? WIN98_LIGHT  : WIN98_SHADOW;
	uint32_t i_br = raised ? WIN98_GRAY   : WIN98_LIGHT;
	/*outer ring*/
	graph_fill_rect(g, x, y, w, t, o_tl);
	graph_fill_rect(g, x, y, t, h, o_tl);
	graph_fill_rect(g, x, y+h-t, w, t, o_br);
	graph_fill_rect(g, x+w-t, y, t, h, o_br);
	/*inner ring*/
	graph_fill_rect(g, x+t, y+t, w-2*t, t, i_tl);
	graph_fill_rect(g, x+t, y+t, t, h-2*t, i_tl);
	graph_fill_rect(g, x+t, y+h-2*t, w-2*t, t, i_br);
	graph_fill_rect(g, x+w-2*t, y+t, t, h-2*t, i_br);
}

/*Caption button geometry shared by get* and draw*: the three buttons sit at
  the top-right, vertically centred in the caption band. Order left->right is
  minimize, maximize, close; close is flush to the right pad. kind: 0 min,
  1 max, 2 close.*/
static void win98ButtonRect(xinfo_t* info, const xwm_theme_t* theme,
		int kind, grect_t* r) {
	int frameW = ((info->style & XWIN_STYLE_NO_FRAME) != 0 ||
			info->state == XWIN_STATE_MAX) ? 0 : (int)theme->frameW;
	int shadow = ((info->style & XWIN_STYLE_NO_FRAME) != 0 ||
			info->state == XWIN_STATE_MAX) ? 0 : (int)theme->shadow;
	int bw = hs(WIN98_BTN_W), bh = hs(WIN98_BTN_H);
	int gap = hs(WIN98_BTN_GAP), pad = hs(WIN98_BTN_PAD);
	int titleH = (int)theme->titleH;
	if(bh > titleH - hs(2)) bh = titleH - hs(2);
	if(bh < hs(4)) bh = hs(4);
	int right = info->winr.w - frameW - shadow - pad;
	/*close(2) rightmost, max(1) one slot left, min(0) two slots left*/
	r->x = right - bw - (2 - kind) * (bw + gap);
	r->y = frameW + (titleH - bh) / 2;
	r->w = bw;
	r->h = bh;
}

/*A Win98 caption button: a SQUARE silver face carrying the same two-step 3D
  raised bevel as the window frame (win98Edge), pressed swaps to the sunken
  edge. The black glyph is offset one pixel when pressed so it tracks the
  sunken face. kind: 0 minimize, 1 maximize/restore, 2 close.*/
static void win98Button(graph_t* g, grect_t* r, uint32_t face,
		bool pressed, int kind, bool maximized) {
	int t = hs(1);
	if(t < 1) t = 1;

	graph_fill_rect(g, r->x, r->y, r->w, r->h, face);
	win98Edge(g, r->x, r->y, r->w, r->h, !pressed);

	int off = pressed ? t : 0;
	int cx = r->x + off, cy = r->y + off;
	int w = r->w, h = r->h;
	uint32_t gc = WIN98_GLYPH;

	if(kind == 0) {
		/*minimize: a short thick bar low in the button*/
		int bw = w * 6 / 16;
		if(bw < 2*t) bw = 2*t;
		graph_fill_rect(g, cx + (w - bw)/2 - t, cy + h - 4*t, bw, 2*t, gc);
	}
	else if(kind == 1) {
		/*maximize: a hollow rectangle with a thick top (a tiny window);
		  restore (when maximized) draws two overlapping rectangles*/
		int mx = cx + 3*t, my = cy + 3*t;
		int mw = w - 6*t, mh = h - 6*t;
		if(mw < 4*t || mh < 4*t)
			return;
		if(maximized) {
			/*back rectangle (upper-right)*/
			int bx = mx + 2*t, by = my - t;
			graph_fill_rect(g, bx, by, mw, t, gc);
			graph_fill_rect(g, bx, by, t, mh, gc);
			graph_fill_rect(g, bx + mw - t, by, t, mh, gc);
			graph_fill_rect(g, bx, by + mh - t, mw, t, gc);
			/*front rectangle (lower-left), face-filled to occlude*/
			int fx = mx - t, fy = my + 2*t;
			graph_fill_rect(g, fx, fy, mw, mh, face);
			graph_fill_rect(g, fx, fy, mw, 2*t, gc);
			graph_fill_rect(g, fx, fy, t, mh, gc);
			graph_fill_rect(g, fx + mw - t, fy, t, mh, gc);
			graph_fill_rect(g, fx, fy + mh - t, mw, t, gc);
		}
		else {
			graph_fill_rect(g, mx, my, mw, 2*t, gc);   /* thick caption */
			graph_fill_rect(g, mx, my, t, mh, gc);
			graph_fill_rect(g, mx + mw - t, my, t, mh, gc);
			graph_fill_rect(g, mx, my + mh - t, mw, t, gc);
		}
	}
	else {
		/*close: an X stroked as two diagonals of t-thick blocks*/
		int x0 = cx + 4*t, y0 = cy + 4*t;
		int x1 = cx + w - 5*t, y1 = cy + h - 5*t;
		int steps = (x1 - x0) / t;
		if(steps < 1) steps = 1;
		for(int i = 0; i <= steps; i++) {
			int px = x0 + i * t;
			int py = y0 + (y1 - y0) * i / steps;
			int qy = y1 - (y1 - y0) * i / steps;
			graph_fill_rect(g, px, py, t, t, gc);
			graph_fill_rect(g, px, qy, t, t, gc);
		}
	}
}

void Win98WM::getColor(uint32_t *fg, uint32_t* bg, bool top) {
	*fg = top ? WIN98_TITLE_FG : WIN98_INACT_FG;
	*bg = xwm.theme.frameBGColor;
}

void Win98WM::updateTheme(bool loadFromX) {
	XWM::updateTheme(loadFromX);
	/*Win98 keeps square corners and no drop shadow regardless of config*/
	xwm.theme.round = 0;
	xwm.theme.shadow = 0;
}

/*Solid classic teal desktop, no pattern*/
graph_t* Win98WM::genDesktopPattern(void) {
	return NULL;
}

void Win98WM::getClose(xinfo_t* info, grect_t* rect) {
	win98ButtonRect(info, &xwm.theme, 2, rect);
}

void Win98WM::getMax(xinfo_t* info, grect_t* rect) {
	win98ButtonRect(info, &xwm.theme, 1, rect);
}

void Win98WM::getMin(xinfo_t* info, grect_t* rect) {
	win98ButtonRect(info, &xwm.theme, 0, rect);
}

void Win98WM::getResize(xinfo_t* info, grect_t* rect) {
	int frameW = ((info->style & XWIN_STYLE_NO_FRAME) != 0 ||
			info->state == XWIN_STATE_MAX) ? 0 : (int)xwm.theme.frameW;
	int shadow = ((info->style & XWIN_STYLE_NO_FRAME) != 0 ||
			info->state == XWIN_STATE_MAX) ? 0 : (int)xwm.theme.shadow;
	int rszW = hs(WIN98_GROW_SIDE);
	rect->x = info->winr.w - rszW - frameW - shadow;
	rect->y = info->winr.h - rszW - frameW - shadow;
	rect->w = rszW + frameW;
	rect->h = rszW + frameW;
}

void Win98WM::drawDragFrame(graph_t* g, grect_t* r) {
	int wd = hs(1);
	if(wd < 1) wd = 1;
	graph_frame(g, r->x-wd, r->y-wd,
			r->w+wd*2, r->h+wd*2, wd, 0xff808080, false);
}

/*The sizing grip: three embossed diagonal ridges in the bottom-right corner,
  each a dark stroke with a bright highlight one row below - the same raised
  bevel language as the frame. Only the bottom-right corner is marked; the
  mirrored bottom-left dispatch is skipped, and unfocused windows hide it.*/
void Win98WM::drawResize(graph_t* g, xinfo_t* info, grect_t* r, bool top) {
	if(!top)
		return;
	if(r->x + r->w/2 < info->winr.w/2)
		return;
	int t = hs(1);
	if(t < 1) t = 1;
	uint32_t bright, dark;
	win98Bevel(xwm.theme.frameBGColor, &bright, &dark);
	int shadow = (int)xwm.theme.shadow;
	int W = info->winr.w - shadow;
	int H = info->winr.h - shadow;
	int m = hs(3);
	int gap = hs(4);
	for(int i = 1; i <= 3; i++) {
		int s = i * gap;
		for(int k = 0; k <= s; k += t) {
			int x = W - m - k, y = H - m - (s - k);
			for(int wy = 0; wy < t; wy++)
				for(int wx = 0; wx < t; wx++)
					putClipped(g, x+wx, y+wy, dark);
			for(int wx = 0; wx < t; wx++)
				putClipped(g, x+wx, y+t, bright);
		}
	}
}

void Win98WM::drawClose(graph_t* g, xinfo_t* info, grect_t* r, bool top) {
	win98Button(g, r, xwm.theme.frameBGColor,
			top && xwm.pressed == XWM_PRESS_CLOSE, 2,
			info->state == XWIN_STATE_MAX);
}

void Win98WM::drawMin(graph_t* g, xinfo_t* info, grect_t* r, bool top) {
	win98Button(g, r, xwm.theme.frameBGColor,
			top && xwm.pressed == XWM_PRESS_MIN, 0,
			info->state == XWIN_STATE_MAX);
}

void Win98WM::drawMax(graph_t* g, xinfo_t* info, grect_t* r, bool top) {
	win98Button(g, r, xwm.theme.frameBGColor,
			top && xwm.pressed == XWM_PRESS_MAX, 1,
			info->state == XWIN_STATE_MAX);
}

void Win98WM::drawFrame(graph_t* desktop_g, graph_t* frame_g, graph_t* ws_g,
		xinfo_t* info, grect_t* r, bool top) {
	(void)desktop_g; (void)ws_g; (void)top;
	if((info->style & XWIN_STYLE_NO_FRAME) != 0)
		return;
	int fw = (int)xwm.theme.frameW;
	if(fw < 1 || r->w <= fw*2 || r->h <= fw*2)
		return;
	uint32_t face = xwm.theme.frameBGColor;

	/*flat silver ring*/
	graph_fill_rect(frame_g, r->x, r->y, r->w, fw, face);
	graph_fill_rect(frame_g, r->x, r->y+r->h-fw, r->w, fw, face);
	graph_fill_rect(frame_g, r->x, r->y+fw, fw, r->h-fw*2, face);
	graph_fill_rect(frame_g, r->x+r->w-fw, r->y+fw, fw, r->h-fw*2, face);

	/*authentic Win98 raised 3D edge: the same two-step win98Edge bevel the
	  caption buttons use (white/black outer + light/gray inner), so the window
	  border has real depth and matches the buttons exactly. The client well's
	  own sunken edge is drawn by the app widgets, not here.*/
	win98Edge(frame_g, r->x, r->y, r->w, r->h, true);
}

void Win98WM::drawTitle(graph_t* desktop_g, graph_t* g, xinfo_t* info,
		grect_t* r, bool top) {
	(void)desktop_g;
	int t = hs(1);
	if(t < 1) t = 1;
	bool pressed = (xwm.pressed == XWM_PRESS_TITLE);

	/*horizontal caption gradient, left->right. Focused navy->blue, unfocused
	  gray->light-gray. A pressed caption darkens slightly for feedback.*/
	uint32_t cl = top ? WIN98_TITLE_L : WIN98_INACT_L;
	uint32_t cr = top ? WIN98_TITLE_R : WIN98_INACT_R;
	int span = r->w > t ? r->w - t : 1;
	for(int xx = r->x; xx < r->x + r->w; xx += t) {
		int f = (xx - r->x) * 256 / span;
		uint32_t c = mixc(cl, cr, f);
		if(pressed)
			c = mixc(c, 0xff000000, 40);
		graph_fill_rect(g, xx, r->y, t, r->h, c);
	}

	/*small application glyph at the left: a tiny Win98 window (silver body,
	  navy caption stripe) standing in for the app icon, vertically centred*/
	int is = r->h - 4*t;
	if(is > hs(16)) is = hs(16);
	if(is < 4*t) is = 4*t;
	int ix = r->x + 2*t;
	int iy = r->y + (r->h - is)/2;
	uint32_t bright, dark;
	win98Bevel(xwm.theme.frameBGColor, &bright, &dark);
	graph_fill_rect(g, ix, iy, is, is, 0xffffffff);
	graph_box_3d(g, ix, iy, is, is, bright, dark);
	int capH = is * 3 / 10;
	if(capH < t) capH = t;
	graph_fill_rect(g, ix+t, iy+t, is-2*t, capH, top ? WIN98_TITLE_L : WIN98_INACT_L);

	/*left-aligned title after the glyph, clipped so a long title never runs
	  under the caption buttons*/
	grect_t btn;
	win98ButtonRect(info, &xwm.theme, 0, &btn); /*minimize = leftmost button*/
	int textX = ix + is + 3*t;
	int rightLim = btn.x - 2*t;
	int avail = rightLim - textX;
	if(avail <= 0)
		return;
	uint32_t fg = top ? WIN98_TITLE_FG : WIN98_INACT_FG;
	grect_t savedClip = g->clip;
	grect_t bounds = {0, 0, g->w, g->h};
	grect_t clip = {textX, r->y, avail, r->h};
	if(grect_insect(&bounds, &clip)) {
		if(savedClip.w > 0 && savedClip.h > 0)
			grect_insect(&savedClip, &clip);
		g->clip = clip;
	}
	graph_draw_text_font_align(g, textX, r->y, avail, r->h,
			info->title, font, xwm.theme.fontSize, fg,
			FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
	g->clip = savedClip;
}

Win98WM::~Win98WM(void) {
}

Win98WM::Win98WM(void) {
	xwm.theme.desktopBGColor = WIN98_DESKTOP;
	xwm.theme.desktopFGColor = WIN98_DESKTOP;
	xwm.theme.frameBGColor = WIN98_FACE;
	xwm.theme.frameFGColor = WIN98_GLYPH;
	xwm.theme.frameW = WIN98_FRAME_W;
	xwm.theme.titleH = WIN98_TITLE_H;
	xwm.theme.shadow = 0;
	xwm.theme.round = 0;
	xwm.theme.bgEffect = BG_EFFECT_NONE;
	/*frameAlpha keeps the client pixels in frame_g so the sizing grip can sit
	  over the content corner; with round/shadow at 0 the ring stays opaque*/
	xwm.theme.frameAlpha = true;
}