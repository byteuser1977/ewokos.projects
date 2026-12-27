#ifndef EWUIKIT_INTERNAL_HH
#define EWUIKIT_INTERNAL_HH

#include <ewui/Kit.h>
#include <ewui/FontDraw.h>
#include <ewui/ControlUtil.h>
#include <ewui/RootWidget.h>
#include <ewui/WidgetWin.h>
#include <x++/X.h>
#include <x++/XTheme.h>
#include <graph/graph.h>
#include <font/font.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <utility>
#include <math.h>
#include <map>

namespace Ewok {
namespace Kit {

static const uint32_t C_TEXT = 0xff0f172a;
static const uint32_t C_BODY = 0xff1e293b;
static const uint32_t C_MUTED = 0xff64748b;
static const uint32_t C_FAINT = 0xff94a3b8;
static const uint32_t C_LINE = 0xffe2e8f0;
static const uint32_t C_SURFACE = 0xffffffff;
static const uint32_t C_SOFT = 0xfff1f5f9;
static const uint32_t C_SOFT2 = 0xfff8fafc;
static const uint32_t C_INDIGO = 0xff6366f1;
static const uint32_t C_INDIGO_D = 0xff4338ca;
static const uint32_t C_INDIGO_L = 0xffeef2ff;
static const uint32_t C_SKY = 0xff0ea5e9;
static const uint32_t C_SKY_L = 0xffe0f2fe;
static const uint32_t C_EMERALD = 0xff10b981;
static const uint32_t C_EMERALD_D = 0xff047857;
static const uint32_t C_EMERALD_L = 0xffecfdf5;
static const uint32_t C_AMBER = 0xfff59e0b;
static const uint32_t C_AMBER_D = 0xffb45309;
static const uint32_t C_AMBER_L = 0xfffffbeb;
static const uint32_t C_ROSE = 0xfff43f5e;
static const uint32_t C_ROSE_D = 0xffbe123c;
static const uint32_t C_ROSE_L = 0xfffff1f2;
static const uint32_t C_VIOLET = 0xff8b5cf6;

/* ------------------------------------------------------------------ */
/* HiDPI logical coordinate layer                                      */
/*                                                                    */
/* EWUI Kit components paint in logical pixels (the same constants    */
/* used in the original 1x design). Widget rects and child areas are  */
/* physical pixels; onRepaint converts r to logical coordinates and   */
/* the drawing primitives below scale them back to device pixels via  */
/* X::hidpiSize(). Mouse positions and hit areas use logical units    */
/* as well.                                                            */
/* ------------------------------------------------------------------ */
inline int kitPx(int v) {
	return X::hidpiSize(v);
}

inline int kitLogical(int v) {
	float ratio = x_hidpi_ratio();
	if(!(ratio > 0.0f) || ratio == 1.0f)
		return v;
	float f = (float)v / ratio;
	return (int)(f >= 0 ? f + 0.5f : f - 0.5f);
}

inline grect_t kitLogicalRect(const grect_t& r) {
	grect_t out;
	out.x = kitLogical(r.x);
	out.y = kitLogical(r.y);
	out.w = kitLogical(r.w);
	out.h = kitLogical(r.h);
	return out;
}

/* Style font sizes are resolved to device pixels by Style::resolve(); Kit
   drawing works in logical pixels, so convert styled sizes back. */
inline int kitFontSize(const Style* s, int fallback) {
	if(s != NULL && s->fontSize > 0)
		return kitLogical(s->fontSize);
	return fallback;
}

inline void kitGraphFillRect(graph_t* g, int32_t x, int32_t y, int32_t w, int32_t h, uint32_t color) {
	graph_fill_rect(g, kitPx(x), kitPx(y), kitPx(w), kitPx(h), color);
}

inline void kitGraphSetClip(graph_t* g, int x, int y, int w, int h) {
	graph_set_clip(g, kitPx(x), kitPx(y), kitPx(w), kitPx(h));
}

inline void kitGraphWLine(graph_t* g, int32_t x1, int32_t y1, int32_t x2, int32_t y2,
		uint32_t w, uint32_t color) {
	uint32_t tw = (uint32_t)(w > 0 ? kitPx((int)w) : 1);
	if(tw < 1) tw = 1;
	graph_wline(g, kitPx(x1), kitPx(y1), kitPx(x2), kitPx(y2), tw, color);
}

inline void kitGraphFillCircle(graph_t* g, int32_t x, int32_t y, int32_t radius, uint32_t color) {
	graph_fill_circle(g, kitPx(x), kitPx(y), kitPx(radius), color);
}

inline void kitGraphArc(graph_t* g, int32_t x, int32_t y, int32_t radius, int32_t rw,
		float start_angle, float end_angle, uint32_t color) {
	int trw = rw > 0 ? kitPx(rw) : 1;
	if(trw < 1) trw = 1;
	graph_arc(g, kitPx(x), kitPx(y), kitPx(radius), trw, start_angle, end_angle, color);
}

inline void kitGraphPixelArgbRaw(graph_t* g, int32_t x, int32_t y,
		uint8_t a, uint8_t r, uint8_t gr, uint8_t b) {
	graph_pixel_argb_raw(g, kitPx(x), kitPx(y), a, r, gr, b);
}

inline void kitGraphDrawUnicodeFontEx(graph_t* g, int32_t x, int32_t y, uint32_t c,
		font_t* font, uint32_t size, uint32_t color, int bold, int italic,
		uint32_t* w, uint32_t* h) {
	uint32_t devW = 0, devH = 0;
	graph_draw_unicode_font_ex(g, kitPx(x), kitPx(y), c, font,
			(uint32_t)(size > 0 ? kitPx((int)size) : 0), color, bold, italic,
			w != NULL ? &devW : NULL, h != NULL ? &devH : NULL);
	if(w != NULL) *w = (uint32_t)(kitLogical((int)devW) > 0 ? kitLogical((int)devW) : 0);
	if(h != NULL) *h = (uint32_t)(kitLogical((int)devH) > 0 ? kitLogical((int)devH) : 0);
}

inline void kitFillRound(graph_t* g, int x, int y, int w, int h, int radius, uint32_t color) {
	ControlUtil::fillRound(g, kitPx(x), kitPx(y), kitPx(w), kitPx(h), kitPx(radius), color);
}

inline void kitStrokeRound(graph_t* g, int x, int y, int w, int h, int radius, int th, uint32_t color) {
	int tt = th > 0 ? kitPx(th) : 1;
	if(tt < 1) tt = 1;
	ControlUtil::contourRound(g, kitPx(x), kitPx(y), kitPx(w), kitPx(h), kitPx(radius), tt, color);
}

/* Logical-event helpers: convert an event's physical widget-local position
   to logical coordinates and expose the logical widget size. */
inline gpos_t kitInsidePos(Widget* w, xevent_t* ev) {
	gpos_t p = w->getInsidePos(ev->value.mouse.x, ev->value.mouse.y);
	p.x = kitLogical(p.x);
	p.y = kitLogical(p.y);
	return p;
}

#define graph_fill_rect kitGraphFillRect
#define graph_set_clip kitGraphSetClip
#define graph_wline kitGraphWLine
#define graph_fill_circle kitGraphFillCircle
#define graph_arc kitGraphArc
#define graph_pixel_argb_raw kitGraphPixelArgbRaw
#define graph_draw_unicode_font_ex kitGraphDrawUnicodeFontEx

struct Metrics {
	int ascent;
	int descent;
	int height;
};

/* UTF-8 decode: returns the number of bytes consumed (0 at end of string). */
inline int utf8Decode(const char* s, uint32_t& cp) {
	const unsigned char* p = (const unsigned char*)s;
	if(p == NULL || p[0] == 0) {
		cp = 0;
		return 0;
	}
	unsigned char c = p[0];
	if(c < 0x80) {
		cp = c;
		return 1;
	}
	int len = 1;
	if((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
	else if((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
	else if((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
	else { cp = 0xFFFD; return 1; }
	for(int i = 1; i < len; i++) {
		unsigned char n = p[i];
		if((n & 0xC0) != 0x80) {
			cp = 0xFFFD;
			return i;
		}
		cp = (cp << 6) | (n & 0x3F);
	}
	return len;
}

/* Cached face metrics for a font at logical size (converted to logical). */
inline Metrics fontMetrics(font_t* ft, int size) {
	static std::map<int, Metrics> cache;
	if(size < 1)
		size = 1;
	std::map<int, Metrics>::iterator it = cache.find(size);
	if(it != cache.end())
		return it->second;
	Metrics m;
	face_info_t f;
	int devSize = kitPx(size);
	if(devSize < 1) devSize = 1;
	if(ft != NULL && font_get_face(ft, (uint32_t)devSize, &f) == 0 && f.height > 0) {
		m.ascent = kitLogical((int)(f.ascender / 64));
		m.height = kitLogical((int)(f.height / 64));
		if(m.ascent <= 0)
			m.ascent = (size * 4) / 5;
		if(m.height <= m.ascent)
			m.height = m.ascent + size / 4;
		m.descent = m.height - m.ascent;
	}
	else {
		m.ascent = (size * 4) / 5;
		m.descent = size / 4;
		m.height = m.ascent + m.descent;
	}
	cache[size] = m;
	return m;
}

inline font_t* font() {
	static font_t* f = NULL;
	if(f == NULL) {
		f = font_new("system-cn", true);
		if(f == NULL)
			f = font_new("system", true);
	}
	return f;
}

inline int textW(const std::string& s, int size) {
	font_t* ft = font();
	if(ft == NULL)
		return (int)s.size() * size / 2;
	int devW = 0;
	int devSize = kitPx(size);
	if(devSize < 1) devSize = 1;
	const char* p = s.c_str();
	while(*p != 0) {
		uint32_t cp = 0;
		int len = utf8Decode(p, cp);
		if(len <= 0)
			break;
		uint32_t cw = 0;
		font_char_size(cp, ft, (uint32_t)devSize, &cw, NULL);
		devW += (int)cw;
		p += len;
	}
	return kitLogical(devW);
}

inline void text(graph_t* g, const std::string& s, int x, int yTop, int size,
		uint32_t color, bool bold = false, bool italic = false) {
	font_t* ft = font();
	if(ft == NULL)
		return;
	const char* p = s.c_str();
	int penX = x;
	while(*p != 0) {
		uint32_t cp = 0;
		int len = utf8Decode(p, cp);
		if(len <= 0)
			break;
		uint32_t adv = 0;
		graph_draw_unicode_font_ex(g, penX, yTop, cp, ft, (uint32_t)size, color,
				bold ? 1 : 0, italic ? 1 : 0, &adv, NULL);
		penX += (int)adv;
		p += len;
	}
}

/* draw text vertically centred in rect; align: 0 left, 1 center, 2 right */
inline void textIn(graph_t* g, const std::string& s, const grect_t& r, int align,
		int size, uint32_t color, bool bold = false, int padX = 0) {
	Metrics m = fontMetrics(font(), size);
	int w = textW(s, size);
	int x = r.x + padX;
	if(align == 1)
		x = r.x + (r.w - w) / 2;
	else if(align == 2)
		x = r.x + r.w - padX - w;
	int y = r.y + (r.h - m.height) / 2;
	text(g, s, x, y, size, color, bold);
}

inline void fillR(graph_t* g, int x, int y, int w, int h, int radius, uint32_t color) {
	if(w <= 0 || h <= 0)
		return;
	if(radius > 1)
		kitFillRound(g, x, y, w, h, radius, color);
	else
		graph_fill_rect(g, x, y, w, h, color);
}

inline void strokeR(graph_t* g, int x, int y, int w, int h, int radius, int th, uint32_t color) {
	kitStrokeRound(g, x, y, w, h, radius, th, color);
}

inline uint32_t mix(uint32_t a, uint32_t b, int pct) {
	if(pct < 0) pct = 0;
	if(pct > 100) pct = 100;
	uint32_t r = (color_r(a) * pct + color_r(b) * (100 - pct)) / 100;
	uint32_t gg = (color_g(a) * pct + color_g(b) * (100 - pct)) / 100;
	uint32_t bl = (color_b(a) * pct + color_b(b) * (100 - pct)) / 100;
	return argb(0xff, r, gg, bl);
}

inline uint32_t styleTextColor(const Style* s, uint32_t fallback) {
	if(s != NULL && s->hasColor)
		return s->color;
	return fallback;
}

inline void chipText(graph_t* g, const std::string& s, int x, int y, int h, int size,
		uint32_t color) {
	Metrics m = fontMetrics(font(), size);
	text(g, s, x, y + (h - m.height) / 2, size, color);
}

inline void drawSwitchTrack(graph_t* g, int x, int y, int w, int h, bool on) {
	uint32_t bg = on ? C_INDIGO : 0xffcbd5e1;
	fillR(g, x, y, w, h, h / 2, bg);
	int knob = h - 4;
	int kx = on ? x + w - knob - 2 : x + 2;
	fillR(g, kx, y + 2, knob, knob, knob / 2, 0xffffffff);
}

} /* namespace Kit */
} /* namespace Ewok */

#endif
