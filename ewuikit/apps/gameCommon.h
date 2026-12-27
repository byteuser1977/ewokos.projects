#ifndef EWUI_DEMO_GAME_COMMON_HH
#define EWUI_DEMO_GAME_COMMON_HH

/* Shared drawing helpers for the EWUI game demos.
 *
 * The helpers sit on top of libewuikit's FontDraw (synthetic bold/italic
 * text) and libgraph primitives, so the game canvases follow the same
 * Tailwind-style visual language as the EWUI Kit components.
 */

#include <ewui/FontDraw.h>
#include <ewui/ControlUtil.h>
#include <graph/graph.h>
#include <font/font.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string>
#include <map>
#include <algorithm>

namespace gameui {

inline uint32_t makeColor(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) {
	return ((uint32_t)a << 24) | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
}

/* t = 0 returns a, t = 1 returns b. */
inline uint32_t lerpColor(uint32_t a, uint32_t b, double t) {
	if(t < 0)
		t = 0;
	if(t > 1)
		t = 1;
	int ar = (int)color_r(a), ag = (int)color_g(a), ab = (int)color_b(a);
	int br = (int)color_r(b), bg = (int)color_g(b), bb = (int)color_b(b);
	int r = (int)(ar + (br - ar) * t + 0.5);
	int g = (int)(ag + (bg - ag) * t + 0.5);
	int bl = (int)(ab + (bb - ab) * t + 0.5);
	return makeColor((uint8_t)r, (uint8_t)g, (uint8_t)bl, 0xff);
}

/* percentColor percent of color, remainder of other. */
inline uint32_t mixColor(uint32_t color, uint32_t other, int percentColor) {
	return lerpColor(other, color, percentColor / 100.0);
}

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

struct TextMetrics {
	int ascent;
	int descent;
	int height;
};

inline TextMetrics metrics(font_t* ft, int size) {
	static std::map<int, TextMetrics> cache;
	if(size < 1)
		size = 1;
	std::map<int, TextMetrics>::iterator it = cache.find(size);
	if(it != cache.end())
		return it->second;
	TextMetrics m;
	face_info_t f;
	if(ft != NULL && font_get_face(ft, (uint32_t)size, &f) == 0 && f.height > 0) {
		m.ascent = f.ascender / 64;
		m.height = (int)(f.height / 64);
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

inline int textWidth(const std::string& s, int size) {
	font_t* ft = font();
	if(ft == NULL)
		return (int)s.size() * size / 2;
	int w = 0;
	const char* p = s.c_str();
	while(*p != 0) {
		uint32_t cp = 0;
		int len = utf8Decode(p, cp);
		if(len <= 0)
			break;
		uint32_t cw = 0;
		font_char_size(cp, ft, (uint32_t)size, &cw, NULL);
		w += (int)cw;
		p += len;
	}
	return w;
}

inline void text(graph_t* g, const std::string& s, int x, int yTop, int size,
		uint32_t color, bool bold = false, bool italic = false) {
	font_t* ft = font();
	if(g == NULL || ft == NULL)
		return;
	const char* p = s.c_str();
	int penX = x;
	while(*p != 0) {
		uint32_t cp = 0;
		int len = utf8Decode(p, cp);
		if(len <= 0)
			break;
		uint32_t adv = 0;
		Ewok::graph_draw_unicode_font_ex(g, penX, yTop, cp, ft, (uint32_t)size, color,
				bold ? 1 : 0, italic ? 1 : 0, &adv, NULL);
		penX += (int)adv;
		p += len;
	}
}

/* Draw text vertically centred in r; align: 0 left, 1 centre, 2 right. */
inline void textIn(graph_t* g, const std::string& s, const grect_t& r, int align,
		int size, uint32_t color, bool bold = false, int padX = 0) {
	TextMetrics m = metrics(font(), size);
	int w = textWidth(s, size);
	int x = r.x + padX;
	if(align == 1)
		x = r.x + (r.w - w) / 2;
	else if(align == 2)
		x = r.x + r.w - padX - w;
	int y = r.y + (r.h - m.height) / 2;
	text(g, s, x, y, size, color, bold);
}

inline void fillRound(graph_t* g, int x, int y, int w, int h, int radius, uint32_t color) {
	Ewok::ControlUtil::fillRound(g, x, y, w, h, radius, color);
}

inline void strokeRound(graph_t* g, int x, int y, int w, int h, int radius, int th, uint32_t color) {
	Ewok::ControlUtil::contourRound(g, x, y, w, h, radius, th, color);
}

inline int cornerInset(int yy, int h, int r) {
	if(r <= 0)
		return 0;
	if(r > h / 2)
		r = h / 2;
	int y = yy;
	if(y >= h - r)
		y = h - 1 - yy;
	if(y >= r || y < 0)
		return 0;
	double dy = (double)(r - y) - 0.5;
	double chord = sqrt((double)r * r - dy * dy);
	int inset = (int)ceil((double)r - chord);
	if(inset < 0)
		inset = 0;
	if(inset > r)
		inset = r;
	return inset;
}

/* Vertical gradient inside a rounded rectangle (scanline fill). */
inline void gradientRoundV(graph_t* g, int x, int y, int w, int h, int radius,
		uint32_t top, uint32_t bottom) {
	if(w <= 0 || h <= 0)
		return;
	for(int yy = 0; yy < h; yy++) {
		int inset = cornerInset(yy, h, radius);
		int ww = w - inset * 2;
		if(ww <= 0)
			continue;
		double t = h > 1 ? (double)yy / (double)(h - 1) : 0.0;
		graph_fill_rect(g, x + inset, y + yy, ww, 1, lerpColor(top, bottom, t));
	}
}

/* Horizontal gradient inside a rounded rectangle (column fill). */
inline void gradientRoundH(graph_t* g, int x, int y, int w, int h, int radius,
		uint32_t left, uint32_t right) {
	if(w <= 0 || h <= 0)
		return;
	int rr = radius;
	if(rr > w / 2)
		rr = w / 2;
	if(rr > h / 2)
		rr = h / 2;
	for(int xx = 0; xx < w; xx++) {
		int inset = 0;
		if(rr > 0) {
			int xm = xx;
			if(xm >= w - rr)
				xm = w - 1 - xx;
			if(xm < rr) {
				double dx = (double)(rr - xm) - 0.5;
				double chord = sqrt((double)rr * rr - dx * dx);
				inset = (int)ceil((double)rr - chord);
				if(inset < 0)
					inset = 0;
				if(inset > rr)
					inset = rr;
			}
		}
		int hh = h - inset * 2;
		if(hh <= 0)
			continue;
		double t = w > 1 ? (double)xx / (double)(w - 1) : 0.0;
		graph_fill_rect(g, x + xx, y + inset, 1, hh, lerpColor(left, right, t));
	}
}

inline void circle(graph_t* g, int cx, int cy, int r, uint32_t color) {
	if(r > 0)
		graph_fill_circle(g, cx, cy, r, color);
}

/* Soft rounded drop shadow: a few progressively darker rounded rects. */
inline void shadowRound(graph_t* g, int x, int y, int w, int h, int radius,
		uint32_t color, int spread = 4) {
	for(int i = spread; i > 0; i--)
		fillRound(g, x - i, y - i, w + i * 2, h + i * 2, radius + i,
				lerpColor(color, 0xff000000, 0.18 * i));
	fillRound(g, x - spread, y - spread, w + spread * 2, h + spread * 2,
			radius + spread, color);
}

}

#endif
