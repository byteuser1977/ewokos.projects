/* EWUI extended text drawing (bold / italic) on top of the public libfont API. */
#include <ewui/FontDraw.h>
#include <ewoksys/utf8unicode.h>
#include <stdlib.h>
#include <string.h>
#include <map>
#include <vector>

using namespace std;

namespace Ewok {

namespace {

struct GlyphKey {
	font_t* font;
	uint32_t size;
	uint32_t c;
	bool operator<(const GlyphKey& o) const {
		if(font != o.font)
			return font < o.font;
		if(size != o.size)
			return size < o.size;
		return c < o.c;
	}
};

struct CachedGlyph {
	bool valid;
	int width;
	int rows;
	int rowBytes;
	int left;
	int top;
	int advance;
	int asc;
	int height;
	uint8_t* buffer;
	CachedGlyph(): valid(false), width(0), rows(0), rowBytes(0), left(0),
		top(0), advance(0), asc(0), height(0), buffer(NULL) {}
	~CachedGlyph() { if(buffer != NULL) free(buffer); }
};

static map<GlyphKey, CachedGlyph*>& glyphCache() {
	static map<GlyphKey, CachedGlyph*> cache;
	return cache;
}

static void clearGlyphCache() {
	map<GlyphKey, CachedGlyph*>& cache = glyphCache();
	for(map<GlyphKey, CachedGlyph*>::iterator it = cache.begin(); it != cache.end(); ++it)
		delete it->second;
	cache.clear();
}

static const CachedGlyph* glyphFor(font_t* font, uint32_t size, uint32_t c) {
	if(font == NULL || size == 0)
		return NULL;
	GlyphKey key = { font, size, c };
	map<GlyphKey, CachedGlyph*>& cache = glyphCache();
	map<GlyphKey, CachedGlyph*>::iterator it = cache.find(key);
	if(it != cache.end())
		return it->second;
	if(cache.size() > 8192)
		clearGlyphCache();

	CachedGlyph* cg = new CachedGlyph();
	FT_GlyphSlotRec slot;
	memset(&slot, 0, sizeof(slot));
	if(font_get_glyph_info(font, size, c, &slot) == 0) {
		cg->valid = true;
		face_info_t* fi = (face_info_t*)slot.other;
		if(fi != NULL) {
			cg->asc = fi->ascender / 64;
			cg->height = (int)(fi->height / 64);
		}
		if(cg->height == 0)
			cg->height = (int)size;
		if(cg->asc == 0)
			cg->asc = (int)(size * 4 / 5);
		if(c == '\t') {
			uint32_t w = slot.bitmap.width * 2;
			cg->advance = (int)(w == 0 ? size : w);
		}
		else {
			uint32_t w = slot.metrics.horiAdvance / 64;
			cg->advance = (int)(w == 0 ? size / 2 : w);
		}
		cg->width = (int)slot.bitmap.width;
		cg->rows = (int)slot.bitmap.rows;
		cg->left = slot.bitmap_left;
		cg->top = slot.bitmap_top;
		int pitch = slot.bitmap.pitch;
		cg->rowBytes = pitch < 0 ? -pitch : pitch;
		if(cg->width > 0 && cg->rows > 0 && cg->rowBytes > 0 && slot.bitmap.buffer != NULL) {
			size_t n = (size_t)cg->rowBytes * (size_t)cg->rows;
			cg->buffer = (uint8_t*)malloc(n);
			if(cg->buffer != NULL)
				memcpy(cg->buffer, slot.bitmap.buffer, n);
			else
				cg->width = cg->rows = 0;
		}
		if(slot.bitmap.buffer != NULL)
			free(slot.bitmap.buffer);
		if(slot.other != NULL)
			free(slot.other);
	}
	cache[key] = cg;
	return cg;
}

static void glyphBlit(graph_t* g, int32_t x, int32_t y, const CachedGlyph* cg, uint32_t color) {
	if(g == NULL || cg == NULL || cg->buffer == NULL || cg->width <= 0 || cg->rows <= 0)
		return;
	int32_t cx0 = 0, cy0 = 0, cx1 = g->w, cy1 = g->h;
	if(g->clip.w != 0 && g->clip.h != 0) {
		cx0 = g->clip.x;
		cy0 = g->clip.y;
		cx1 = cx0 + g->clip.w;
		cy1 = cy0 + g->clip.h;
		if(cx0 < 0) cx0 = 0;
		if(cy0 < 0) cy0 = 0;
		if(cx1 > g->w) cx1 = g->w;
		if(cy1 > g->h) cy1 = g->h;
	}
	int32_t bw = cg->width;
	int32_t bh = cg->rows;
	int32_t sx0 = (x < cx0) ? cx0 - x : 0;
	int32_t sy0 = (y < cy0) ? cy0 - y : 0;
	int32_t sx1 = (x + bw > cx1) ? cx1 - x : bw;
	int32_t sy1 = (y + bh > cy1) ? cy1 - y : bh;
	if(sx0 >= sx1 || sy0 >= sy1)
		return;

	uint32_t ca = (color >> 24) & 0xff;
	uint32_t cr = (color >> 16) & 0xff;
	uint32_t cg2 = (color >> 8) & 0xff;
	uint32_t cb = color & 0xff;
	uint32_t solid = 0xff000000 | (cr << 16) | (cg2 << 8) | cb;
	uint32_t rgb = (cr << 16) | (cg2 << 8) | cb;
	int32_t n = sx1 - sx0;

	for(int32_t j = sy0; j < sy1; j++) {
		const uint8_t* src = cg->buffer + (uint32_t)j * cg->rowBytes + sx0;
		uint32_t* dst = g->buffer + (y + j) * g->w + (x + sx0);
		for(int32_t i = 0; i < n; i++) {
			uint32_t a = ca & src[i];
			if(a == 0)
				continue;
			if(a == 0xff) {
				dst[i] = solid;
				continue;
			}
			uint32_t oc = dst[i];
			uint32_t oa = oc >> 24;
			if(oa == 0) {
				dst[i] = (a << 24) | rgb;
				continue;
			}
			uint32_t inv_a = 255 - a;
			uint32_t na = oa + (255 - oa) * a / 255;
			uint32_t nr = (cr * a + ((oc >> 16) & 0xff) * inv_a) / 255;
			uint32_t ng = (cg2 * a + ((oc >> 8) & 0xff) * inv_a) / 255;
			uint32_t nb = (cb * a + (oc & 0xff) * inv_a) / 255;
			dst[i] = (na << 24) | (nr << 16) | (ng << 8) | nb;
		}
	}
}

static void glyphBlitSlanted(graph_t* g, int32_t x, int32_t y,
		const CachedGlyph* cg, uint32_t color, int32_t slant) {
	if(g == NULL || cg == NULL || cg->buffer == NULL || cg->width <= 0 ||
			cg->rows <= 0 || slant <= 0)
		return;
	int32_t cx0 = 0, cy0 = 0, cx1 = g->w, cy1 = g->h;
	if(g->clip.w != 0 && g->clip.h != 0) {
		cx0 = g->clip.x;
		cy0 = g->clip.y;
		cx1 = cx0 + g->clip.w;
		cy1 = cy0 + g->clip.h;
		if(cx0 < 0) cx0 = 0;
		if(cy0 < 0) cy0 = 0;
		if(cx1 > g->w) cx1 = g->w;
		if(cy1 > g->h) cy1 = g->h;
	}
	int32_t bw = cg->width;
	int32_t bh = cg->rows;
	int32_t sy0 = (y < cy0) ? cy0 - y : 0;
	int32_t sy1 = (y + bh > cy1) ? cy1 - y : bh;
	if(sy0 >= sy1)
		return;

	uint32_t ca = (color >> 24) & 0xff;
	uint32_t cr = (color >> 16) & 0xff;
	uint32_t cg2 = (color >> 8) & 0xff;
	uint32_t cb = color & 0xff;
	uint32_t solid = 0xff000000 | (cr << 16) | (cg2 << 8) | cb;
	uint32_t rgb = (cr << 16) | (cg2 << 8) | cb;

	for(int32_t j = sy0; j < sy1; j++) {
		int32_t shift = ((bh - 1 - j) * slant) / bh;
		int32_t rowx = x + shift;
		int32_t sx0 = (rowx < cx0) ? cx0 - rowx : 0;
		int32_t sx1 = (rowx + bw > cx1) ? cx1 - rowx : bw;
		if(sx0 >= sx1)
			continue;
		const uint8_t* src = cg->buffer + (uint32_t)j * cg->rowBytes + sx0;
		uint32_t* dst = g->buffer + (y + j) * g->w + (rowx + sx0);
		int32_t n = sx1 - sx0;
		for(int32_t i = 0; i < n; i++) {
			uint32_t a = ca & src[i];
			if(a == 0)
				continue;
			if(a == 0xff) {
				dst[i] = solid;
				continue;
			}
			uint32_t oc = dst[i];
			uint32_t oa = oc >> 24;
			if(oa == 0) {
				dst[i] = (a << 24) | rgb;
				continue;
			}
			uint32_t inv_a = 255 - a;
			uint32_t na = oa + (255 - oa) * a / 255;
			uint32_t nr = (cr * a + ((oc >> 16) & 0xff) * inv_a) / 255;
			uint32_t ng = (cg2 * a + ((oc >> 8) & 0xff) * inv_a) / 255;
			uint32_t nb = (cb * a + (oc & 0xff) * inv_a) / 255;
			dst[i] = (na << 24) | (nr << 16) | (ng << 8) | nb;
		}
	}
}

} /* anonymous namespace */

void graph_draw_unicode_font_ex(graph_t* g, int32_t x, int32_t y, uint32_t c,
		font_t* font, uint32_t size, uint32_t color, int bold, int italic,
		uint32_t* w, uint32_t* h) {
	const CachedGlyph* cg = glyphFor(font, size, c);
	if(cg == NULL || !cg->valid) {
		if(w != NULL) *w = size / 2;
		if(h != NULL) *h = size;
		return;
	}
	int32_t slant = italic ? (int32_t)(size / 4) : 0;
	if(slant < 1)
		slant = 0;
	int dx_max = bold ? 1 : 0;
	if(c != '\t' && cg->buffer != NULL) {
		for(int dx = 0; dx <= dx_max; dx++) {
			int32_t gx = x + cg->left + dx;
			int32_t gy = y - cg->top + cg->asc;
			if(slant > 0)
				glyphBlitSlanted(g, gx, gy, cg, color, slant);
			else
				glyphBlit(g, gx, gy, cg, color);
		}
	}
	if(w != NULL) *w = (uint32_t)cg->advance;
	if(h != NULL) *h = (uint32_t)cg->height;
}

static void decodeStyledRun(const char* str, std::vector<uint32_t>& out) {
	if(str == NULL)
		return;
	const unsigned char* p = (const unsigned char*)str;
	while(*p) {
		uint32_t c = *p++;
		if(c < 0x80) {
			out.push_back(c);
			continue;
		}
		int extra = 0;
		if((c & 0xe0) == 0xc0) { c &= 0x1f; extra = 1; }
		else if((c & 0xf0) == 0xe0) { c &= 0x0f; extra = 2; }
		else if((c & 0xf8) == 0xf0) { c &= 0x07; extra = 3; }
		else { continue; }
		bool ok = true;
		for(int i = 0; i < extra; ++i) {
			if((*p & 0xc0) != 0x80) { ok = false; break; }
			c = (c << 6) | (*p++ & 0x3f);
		}
		if(ok)
			out.push_back(c);
	}
}

struct StyledRunMetrics {
	int width;
	int height;
	int top;
	int bottom;
	bool ink;
	StyledRunMetrics(): width(0), height(0), top(0), bottom(0), ink(false) {}
};

static int styledGlyphAdvance(font_t* font, uint32_t size, uint32_t c) {
	const CachedGlyph* cg = glyphFor(font, size, c);
	if(cg == NULL || !cg->valid)
		return (int)(size / 2);
	return cg->advance;
}

static StyledRunMetrics measureStyledRun(const std::vector<uint32_t>& cps,
		font_t* font, uint32_t size) {
	StyledRunMetrics m;
	if(font == NULL || size == 0)
		return m;
	for(size_t i = 0; i < cps.size(); ++i) {
		uint32_t c = cps[i];
		const CachedGlyph* cg = glyphFor(font, size, c);
		if(cg == NULL || !cg->valid) {
			m.width += (int)(size / 2);
			if(m.height < (int)size) m.height = (int)size;
			continue;
		}
		m.width += cg->advance;
		if(m.height < cg->height) m.height = cg->height;
		if(c == ' ' || c == '\t' || c == 0x3000)
			continue;
		if(cg->rows <= 0)
			continue;
		int gt = cg->asc - cg->top;
		int gb = gt + cg->rows;
		if(!m.ink || gt < m.top) m.top = gt;
		if(!m.ink || gb > m.bottom) m.bottom = gb;
		m.ink = true;
	}
	if(m.height <= 0) m.height = (int)size;
	return m;
}

void graph_measure_text_font_styled(const char* str, font_t* font,
		uint32_t size, int weight, int* outW, int* outH) {
	(void)weight;
	std::vector<uint32_t> cps;
	decodeStyledRun(str, cps);
	StyledRunMetrics m = measureStyledRun(cps, font, size);
	if(outW != NULL) *outW = m.width;
	if(outH != NULL) *outH = m.height;
}

void graph_draw_text_font_styled(graph_t* g, int32_t x, int32_t y,
		int32_t w, int32_t h, const char* str, font_t* font,
		const FontTextStyle& st) {
	if(g == NULL || str == NULL || str[0] == 0 || font == NULL || st.size == 0)
		return;
	std::vector<uint32_t> cps;
	decodeStyledRun(str, cps);
	if(cps.empty())
		return;
	StyledRunMetrics m = measureStyledRun(cps, font, st.size);
	if(st.ellipsis && st.maxWidth > 0 && m.width > st.maxWidth) {
		static const uint32_t ellipsisChar = 0x2026;
		int ellW = styledGlyphAdvance(font, st.size, ellipsisChar);
		const CachedGlyph* ecg = glyphFor(font, st.size, ellipsisChar);
		std::vector<uint32_t> tail;
		if(ecg != NULL && ecg->valid && ellW > 0)
			tail.push_back(ellipsisChar);
		else {
			tail.push_back('.');
			tail.push_back('.');
			tail.push_back('.');
			ellW = 3 * styledGlyphAdvance(font, st.size, '.');
		}
		int limit = st.maxWidth - ellW;
		if(limit < 0) limit = 0;
		int used = 0;
		std::vector<uint32_t> cut;
		for(size_t i = 0; i < cps.size(); ++i) {
			int adv = styledGlyphAdvance(font, st.size, cps[i]);
			if(used + adv > limit)
				break;
			cut.push_back(cps[i]);
			used += adv;
		}
		cut.insert(cut.end(), tail.begin(), tail.end());
		cps.swap(cut);
		m = measureStyledRun(cps, font, st.size);
	}
	int32_t drawX = x;
	if(st.align & FONT_ALIGN_H_CENTER)
		drawX += (w - m.width) / 2;
	else if(st.align & FONT_ALIGN_RIGHT)
		drawX += w - m.width;
	int32_t drawY = y;
	if(st.align & (FONT_ALIGN_V_CENTER | FONT_ALIGN_TOP | FONT_ALIGN_BOTTOM)) {
		if(st.align & FONT_ALIGN_V_CENTER) {
			if(m.ink)
				drawY = y + (h - m.top - m.bottom) / 2;
			else {
				face_info_t face;
				if(font_get_face(font, st.size, &face) == 0 && face.ascender > 0) {
					int32_t baseline = y + h / 2 + ((int32_t)st.size * 37 + 50) / 100;
					drawY = baseline - face.ascender / 64;
				}
				else
					drawY = y + (h - m.height) / 2;
			}
		}
		else if(st.align & FONT_ALIGN_BOTTOM)
			drawY = m.ink ? (y + h - m.bottom) : (y + h - m.height);
		else if(m.ink)
			drawY = y - m.top;
	}
	int dxMax = st.weight >= 800 ? 2 : (st.weight >= 600 ? 1 : 0);
	int slant = st.italic ? (int)(st.size / 4) : 0;
	if(slant < 1) slant = 0;
	int32_t cx = drawX;
	for(size_t i = 0; i < cps.size(); ++i) {
		uint32_t c = cps[i];
		const CachedGlyph* cg = glyphFor(font, st.size, c);
		if(cg == NULL || !cg->valid) {
			cx += (int32_t)(st.size / 2);
			continue;
		}
		for(int dx = 0; dx <= dxMax; ++dx) {
			int32_t gx = cx + cg->left + dx;
			int32_t gy = drawY - cg->top + cg->asc;
			if(slant > 0)
				glyphBlitSlanted(g, gx, gy, cg, st.color, slant);
			else
				glyphBlit(g, gx, gy, cg, st.color);
		}
		cx += cg->advance;
	}
	if(st.decoration != 0 && m.width > 0) {
		face_info_t face;
		int asc = (int)(st.size * 4 / 5);
		if(font_get_face(font, st.size, &face) == 0 && face.ascender > 0)
			asc = face.ascender / 64;
		int baseline = drawY + asc;
		int thick = st.decorationThickness > 0 ? st.decorationThickness : 1;
		uint32_t dc = st.hasDecorationColor ? st.decorationColor : st.color;
		if(st.decoration & 1) {
			int off = st.underlineOffset >= 0 ? st.underlineOffset : 1;
			graph_fill_rect(g, drawX, baseline + off, m.width, thick, dc);
		}
		if(st.decoration & 2) {
			int oy = drawY + (m.ink ? m.top : 0);
			if(oy < drawY) oy = drawY;
			graph_fill_rect(g, drawX, oy, m.width, thick, dc);
		}
		if(st.decoration & 4) {
			int mid = baseline - (int)(st.size * 3 / 10);
			graph_fill_rect(g, drawX, mid, m.width, thick, dc);
		}
	}
}

} /* namespace Ewok */
