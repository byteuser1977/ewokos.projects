#ifndef EWUI_FONT_DRAW_HH
#define EWUI_FONT_DRAW_HH

/* EWUI extended text drawing: bold (1px double draw) and italic (row-sheared
 * glyph bitmap top-left at x+left, baseline y) built on the public font API
 * (font_get_glyph_info), so the system font library remains unmodified. */

#include <font/font.h>
#include <graph/graph.h>

namespace Ewok {

void graph_draw_unicode_font_ex(graph_t* g, int32_t x, int32_t y, uint32_t c,
		font_t* font, uint32_t size, uint32_t color, int bold, int italic,
		uint32_t* w, uint32_t* h);

struct FontTextStyle {
	uint32_t size;
	uint32_t color;
	uint32_t align;
	int weight;              // 100..900
	bool italic;
	int decoration;          // bitmask: 1 underline, 2 overline, 4 line-through
	uint32_t decorationColor;
	bool hasDecorationColor;
	int decorationThickness; // <=0 => 1
	int underlineOffset;     // <0 => 1
	int maxWidth;            // >0 enables ellipsis truncation width
	bool ellipsis;
};

void graph_draw_text_font_styled(graph_t* g, int32_t x, int32_t y,
		int32_t w, int32_t h, const char* str, font_t* font,
		const FontTextStyle& style);
void graph_measure_text_font_styled(const char* str, font_t* font,
		uint32_t size, int weight, int* outW, int* outH);

}

#endif
