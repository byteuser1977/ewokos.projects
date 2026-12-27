#ifndef EWUI_TEXT_DRAW_HH
#define EWUI_TEXT_DRAW_HH

#include <ewui/Style.h>
#include <x++/XTheme.h>
#include <graph/graph.h>

namespace Ewok {

/* Shared Tailwind-aware text drawing used by painted captions.
 * Supports font-family, full weights (synthetic), italic, text-transform,
 * text-decoration, truncation/ellipsis and line-height helpers. */
font_t* styleTextFont(XTheme* theme, const Style* s);
int styleLineHeight(const Style* s, int fontSize);
void drawStyledText(graph_t* g, XTheme* theme, const grect_t& r,
		const char* text, const Style* s, uint32_t align, uint32_t color,
		bool disabled = false);
gsize_t measureStyledText(XTheme* theme, const char* text, const Style* s);

}

#endif
