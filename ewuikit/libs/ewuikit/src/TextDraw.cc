#include <ewui/TextDraw.h>
#include <ewui/FontDraw.h>
#include <string>

using namespace std;

namespace Ewok {

font_t* styleTextFont(XTheme* theme, const Style* s) {
	if(s != NULL && s->fontFamily == 2) {
		static font_t* mono = NULL;
		if(mono == NULL)
			mono = font_new("Hack-Regular", true);
		if(mono != NULL)
			return mono;
	}
	if(theme != NULL && theme->getFont() != NULL)
		return theme->getFont();
	static font_t* fallback = NULL;
	if(fallback == NULL)
		fallback = font_new("system", true);
	return fallback;
}

int styleLineHeight(const Style* s, int fontSize) {
	if(s != NULL) {
		if(s->lineHeightFactor > 0)
			return fontSize * s->lineHeightFactor / 1000;
		if(s->lineHeight > 0)
			return s->lineHeight;
	}
	return fontSize;
}

static string applyTextTransform(const char* text, int mode) {
	string out = text != NULL ? text : "";
	if(mode <= 0)
		return out;
	bool wordStart = true;
	for(size_t i = 0; i < out.size(); ++i) {
		unsigned char c = (unsigned char)out[i];
		if(c >= 0x80) {
			wordStart = false;
			continue;
		}
		bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
		if(mode == 1) {
			if(c >= 'a' && c <= 'z')
				out[i] = (char)(c - 'a' + 'A');
		}
		else if(mode == 2) {
			if(c >= 'A' && c <= 'Z')
				out[i] = (char)(c - 'A' + 'a');
		}
		else if(mode == 3) {
			if(alpha) {
				if(wordStart && c >= 'a' && c <= 'z')
					out[i] = (char)(c - 'a' + 'A');
				wordStart = false;
				continue;
			}
		}
		if(!alpha && !(c >= '0' && c <= '9'))
			wordStart = true;
		else if(alpha)
			wordStart = false;
	}
	return out;
}

static int effectiveWeight(const Style* s) {
	if(s != NULL && s->fontWeight > 0)
		return s->fontWeight;
	if(s != NULL && s->bold > 0)
		return 700;
	return 400;
}

void drawStyledText(graph_t* g, XTheme* theme, const grect_t& r,
		const char* text, const Style* s, uint32_t align, uint32_t color,
		bool disabled) {
	(void)disabled;
	if(g == NULL || text == NULL || r.w <= 0 || r.h <= 0)
		return;
	if(s != NULL && s->hasFilter())
		color = s->applyFilterColor(color, false);
	font_t* font = styleTextFont(theme, s);
	if(font == NULL)
		return;
	int size = (s != NULL && s->fontSize > 0) ? s->fontSize :
		(theme != NULL ? (int)theme->basic.fontSize : 12);
	int transform = s != NULL && s->textTransform > 0 ? s->textTransform : 0;
	string shaped = applyTextTransform(text, transform);
	FontTextStyle fs;
	fs.size = (uint32_t)size;
	fs.color = color;
	fs.align = align;
	fs.weight = effectiveWeight(s);
	fs.italic = s != NULL && s->italic > 0;
	fs.decoration = s != NULL && s->textDecoration > 0 ? s->textDecoration : 0;
	fs.decorationColor = (s != NULL && s->hasTextDecorationColor) ?
		s->textDecorationColor : color;
	fs.hasDecorationColor = s != NULL && s->hasTextDecorationColor;
	fs.decorationThickness = s != NULL ? s->decorationThickness : -1;
	fs.underlineOffset = s != NULL ? s->underlineOffset : -1;
	fs.maxWidth = r.w;
	fs.ellipsis = s != NULL && s->textOverflow == 1;
	if(s != NULL && s->textShadowOn > 0) {
		uint32_t sc = s->hasTextShadowColor ? s->textShadowColor : 0x66000000;
		if(s->hasFilter())
			sc = s->applyFilterColor(sc, false);
		int sx = r.x + s->textShadowX;
		int sy = r.y + s->textShadowY;
		int blur = s->textShadowBlur;
		if(blur <= 0) {
			fs.color = sc;
			fs.decoration = 0;
			graph_draw_text_font_styled(g, sx, sy, r.w, r.h, shaped.c_str(), font, fs);
		}
		else {
			/* Approximate blur with layered offset copies fading out. */
			uint32_t baseA = (sc >> 24) & 255;
			int step = blur > 8 ? blur / 4 : 1;
			int layers = step > 0 ? blur / step : 0;
			if(layers > 4) layers = 4;
			if(layers < 1) layers = 1;
			for(int i = layers; i >= 1; --i) {
				uint32_t a = baseA * (layers - i + 1) / (layers * 2);
				fs.color = (a << 24) | (sc & 0x00ffffff);
				fs.decoration = 0;
				int d = i * step;
				graph_draw_text_font_styled(g, sx - d, sy, r.w, r.h, shaped.c_str(), font, fs);
				graph_draw_text_font_styled(g, sx + d, sy, r.w, r.h, shaped.c_str(), font, fs);
				graph_draw_text_font_styled(g, sx, sy - d, r.w, r.h, shaped.c_str(), font, fs);
				graph_draw_text_font_styled(g, sx, sy + d, r.w, r.h, shaped.c_str(), font, fs);
			}
			uint32_t a = baseA / 2;
			fs.color = (a << 24) | (sc & 0x00ffffff);
			fs.decoration = 0;
			graph_draw_text_font_styled(g, sx, sy, r.w, r.h, shaped.c_str(), font, fs);
		}
		fs.color = color;
		fs.decoration = s != NULL && s->textDecoration > 0 ? s->textDecoration : 0;
	}
	graph_draw_text_font_styled(g, r.x, r.y, r.w, r.h, shaped.c_str(), font, fs);
}

gsize_t measureStyledText(XTheme* theme, const char* text, const Style* s) {
	gsize_t sz = { 0, 0 };
	if(text == NULL)
		return sz;
	font_t* font = styleTextFont(theme, s);
	if(font == NULL)
		return sz;
	int size = (s != NULL && s->fontSize > 0) ? s->fontSize :
		(theme != NULL ? (int)theme->basic.fontSize : 12);
	int transform = s != NULL && s->textTransform > 0 ? s->textTransform : 0;
	string shaped = applyTextTransform(text, transform);
	int w = 0, h = 0;
	graph_measure_text_font_styled(shaped.c_str(), font, (uint32_t)size,
			effectiveWeight(s), &w, &h);
	if(s != NULL && s->italic > 0)
		w += size / 4;
	sz.w = w;
	sz.h = h;
	return sz;
}

}
