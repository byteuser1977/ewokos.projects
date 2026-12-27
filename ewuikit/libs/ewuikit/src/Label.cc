#include <ewui/Label.h>
#include <ewui/WidgetWin.h>
#include <ewui/TextDraw.h>
#include <x++/XTheme.h>

using namespace std;
namespace Ewok {

void Label::onRepaint(graph_t* g, XTheme* theme, const grect_t& r) {
	if(hasStyle()) {
		paintStyle(g, theme, r);
		paintCaption(g, theme, r, label.c_str());
		return;
	}
	font_t* font = theme->getFont();
	if(font == NULL)
		return;
	graph_draw_text_font_align(g, r.x+marginH, r.y+marginV, r.w-marginH*2, r.h-marginV*2,
				label.c_str(), font, theme->basic.fontSize, theme->basic.fgColor, FONT_ALIGN_CENTER);
}

Label::Label(const string& str) {
	alpha = true;
	label = str;
}

Label::~Label(void) {
}

void Label::setLabel(const string& str) {
	label = str;
	update();
}

gsize_t Label::getPreferredSize(void) {
	const Style* s = computedStyle();
	XTheme* theme = getWin() != NULL ? getWin()->getTheme() : NULL;
	gsize_t sz = measureStyledText(theme, label.c_str(), s);
	if(s != NULL) {
		int bL = s->borderLeftWidth >= 0 ? s->borderLeftWidth : (s->borderWidth > 0 ? s->borderWidth : 0);
		int bR = s->borderRightWidth >= 0 ? s->borderRightWidth : (s->borderWidth > 0 ? s->borderWidth : 0);
		int bT = s->borderTopWidth >= 0 ? s->borderTopWidth : (s->borderWidth > 0 ? s->borderWidth : 0);
		int bB = s->borderBottomWidth >= 0 ? s->borderBottomWidth : (s->borderWidth > 0 ? s->borderWidth : 0);
		sz.w += (s->paddingLeft > 0 ? s->paddingLeft : 0) + (s->paddingRight > 0 ? s->paddingRight : 0) + bL + bR;
		sz.h += (s->paddingTop > 0 ? s->paddingTop : 0) + (s->paddingBottom > 0 ? s->paddingBottom : 0) + bT + bB;
	}
	if(sz.h <= 0) sz.h = 12;
	return sz;
}

void Label::setAttr(const string& attr, json_var_t*value) {
	Widget::setAttr(attr, value);
	if(attr == "label") {
		setLabel(json_var_get_str(value));
	}
}

}