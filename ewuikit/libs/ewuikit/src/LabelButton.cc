#include <ewui/LabelButton.h>
#include <ewui/WidgetWin.h>
#include <ewui/TextDraw.h>

namespace Ewok {

void LabelButton::onRepaint(graph_t* g, XTheme* theme, const grect_t& r) {
	Button::onRepaint(g, theme, r);
	if(hasStyle())
		paintCaption(g, theme, r, label.c_str());
}

void LabelButton::paintDown(graph_t* g, XTheme* theme, const grect_t& r) {
	Button::paintDown(g, theme, r);

	font_t* font = theme->getFont();
	if(font == NULL)
		return;
	graph_draw_text_font_align(g, r.x, r.y, r.w, r.h,
			label.c_str(), font, theme->basic.fontSize, theme->basic.fgColor, FONT_ALIGN_CENTER);
}

void LabelButton::paintUp(graph_t* g, XTheme* theme, const grect_t& r) {
	Button::paintUp(g, theme, r);
	font_t* font = theme->getFont();
	if(font == NULL)
		return;
	graph_draw_text_font_align(g, r.x, r.y, r.w, r.h,
			label.c_str(), font, theme->basic.fontSize, theme->basic.fgColor, FONT_ALIGN_CENTER);
}

void LabelButton::paintDisabled(graph_t* g, XTheme* theme, const grect_t& r) {
	Button::paintDisabled(g, theme, r);
	font_t* font = theme->getFont();
	if(font == NULL)
		return;
	graph_draw_text_font_align(g, r.x, r.y, r.w, r.h,
			label.c_str(), font, theme->basic.fontSize, theme->basic.fgDisableColor, FONT_ALIGN_CENTER);
}

gsize_t LabelButton::getPreferredSize(void) {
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
	if(sz.h <= 0) sz.h = (theme != NULL ? (int)theme->basic.fontSize : 12);
	return sz;
}

void LabelButton::setLabel(const string& label) {
	this->label = label;
	update();
}

void LabelButton::setAttr(const string& attr, json_var_t*value) {
	Widget::setAttr(attr, value);
	if(attr == "label") {
		setLabel(json_var_get_str(value));
	}
}

}