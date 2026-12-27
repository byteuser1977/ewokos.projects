#ifndef WIDGET_EWUI_HH
#define WIDGET_EWUI_HH

/*
 * EWUI-style declarative builders for Widget++, backed by Tailwind utilities.
 *
 * The API mirrors EWUI's element chains:
 *
 *   Element root = rootEl().flex().flex_col().p_6().gap_4()
 *       .bg("slate-900").text_color("slate-100")
 *       .child(label("Hello").text_2xl().font_bold())
 *       .child(button("Click").px_4().py_2().rounded_lg().bg("blue-500")
 *              .hover([](Tw& s) { s.bg("blue-600"); })
 *              .on_click([&] { ... }));
 *
 * Style methods append Tailwind utility classes to the underlying Widget.
 * hover/active/focus/disabled/dark/responsive closures append the matching
 * variant, so the same Style parser resolves the final state per frame.
 */

#include <ewui/Style.h>
#include <ewui/Widget.h>
#include <ewui/Container.h>
#include <ewui/Blank.h>
#include <ewui/Label.h>
#include <ewui/LabelButton.h>
#include <ewui/EditLine.h>
#include <ewui/RootWidget.h>
#include <ewui/Checkbox.h>
#include <ewui/Radio.h>
#include <ewui/Toggle.h>
#include <ewui/Progress.h>
#include <ewui/Collapsible.h>
#include <ewui/Accordion.h>
#include <ewui/Tabs.h>
#include <ewui/Avatar.h>
#include <ewui/Link.h>
#include <ewui/NumberInput.h>
#include <ewui/OtpInput.h>
#include <ewui/Pagination.h>
#include <ewui/Toolbar.h>
#include <ewui/TitleBar.h>
#include <ewui/Toast.h>
#include <ewui/Canvas.h>
#include <ewui/Markdown.h>
#include <ewui/WebView.h>

#include <functional>
#include <memory>
#include <stdio.h>
#include <string>
#include <utility>

namespace Ewok {

/* EWUI-like color helpers. rgb() takes 0xRRGGBB and adds opaque alpha;
 * rgba() takes 0xRRGGBBAA. Both emit Tailwind bracket colors. */
struct Color {
	uint32_t rgba;
};

inline Color rgb(uint32_t value) {
	return Color{((value & 0xffffffu) << 8) | 0xffu};
}

inline Color rgba(uint32_t value) {
	return Color{value};
}

class StyleWriter;

/* Categorized Tailwind builder proxies (defined after StyleOps). */
template <typename Derived> class LayoutOps;
template <typename Derived> class FlexboxGridOps;
template <typename Derived> class SpacingOps;
template <typename Derived> class SizingOps;
template <typename Derived> class TypographyOps;
template <typename Derived> class BackgroundsOps;
template <typename Derived> class BordersOps;
template <typename Derived> class EffectsOps;
template <typename Derived> class FiltersOps;
template <typename Derived> class TablesOps;
template <typename Derived> class TransitionsAnimationOps;
template <typename Derived> class TransformsOps;
template <typename Derived> class InteractivityOps;

template <typename Derived>
class StyleOps {
protected:
	Derived& self() { return *static_cast<Derived*>(this); }

	Derived& add(const char* token) {
		static_cast<Derived*>(this)->writeToken(token);
		return self();
	}

	Derived& addPrefixed(const char* prefix, const char* value) {
		std::string token(prefix);
		token += value;
		return add(token.c_str());
	}

	Derived& addColor(const char* prefix, Color color) {
		char buf[40];
		snprintf(buf, sizeof(buf), "[#%08x]", (unsigned)color.rgba);
		return addPrefixed(prefix, buf);
	}

	/* Append prefix+value; a leading '-' in value emits a negative utility
	   (e.g. addValue("m-", "-4") -> "-m-4"). */
	Derived& addValue(const char* prefix, const char* value) {
		if(value == NULL)
			return self();
		if(value[0] == '-') {
			std::string token("-");
			token += prefix;
			token += (value + 1);
			return add(token.c_str());
		}
		return addPrefixed(prefix, value);
	}

	Derived& addWrapped(const char* prefix, const char* value, const char* suffix) {
		if(value == NULL)
			return self();
		std::string token(prefix);
		token += value;
		token += suffix;
		return add(token.c_str());
	}

	Derived& addInt(const char* prefix, int value) {
		char buf[40];
		snprintf(buf, sizeof(buf), "%s%d", prefix, value);
		return add(buf);
	}

	template <typename F>
	Derived& variant(const char* name, F fn) {
		typename Derived::Prefix writer(
				static_cast<Derived*>(this)->targetWidget(),
				static_cast<Derived*>(this)->prefix() + name);
		fn(writer);
		return self();
	}

public:
	/* Raw Tailwind utilities, e.g. raw_class("p-4 bg-slate-900"). */
	Derived& raw_class(const char* classes) { return add(classes); }

	/* Categorized utility proxies (the original flat methods above stay
	   available for compatibility). */
	LayoutOps<Derived> layout();
	FlexboxGridOps<Derived> flexbox_grid();
	SpacingOps<Derived> spacing();
	SizingOps<Derived> sizing();
	TypographyOps<Derived> typography();
	BackgroundsOps<Derived> backgrounds();
	BordersOps<Derived> borders();
	EffectsOps<Derived> effects();
	FiltersOps<Derived> filters();
	TablesOps<Derived> tables();
	TransitionsAnimationOps<Derived> transitions();
	TransformsOps<Derived> transforms();
	InteractivityOps<Derived> interactivity();

	/* Layout */
	Derived& flex() { return add("flex-row"); }
	Derived& flex_row() { return add("flex-row"); }
	Derived& flex_col() { return add("flex-col"); }
	Derived& flex_row_reverse() { return add("flex-row-reverse"); }
	Derived& flex_col_reverse() { return add("flex-col-reverse"); }
	Derived& flex_wrap() { return add("flex-wrap"); }
	Derived& flex_wrap_reverse() { return add("flex-wrap-reverse"); }
	Derived& flex_nowrap() { return add("flex-nowrap"); }
	Derived& flex_1() { return add("flex-1"); }
	Derived& flex_auto() { return add("flex-auto"); }
	Derived& flex_none() { return add("flex-none"); }
	Derived& grow() { return add("grow"); }
	Derived& grow_0() { return add("grow-0"); }
	Derived& shrink() { return add("shrink"); }
	Derived& shrink_0() { return add("shrink-0"); }
	Derived& basis(const char* value) { return addPrefixed("basis-", value); }
	Derived& basis_auto() { return add("basis-auto"); }
	Derived& basis_full() { return add("basis-full"); }
	Derived& grid() { return add("grid"); }
	Derived& grid_cols(int columns) {
		char buf[32];
		snprintf(buf, sizeof(buf), "grid-cols-%d", columns);
		return add(buf);
	}
	Derived& grid_rows(int rows) {
		char buf[32];
		snprintf(buf, sizeof(buf), "grid-rows-%d", rows);
		return add(buf);
	}
	Derived& col_span(int span) {
		char buf[32];
		snprintf(buf, sizeof(buf), "col-span-%d", span);
		return add(buf);
	}
	Derived& row_span(int span) {
		char buf[32];
		snprintf(buf, sizeof(buf), "row-span-%d", span);
		return add(buf);
	}
	Derived& col_span_full() { return add("col-span-full"); }
	Derived& row_span_full() { return add("row-span-full"); }
	Derived& col_start(int line) {
		char buf[32];
		snprintf(buf, sizeof(buf), "col-start-%d", line);
		return add(buf);
	}
	Derived& row_start(int line) {
		char buf[32];
		snprintf(buf, sizeof(buf), "row-start-%d", line);
		return add(buf);
	}
	Derived& items_start() { return add("items-start"); }
	Derived& items_center() { return add("items-center"); }
	Derived& items_end() { return add("items-end"); }
	Derived& items_stretch() { return add("items-stretch"); }
	Derived& justify_start() { return add("justify-start"); }
	Derived& justify_center() { return add("justify-center"); }
	Derived& justify_end() { return add("justify-end"); }
	Derived& justify_between() { return add("justify-between"); }
	Derived& justify_around() { return add("justify-around"); }
	Derived& justify_evenly() { return add("justify-evenly"); }
	Derived& justify_items_start() { return add("justify-items-start"); }
	Derived& justify_items_center() { return add("justify-items-center"); }
	Derived& justify_items_end() { return add("justify-items-end"); }
	Derived& justify_items_stretch() { return add("justify-items-stretch"); }
	Derived& justify_self_start() { return add("justify-self-start"); }
	Derived& justify_self_center() { return add("justify-self-center"); }
	Derived& justify_self_end() { return add("justify-self-end"); }
	Derived& justify_self_stretch() { return add("justify-self-stretch"); }
	Derived& self_auto() { return add("self-auto"); }
	Derived& self_start() { return add("self-start"); }
	Derived& self_center() { return add("self-center"); }
	Derived& self_end() { return add("self-end"); }
	Derived& self_stretch() { return add("self-stretch"); }
	Derived& content_start() { return add("content-start"); }
	Derived& content_center() { return add("content-center"); }
	Derived& content_end() { return add("content-end"); }
	Derived& content_between() { return add("content-between"); }
	Derived& content_around() { return add("content-around"); }
	Derived& content_evenly() { return add("content-evenly"); }
	Derived& content_stretch() { return add("content-stretch"); }
	Derived& order(int value) {
		char buf[32];
		snprintf(buf, sizeof(buf), "order-%d", value);
		return add(buf);
	}
	Derived& order_first() { return add("order-first"); }
	Derived& order_last() { return add("order-last"); }
	Derived& order_none() { return add("order-none"); }
	Derived& absolute() { return add("absolute"); }
	Derived& relative() { return add("relative"); }
	Derived& inset(const char* value) { return addPrefixed("inset-", value); }
	Derived& inset_x(const char* value) { return addPrefixed("inset-x-", value); }
	Derived& inset_y(const char* value) { return addPrefixed("inset-y-", value); }
	Derived& overflow_hidden() { return add("overflow-hidden"); }
	Derived& overflow_visible() { return add("overflow-visible"); }

	/* Colors */
	Derived& bg(const char* color) { return addPrefixed("bg-", color); }
	Derived& bg(Color color) { return addColor("bg-", color); }
	Derived& text_color(const char* color) { return addPrefixed("text-", color); }
	Derived& text_color(Color color) { return addColor("text-", color); }
	Derived& border_color(const char* color) { return addPrefixed("border-", color); }
	Derived& border_color(Color color) { return addColor("border-", color); }
	Derived& from(const char* color) { return addPrefixed("from-", color); }
	Derived& from(Color color) { return addColor("from-", color); }
	Derived& via(const char* color) { return addPrefixed("via-", color); }
	Derived& via(Color color) { return addColor("via-", color); }
	Derived& to(const char* color) { return addPrefixed("to-", color); }
	Derived& to(Color color) { return addColor("to-", color); }
	Derived& shadow_color(const char* color) { return addPrefixed("shadow-", color); }
	Derived& shadow_color(Color color) { return addColor("shadow-", color); }

	/* Typography */
	Derived& text_left() { return add("text-left"); }
	Derived& text_center() { return add("text-center"); }
	Derived& text_right() { return add("text-right"); }
	Derived& text_xs() { return add("text-xs"); }
	Derived& text_sm() { return add("text-sm"); }
	Derived& text_base() { return add("text-base"); }
	Derived& text_lg() { return add("text-lg"); }
	Derived& text_xl() { return add("text-xl"); }
	Derived& text_2xl() { return add("text-2xl"); }
	Derived& text_3xl() { return add("text-3xl"); }
	Derived& text_4xl() { return add("text-4xl"); }
	Derived& text_5xl() { return add("text-5xl"); }
	Derived& text_6xl() { return add("text-6xl"); }
	Derived& font_normal() { return add("font-normal"); }
	Derived& font_medium() { return add("font-medium"); }
	Derived& font_semibold() { return add("font-semibold"); }
	Derived& font_bold() { return add("font-bold"); }
	Derived& font_extrabold() { return add("font-extrabold"); }

	/* Borders, radius, shadows, effects */
	Derived& border() { return add("border"); }
	Derived& border_0() { return add("border-0"); }
	Derived& border_1() { return add("border-1"); }
	Derived& border_2() { return add("border-2"); }
	Derived& border_4() { return add("border-4"); }
	Derived& border_8() { return add("border-8"); }
	Derived& rounded_none() { return add("rounded-none"); }
	Derived& rounded_sm() { return add("rounded-sm"); }
	Derived& rounded() { return add("rounded"); }
	Derived& rounded_md() { return add("rounded-md"); }
	Derived& rounded_lg() { return add("rounded-lg"); }
	Derived& rounded_xl() { return add("rounded-xl"); }
	Derived& rounded_2xl() { return add("rounded-2xl"); }
	Derived& rounded_3xl() { return add("rounded-3xl"); }
	Derived& rounded_full() { return add("rounded-full"); }
	Derived& shadow_none() { return add("shadow-none"); }
	Derived& shadow_sm() { return add("shadow-sm"); }
	Derived& shadow() { return add("shadow"); }
	Derived& shadow_md() { return add("shadow-md"); }
	Derived& shadow_lg() { return add("shadow-lg"); }
	Derived& shadow_xl() { return add("shadow-xl"); }
	Derived& shadow_2xl() { return add("shadow-2xl"); }
	Derived& opacity(int percent) {
		char buf[32];
		snprintf(buf, sizeof(buf), "opacity-%d", percent);
		return add(buf);
	}

	/* Gradients */
	Derived& bg_gradient_to_r() { return add("bg-gradient-to-r"); }
	Derived& bg_gradient_to_l() { return add("bg-gradient-to-l"); }
	Derived& bg_gradient_to_t() { return add("bg-gradient-to-t"); }
	Derived& bg_gradient_to_b() { return add("bg-gradient-to-b"); }
	Derived& bg_gradient_to_br() { return add("bg-gradient-to-br"); }
	Derived& bg_gradient_to_bl() { return add("bg-gradient-to-bl"); }
	Derived& bg_gradient_to_tr() { return add("bg-gradient-to-tr"); }
	Derived& bg_gradient_to_tl() { return add("bg-gradient-to-tl"); }
	Derived& bg_linear_45() { return add("bg-linear-45"); }
	Derived& bg_radial() { return add("bg-radial"); }
	Derived& bg_conic() { return add("bg-conic"); }
	Derived& to_70() { return add("to-70%"); }

	/* Sizing and spacing scale: p_4 -> p-4, gap_2 -> gap-2, w_full -> w-full */
	Derived& w_full() { return add("w-full"); }
	Derived& h_full() { return add("h-full"); }
	Derived& size_full() { return add("w-full").add("h-full"); }

#define EWOK_TW_SCALE_ONE(NAME, TOKEN, N) \
	Derived& NAME##_##N() { return add(TOKEN #N); }
#define EWOK_TW_SCALE_LIST(NAME, TOKEN) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 0) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 1) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 2) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 3) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 4) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 5) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 6) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 7) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 8) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 9) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 10) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 11) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 12) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 16) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 20) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 24) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 32) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 40) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 48) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 56) \
	EWOK_TW_SCALE_ONE(NAME, TOKEN, 64)

	EWOK_TW_SCALE_LIST(p, "p-")
	EWOK_TW_SCALE_LIST(px, "px-")
	EWOK_TW_SCALE_LIST(py, "py-")
	EWOK_TW_SCALE_LIST(pt, "pt-")
	EWOK_TW_SCALE_LIST(pr, "pr-")
	EWOK_TW_SCALE_LIST(pb, "pb-")
	EWOK_TW_SCALE_LIST(pl, "pl-")
	EWOK_TW_SCALE_LIST(m, "m-")
	EWOK_TW_SCALE_LIST(mx, "mx-")
	EWOK_TW_SCALE_LIST(my, "my-")
	EWOK_TW_SCALE_LIST(mt, "mt-")
	EWOK_TW_SCALE_LIST(mr, "mr-")
	EWOK_TW_SCALE_LIST(mb, "mb-")
	EWOK_TW_SCALE_LIST(ml, "ml-")
	EWOK_TW_SCALE_LIST(gap, "gap-")
	EWOK_TW_SCALE_LIST(gap_x, "gap-x-")
	EWOK_TW_SCALE_LIST(gap_y, "gap-y-")
	EWOK_TW_SCALE_LIST(w, "w-")
	EWOK_TW_SCALE_LIST(h, "h-")
	EWOK_TW_SCALE_LIST(size, "size-")
	EWOK_TW_SCALE_LIST(min_w, "min-w-")
	EWOK_TW_SCALE_LIST(min_h, "min-h-")
	EWOK_TW_SCALE_LIST(max_w, "max-w-")
	EWOK_TW_SCALE_LIST(max_h, "max-h-")
	EWOK_TW_SCALE_LIST(top, "top-")
	EWOK_TW_SCALE_LIST(right, "right-")
	EWOK_TW_SCALE_LIST(bottom, "bottom-")
	EWOK_TW_SCALE_LIST(left, "left-")

#undef EWOK_TW_SCALE_LIST
#undef EWOK_TW_SCALE_ONE

	/* State and responsive variants: .hover([](Tw& s) { s.bg("blue-600"); }) */
	template <typename F> Derived& hover(F fn) { return variant("hover:", fn); }
	template <typename F> Derived& active(F fn) { return variant("active:", fn); }
	template <typename F> Derived& focus(F fn) { return variant("focus:", fn); }
	template <typename F> Derived& disabled(F fn) { return variant("disabled:", fn); }
	template <typename F> Derived& dark(F fn) { return variant("dark:", fn); }
	template <typename F> Derived& first(F fn) { return variant("first:", fn); }
	template <typename F> Derived& last(F fn) { return variant("last:", fn); }
	template <typename F> Derived& odd(F fn) { return variant("odd:", fn); }
	template <typename F> Derived& even(F fn) { return variant("even:", fn); }
	template <typename F> Derived& indeterminate(F fn) { return variant("indeterminate:", fn); }
	template <typename F> Derived& selected(F fn) { return variant("selected:", fn); }
	template <typename F> Derived& expanded(F fn) { return variant("aria-expanded:", fn); }
	template <typename F> Derived& pressed(F fn) { return variant("aria-pressed:", fn); }
	template <typename F> Derived& checked(F fn) { return variant("checked:", fn); }
	template <typename F> Derived& focus_visible(F fn) { return variant("focus-visible:", fn); }
	template <typename F> Derived& focus_within(F fn) { return variant("focus-within:", fn); }
	template <typename F> Derived& sm(F fn) { return variant("sm:", fn); }
	template <typename F> Derived& md(F fn) { return variant("md:", fn); }
	template <typename F> Derived& lg(F fn) { return variant("lg:", fn); }
	template <typename F> Derived& xl(F fn) { return variant("xl:", fn); }
	template <typename F> Derived& xxl(F fn) { return variant("2xl:", fn); }
};


/* ---------------------------------------------------------------------------
 * Categorized Tailwind builders.
 *
 * Each proxy derives from the underlying Builder (Element / Tw) and returns
 * itself from its own methods, so both styles chain naturally:
 *
 *   div().layout().relative().overflow_hidden()
 *        .spacing().padding("4").margin_x("auto")
 *        .backgrounds().color("slate-900")
 *        .typography().text_color("white").font_bold()
 *        .borders().rounded("xl")
 *        .transitions().transition().duration("300");
 *
 * The original flat methods (p_4(), bg(), flex_col(), ...) are unchanged.
 * ------------------------------------------------------------------------- */

#define EWUI_CAT_TOK(CLS, NAME, TOKEN) \
	CLS& NAME() { this->add(TOKEN); return *this; }
#define EWUI_CAT_PFX(CLS, NAME, PREFIX) \
	CLS& NAME(const char* value) { this->addValue(PREFIX, value); return *this; }
#define EWUI_CAT_INT(CLS, NAME, PREFIX) \
	CLS& NAME(int value) { this->addInt(PREFIX, value); return *this; }

template <typename Derived>
class LayoutOps: public Derived {
public:
	explicit LayoutOps(const Derived& base): Derived(base) {}

	/* Display */
	EWUI_CAT_TOK(LayoutOps, block, "block")
	EWUI_CAT_TOK(LayoutOps, inline_block, "inline-block")
	EWUI_CAT_TOK(LayoutOps, inline_display, "inline")
	EWUI_CAT_TOK(LayoutOps, hidden, "hidden")
	EWUI_CAT_TOK(LayoutOps, contents, "contents")

	/* Position */
	EWUI_CAT_TOK(LayoutOps, relative, "relative")
	EWUI_CAT_TOK(LayoutOps, absolute, "absolute")
	EWUI_CAT_TOK(LayoutOps, static_position, "static")

	/* Inset */
	EWUI_CAT_PFX(LayoutOps, inset, "inset-")
	EWUI_CAT_PFX(LayoutOps, inset_x, "inset-x-")
	EWUI_CAT_PFX(LayoutOps, inset_y, "inset-y-")
	EWUI_CAT_PFX(LayoutOps, top, "top-")
	EWUI_CAT_PFX(LayoutOps, right, "right-")
	EWUI_CAT_PFX(LayoutOps, bottom, "bottom-")
	EWUI_CAT_PFX(LayoutOps, left, "left-")

	/* Overflow */
	EWUI_CAT_PFX(LayoutOps, overflow, "overflow-")
	EWUI_CAT_PFX(LayoutOps, overflow_x, "overflow-x-")
	EWUI_CAT_PFX(LayoutOps, overflow_y, "overflow-y-")
	EWUI_CAT_TOK(LayoutOps, overflow_visible, "overflow-visible")
	EWUI_CAT_TOK(LayoutOps, overflow_hidden, "overflow-hidden")
	EWUI_CAT_TOK(LayoutOps, overflow_clip, "overflow-clip")
	EWUI_CAT_TOK(LayoutOps, overflow_scroll, "overflow-scroll")
	EWUI_CAT_TOK(LayoutOps, overflow_auto, "overflow-auto")
	EWUI_CAT_TOK(LayoutOps, overflow_x_hidden, "overflow-x-hidden")
	EWUI_CAT_TOK(LayoutOps, overflow_y_hidden, "overflow-y-hidden")
	EWUI_CAT_TOK(LayoutOps, overflow_x_clip, "overflow-x-clip")
	EWUI_CAT_TOK(LayoutOps, overflow_y_clip, "overflow-y-clip")
	EWUI_CAT_TOK(LayoutOps, overflow_x_auto, "overflow-x-auto")
	EWUI_CAT_TOK(LayoutOps, overflow_y_auto, "overflow-y-auto")
};

template <typename Derived>
class FlexboxGridOps: public Derived {
public:
	explicit FlexboxGridOps(const Derived& base): Derived(base) {}

	/* Flex & Grid display */
	EWUI_CAT_TOK(FlexboxGridOps, flex, "flex-row")
	EWUI_CAT_TOK(FlexboxGridOps, inline_flex, "inline-flex")
	EWUI_CAT_TOK(FlexboxGridOps, grid, "grid")
	EWUI_CAT_TOK(FlexboxGridOps, inline_grid, "inline-grid")

	/* Flex direction / wrap */
	EWUI_CAT_TOK(FlexboxGridOps, flex_row, "flex-row")
	EWUI_CAT_TOK(FlexboxGridOps, flex_col, "flex-col")
	EWUI_CAT_TOK(FlexboxGridOps, flex_row_reverse, "flex-row-reverse")
	EWUI_CAT_TOK(FlexboxGridOps, flex_col_reverse, "flex-col-reverse")
	EWUI_CAT_TOK(FlexboxGridOps, flex_wrap, "flex-wrap")
	EWUI_CAT_TOK(FlexboxGridOps, flex_wrap_reverse, "flex-wrap-reverse")
	EWUI_CAT_TOK(FlexboxGridOps, flex_nowrap, "flex-nowrap")

	/* Flex item */
	EWUI_CAT_TOK(FlexboxGridOps, flex_1, "flex-1")
	EWUI_CAT_TOK(FlexboxGridOps, flex_auto, "flex-auto")
	EWUI_CAT_TOK(FlexboxGridOps, flex_none, "flex-none")
	EWUI_CAT_TOK(FlexboxGridOps, grow, "grow")
	EWUI_CAT_TOK(FlexboxGridOps, grow_0, "grow-0")
	EWUI_CAT_PFX(FlexboxGridOps, grow_by, "grow-")
	EWUI_CAT_TOK(FlexboxGridOps, shrink, "shrink")
	EWUI_CAT_TOK(FlexboxGridOps, shrink_0, "shrink-0")
	EWUI_CAT_PFX(FlexboxGridOps, shrink_by, "shrink-")
	EWUI_CAT_PFX(FlexboxGridOps, basis, "basis-")
	EWUI_CAT_TOK(FlexboxGridOps, basis_auto, "basis-auto")
	EWUI_CAT_TOK(FlexboxGridOps, basis_full, "basis-full")

	/* Order */
	EWUI_CAT_INT(FlexboxGridOps, order, "order-")
	EWUI_CAT_TOK(FlexboxGridOps, order_first, "order-first")
	EWUI_CAT_TOK(FlexboxGridOps, order_last, "order-last")
	EWUI_CAT_TOK(FlexboxGridOps, order_none, "order-none")

	/* Grid columns / rows / placement */
	EWUI_CAT_INT(FlexboxGridOps, grid_cols, "grid-cols-")
	EWUI_CAT_INT(FlexboxGridOps, grid_rows, "grid-rows-")
	FlexboxGridOps& grid_cols_template(const char* value) {
		this->addWrapped("grid-cols-[", value, "]");
		return *this;
	}
	FlexboxGridOps& grid_rows_template(const char* value) {
		this->addWrapped("grid-rows-[", value, "]");
		return *this;
	}
	EWUI_CAT_INT(FlexboxGridOps, col_span, "col-span-")
	EWUI_CAT_INT(FlexboxGridOps, row_span, "row-span-")
	EWUI_CAT_TOK(FlexboxGridOps, col_span_full, "col-span-full")
	EWUI_CAT_TOK(FlexboxGridOps, row_span_full, "row-span-full")
	EWUI_CAT_INT(FlexboxGridOps, col_start, "col-start-")
	EWUI_CAT_INT(FlexboxGridOps, row_start, "row-start-")
	EWUI_CAT_INT(FlexboxGridOps, col_end, "col-end-")
	EWUI_CAT_INT(FlexboxGridOps, row_end, "row-end-")
	EWUI_CAT_TOK(FlexboxGridOps, grid_flow_row, "grid-flow-row")
	EWUI_CAT_TOK(FlexboxGridOps, grid_flow_col, "grid-flow-col")
	EWUI_CAT_TOK(FlexboxGridOps, grid_flow_dense, "grid-flow-dense")
	EWUI_CAT_TOK(FlexboxGridOps, grid_flow_row_dense, "grid-flow-row-dense")
	EWUI_CAT_TOK(FlexboxGridOps, grid_flow_col_dense, "grid-flow-col-dense")
	EWUI_CAT_PFX(FlexboxGridOps, auto_cols, "auto-cols-")
	EWUI_CAT_PFX(FlexboxGridOps, auto_rows, "auto-rows-")

	/* Alignment */
	EWUI_CAT_TOK(FlexboxGridOps, items_start, "items-start")
	EWUI_CAT_TOK(FlexboxGridOps, items_center, "items-center")
	EWUI_CAT_TOK(FlexboxGridOps, items_end, "items-end")
	EWUI_CAT_TOK(FlexboxGridOps, items_stretch, "items-stretch")
	EWUI_CAT_TOK(FlexboxGridOps, justify_start, "justify-start")
	EWUI_CAT_TOK(FlexboxGridOps, justify_center, "justify-center")
	EWUI_CAT_TOK(FlexboxGridOps, justify_end, "justify-end")
	EWUI_CAT_TOK(FlexboxGridOps, justify_between, "justify-between")
	EWUI_CAT_TOK(FlexboxGridOps, justify_around, "justify-around")
	EWUI_CAT_TOK(FlexboxGridOps, justify_evenly, "justify-evenly")
	EWUI_CAT_TOK(FlexboxGridOps, justify_items_start, "justify-items-start")
	EWUI_CAT_TOK(FlexboxGridOps, justify_items_center, "justify-items-center")
	EWUI_CAT_TOK(FlexboxGridOps, justify_items_end, "justify-items-end")
	EWUI_CAT_TOK(FlexboxGridOps, justify_items_stretch, "justify-items-stretch")
	EWUI_CAT_TOK(FlexboxGridOps, justify_self_start, "justify-self-start")
	EWUI_CAT_TOK(FlexboxGridOps, justify_self_center, "justify-self-center")
	EWUI_CAT_TOK(FlexboxGridOps, justify_self_end, "justify-self-end")
	EWUI_CAT_TOK(FlexboxGridOps, justify_self_stretch, "justify-self-stretch")
	EWUI_CAT_TOK(FlexboxGridOps, self_auto, "self-auto")
	EWUI_CAT_TOK(FlexboxGridOps, self_start, "self-start")
	EWUI_CAT_TOK(FlexboxGridOps, self_center, "self-center")
	EWUI_CAT_TOK(FlexboxGridOps, self_end, "self-end")
	EWUI_CAT_TOK(FlexboxGridOps, self_stretch, "self-stretch")
	EWUI_CAT_TOK(FlexboxGridOps, content_start, "content-start")
	EWUI_CAT_TOK(FlexboxGridOps, content_center, "content-center")
	EWUI_CAT_TOK(FlexboxGridOps, content_end, "content-end")
	EWUI_CAT_TOK(FlexboxGridOps, content_between, "content-between")
	EWUI_CAT_TOK(FlexboxGridOps, content_around, "content-around")
	EWUI_CAT_TOK(FlexboxGridOps, content_evenly, "content-evenly")
	EWUI_CAT_TOK(FlexboxGridOps, content_stretch, "content-stretch")
	EWUI_CAT_TOK(FlexboxGridOps, place_items_start, "place-items-start")
	EWUI_CAT_TOK(FlexboxGridOps, place_items_center, "place-items-center")
	EWUI_CAT_TOK(FlexboxGridOps, place_items_end, "place-items-end")
	EWUI_CAT_TOK(FlexboxGridOps, place_items_stretch, "place-items-stretch")
	EWUI_CAT_TOK(FlexboxGridOps, place_content_start, "place-content-start")
	EWUI_CAT_TOK(FlexboxGridOps, place_content_center, "place-content-center")
	EWUI_CAT_TOK(FlexboxGridOps, place_content_end, "place-content-end")
	EWUI_CAT_TOK(FlexboxGridOps, place_content_between, "place-content-between")
	EWUI_CAT_TOK(FlexboxGridOps, place_content_around, "place-content-around")
	EWUI_CAT_TOK(FlexboxGridOps, place_content_evenly, "place-content-evenly")
	EWUI_CAT_TOK(FlexboxGridOps, place_content_stretch, "place-content-stretch")
	EWUI_CAT_TOK(FlexboxGridOps, place_self_start, "place-self-start")
	EWUI_CAT_TOK(FlexboxGridOps, place_self_center, "place-self-center")
	EWUI_CAT_TOK(FlexboxGridOps, place_self_end, "place-self-end")
	EWUI_CAT_TOK(FlexboxGridOps, place_self_stretch, "place-self-stretch")

	/* Gap */
	EWUI_CAT_PFX(FlexboxGridOps, gap, "gap-")
	EWUI_CAT_PFX(FlexboxGridOps, gap_x, "gap-x-")
	EWUI_CAT_PFX(FlexboxGridOps, gap_y, "gap-y-")
};

template <typename Derived>
class SpacingOps: public Derived {
public:
	explicit SpacingOps(const Derived& base): Derived(base) {}

	/* Padding */
	EWUI_CAT_PFX(SpacingOps, padding, "p-")
	EWUI_CAT_PFX(SpacingOps, padding_x, "px-")
	EWUI_CAT_PFX(SpacingOps, padding_y, "py-")
	EWUI_CAT_PFX(SpacingOps, padding_top, "pt-")
	EWUI_CAT_PFX(SpacingOps, padding_right, "pr-")
	EWUI_CAT_PFX(SpacingOps, padding_bottom, "pb-")
	EWUI_CAT_PFX(SpacingOps, padding_left, "pl-")
	EWUI_CAT_PFX(SpacingOps, p, "p-")
	EWUI_CAT_PFX(SpacingOps, px, "px-")
	EWUI_CAT_PFX(SpacingOps, py, "py-")
	EWUI_CAT_PFX(SpacingOps, pt, "pt-")
	EWUI_CAT_PFX(SpacingOps, pr, "pr-")
	EWUI_CAT_PFX(SpacingOps, pb, "pb-")
	EWUI_CAT_PFX(SpacingOps, pl, "pl-")

	/* Margin (leading '-' is allowed, e.g. margin("-4") or margin_x("auto")) */
	EWUI_CAT_PFX(SpacingOps, margin, "m-")
	EWUI_CAT_PFX(SpacingOps, margin_x, "mx-")
	EWUI_CAT_PFX(SpacingOps, margin_y, "my-")
	EWUI_CAT_PFX(SpacingOps, margin_top, "mt-")
	EWUI_CAT_PFX(SpacingOps, margin_right, "mr-")
	EWUI_CAT_PFX(SpacingOps, margin_bottom, "mb-")
	EWUI_CAT_PFX(SpacingOps, margin_left, "ml-")
	EWUI_CAT_PFX(SpacingOps, m, "m-")
	EWUI_CAT_PFX(SpacingOps, mx, "mx-")
	EWUI_CAT_PFX(SpacingOps, my, "my-")
	EWUI_CAT_PFX(SpacingOps, mt, "mt-")
	EWUI_CAT_PFX(SpacingOps, mr, "mr-")
	EWUI_CAT_PFX(SpacingOps, mb, "mb-")
	EWUI_CAT_PFX(SpacingOps, ml, "ml-")
	EWUI_CAT_TOK(SpacingOps, margin_auto, "m-auto")
	EWUI_CAT_TOK(SpacingOps, margin_x_auto, "mx-auto")
	EWUI_CAT_TOK(SpacingOps, margin_y_auto, "my-auto")

	/* Space between */
	EWUI_CAT_PFX(SpacingOps, space_x, "space-x-")
	EWUI_CAT_PFX(SpacingOps, space_y, "space-y-")
	EWUI_CAT_TOK(SpacingOps, space_x_reverse, "space-x-reverse")
	EWUI_CAT_TOK(SpacingOps, space_y_reverse, "space-y-reverse")
};

template <typename Derived>
class SizingOps: public Derived {
public:
	explicit SizingOps(const Derived& base): Derived(base) {}

	EWUI_CAT_PFX(SizingOps, width, "w-")
	EWUI_CAT_PFX(SizingOps, height, "h-")
	EWUI_CAT_PFX(SizingOps, size, "size-")
	EWUI_CAT_PFX(SizingOps, min_width, "min-w-")
	EWUI_CAT_PFX(SizingOps, min_height, "min-h-")
	EWUI_CAT_PFX(SizingOps, max_width, "max-w-")
	EWUI_CAT_PFX(SizingOps, max_height, "max-h-")
	EWUI_CAT_TOK(SizingOps, width_full, "w-full")
	EWUI_CAT_TOK(SizingOps, height_full, "h-full")
	SizingOps& size_full() { this->add("w-full"); this->add("h-full"); return *this; }
	EWUI_CAT_TOK(SizingOps, width_screen, "w-screen")
	EWUI_CAT_TOK(SizingOps, height_screen, "h-screen")
	EWUI_CAT_TOK(SizingOps, width_fit, "w-fit")
	EWUI_CAT_TOK(SizingOps, height_fit, "h-fit")
	EWUI_CAT_TOK(SizingOps, width_auto, "w-auto")
	EWUI_CAT_TOK(SizingOps, height_auto, "h-auto")
};

template <typename Derived>
class TypographyOps: public Derived {
public:
	explicit TypographyOps(const Derived& base): Derived(base) {}

	/* Font family / weight / style */
	EWUI_CAT_TOK(TypographyOps, font_sans, "font-sans")
	EWUI_CAT_TOK(TypographyOps, font_serif, "font-serif")
	EWUI_CAT_TOK(TypographyOps, font_mono, "font-mono")
	EWUI_CAT_PFX(TypographyOps, font_weight, "font-")
	EWUI_CAT_TOK(TypographyOps, font_thin, "font-thin")
	EWUI_CAT_TOK(TypographyOps, font_normal, "font-normal")
	EWUI_CAT_TOK(TypographyOps, font_medium, "font-medium")
	EWUI_CAT_TOK(TypographyOps, font_semibold, "font-semibold")
	EWUI_CAT_TOK(TypographyOps, font_bold, "font-bold")
	EWUI_CAT_TOK(TypographyOps, font_extrabold, "font-extrabold")
	EWUI_CAT_TOK(TypographyOps, font_black, "font-black")
	EWUI_CAT_TOK(TypographyOps, italic, "italic")
	EWUI_CAT_TOK(TypographyOps, not_italic, "not-italic")

	/* Size / alignment / color (text-* family split by purpose) */
	EWUI_CAT_PFX(TypographyOps, font_size, "text-")
	EWUI_CAT_PFX(TypographyOps, text_size, "text-")
	EWUI_CAT_TOK(TypographyOps, text_xs, "text-xs")
	EWUI_CAT_TOK(TypographyOps, text_sm, "text-sm")
	EWUI_CAT_TOK(TypographyOps, text_base, "text-base")
	EWUI_CAT_TOK(TypographyOps, text_lg, "text-lg")
	EWUI_CAT_TOK(TypographyOps, text_xl, "text-xl")
	EWUI_CAT_TOK(TypographyOps, text_2xl, "text-2xl")
	EWUI_CAT_TOK(TypographyOps, text_3xl, "text-3xl")
	EWUI_CAT_TOK(TypographyOps, text_4xl, "text-4xl")
	EWUI_CAT_TOK(TypographyOps, text_5xl, "text-5xl")
	EWUI_CAT_TOK(TypographyOps, text_6xl, "text-6xl")
	EWUI_CAT_TOK(TypographyOps, text_7xl, "text-7xl")
	EWUI_CAT_TOK(TypographyOps, text_8xl, "text-8xl")
	EWUI_CAT_TOK(TypographyOps, text_9xl, "text-9xl")
	EWUI_CAT_TOK(TypographyOps, text_left, "text-left")
	EWUI_CAT_TOK(TypographyOps, text_center, "text-center")
	EWUI_CAT_TOK(TypographyOps, text_right, "text-right")
	TypographyOps& text_color(const char* value) {
		this->addPrefixed("text-", value);
		return *this;
	}
	TypographyOps& text_color(Color color) {
		this->addColor("text-", color);
		return *this;
	}

	/* Transform / decoration / overflow */
	EWUI_CAT_TOK(TypographyOps, uppercase, "uppercase")
	EWUI_CAT_TOK(TypographyOps, lowercase, "lowercase")
	EWUI_CAT_TOK(TypographyOps, capitalize, "capitalize")
	EWUI_CAT_TOK(TypographyOps, normal_case, "normal-case")
	EWUI_CAT_TOK(TypographyOps, underline, "underline")
	EWUI_CAT_TOK(TypographyOps, overline, "overline")
	EWUI_CAT_TOK(TypographyOps, line_through, "line-through")
	EWUI_CAT_TOK(TypographyOps, no_underline, "no-underline")
	EWUI_CAT_PFX(TypographyOps, decoration, "decoration-")
	EWUI_CAT_PFX(TypographyOps, underline_offset, "underline-offset-")
	EWUI_CAT_TOK(TypographyOps, truncate, "truncate")
	EWUI_CAT_TOK(TypographyOps, text_ellipsis, "text-ellipsis")
	EWUI_CAT_TOK(TypographyOps, text_clip, "text-clip")
	EWUI_CAT_TOK(TypographyOps, whitespace_nowrap, "whitespace-nowrap")
	EWUI_CAT_TOK(TypographyOps, whitespace_normal, "whitespace-normal")

	/* Line height / text shadow */
	EWUI_CAT_PFX(TypographyOps, leading, "leading-")
	EWUI_CAT_TOK(TypographyOps, text_shadow, "text-shadow")
	EWUI_CAT_PFX(TypographyOps, text_shadow_size, "text-shadow-")
	EWUI_CAT_TOK(TypographyOps, text_shadow_none, "text-shadow-none")
};

template <typename Derived>
class BackgroundsOps: public Derived {
public:
	explicit BackgroundsOps(const Derived& base): Derived(base) {}

	BackgroundsOps& color(const char* value) {
		this->addPrefixed("bg-", value);
		return *this;
	}
	BackgroundsOps& color(Color color) {
		this->addColor("bg-", color);
		return *this;
	}
	BackgroundsOps& bg_color(const char* value) { return color(value); }
	BackgroundsOps& bg_color(Color c) { return color(c); }

	/* Gradients */
	EWUI_CAT_TOK(BackgroundsOps, gradient_to_r, "bg-gradient-to-r")
	EWUI_CAT_TOK(BackgroundsOps, gradient_to_l, "bg-gradient-to-l")
	EWUI_CAT_TOK(BackgroundsOps, gradient_to_t, "bg-gradient-to-t")
	EWUI_CAT_TOK(BackgroundsOps, gradient_to_b, "bg-gradient-to-b")
	EWUI_CAT_TOK(BackgroundsOps, gradient_to_br, "bg-gradient-to-br")
	EWUI_CAT_TOK(BackgroundsOps, gradient_to_bl, "bg-gradient-to-bl")
	EWUI_CAT_TOK(BackgroundsOps, gradient_to_tr, "bg-gradient-to-tr")
	EWUI_CAT_TOK(BackgroundsOps, gradient_to_tl, "bg-gradient-to-tl")
	EWUI_CAT_TOK(BackgroundsOps, linear_45, "bg-linear-45")
	EWUI_CAT_TOK(BackgroundsOps, radial, "bg-radial")
	EWUI_CAT_TOK(BackgroundsOps, conic, "bg-conic")
	BackgroundsOps& from(const char* value) { this->addPrefixed("from-", value); return *this; }
	BackgroundsOps& from(Color color) { this->addColor("from-", color); return *this; }
	BackgroundsOps& via(const char* value) { this->addPrefixed("via-", value); return *this; }
	BackgroundsOps& via(Color color) { this->addColor("via-", color); return *this; }
	BackgroundsOps& to(const char* value) { this->addPrefixed("to-", value); return *this; }
	BackgroundsOps& to(Color color) { this->addColor("to-", color); return *this; }
	EWUI_CAT_PFX(BackgroundsOps, stop_to, "to-")

	/* Image / size / position / repeat */
	EWUI_CAT_TOK(BackgroundsOps, image_none, "bg-none")
	BackgroundsOps& image_url(const char* url) {
		std::string token("bg-[url('");
		token += url;
		token += "')]";
		this->add(token.c_str());
		return *this;
	}
	EWUI_CAT_PFX(BackgroundsOps, image, "bg-")
	EWUI_CAT_PFX(BackgroundsOps, size, "bg-")
	EWUI_CAT_PFX(BackgroundsOps, position, "bg-")
	EWUI_CAT_TOK(BackgroundsOps, repeat, "bg-repeat")
	EWUI_CAT_TOK(BackgroundsOps, no_repeat, "bg-no-repeat")
	EWUI_CAT_TOK(BackgroundsOps, repeat_x, "bg-repeat-x")
	EWUI_CAT_TOK(BackgroundsOps, repeat_y, "bg-repeat-y")
	EWUI_CAT_TOK(BackgroundsOps, size_auto, "bg-auto")
	EWUI_CAT_TOK(BackgroundsOps, size_cover, "bg-cover")
	EWUI_CAT_TOK(BackgroundsOps, size_contain, "bg-contain")
	EWUI_CAT_TOK(BackgroundsOps, position_center, "bg-center")
	EWUI_CAT_TOK(BackgroundsOps, position_top, "bg-top")
	EWUI_CAT_TOK(BackgroundsOps, position_bottom, "bg-bottom")
	EWUI_CAT_TOK(BackgroundsOps, position_left, "bg-left")
	EWUI_CAT_TOK(BackgroundsOps, position_right, "bg-right")
	EWUI_CAT_TOK(BackgroundsOps, position_top_left, "bg-top-left")

	/* Background blend mode */
	EWUI_CAT_PFX(BackgroundsOps, blend_mode, "bg-blend-")
};

template <typename Derived>
class BordersOps: public Derived {
public:
	explicit BordersOps(const Derived& base): Derived(base) {}

	/* Border width (all sides and per-side) */
	EWUI_CAT_TOK(BordersOps, border, "border")
	EWUI_CAT_PFX(BordersOps, width, "border-")
	EWUI_CAT_PFX(BordersOps, width_t, "border-t-")
	EWUI_CAT_PFX(BordersOps, width_r, "border-r-")
	EWUI_CAT_PFX(BordersOps, width_b, "border-b-")
	EWUI_CAT_PFX(BordersOps, width_l, "border-l-")
	EWUI_CAT_PFX(BordersOps, width_x, "border-x-")
	EWUI_CAT_PFX(BordersOps, width_y, "border-y-")
	EWUI_CAT_TOK(BordersOps, width_0, "border-0")
	EWUI_CAT_TOK(BordersOps, width_1, "border-1")
	EWUI_CAT_TOK(BordersOps, width_2, "border-2")
	EWUI_CAT_TOK(BordersOps, width_4, "border-4")
	EWUI_CAT_TOK(BordersOps, width_8, "border-8")

	/* Border color */
	BordersOps& color(const char* value) { this->addPrefixed("border-", value); return *this; }
	BordersOps& color(Color color) { this->addColor("border-", color); return *this; }
	EWUI_CAT_PFX(BordersOps, color_t, "border-t-")
	EWUI_CAT_PFX(BordersOps, color_r, "border-r-")
	EWUI_CAT_PFX(BordersOps, color_b, "border-b-")
	EWUI_CAT_PFX(BordersOps, color_l, "border-l-")
	EWUI_CAT_PFX(BordersOps, color_x, "border-x-")
	EWUI_CAT_PFX(BordersOps, color_y, "border-y-")

	/* Border radius */
	EWUI_CAT_TOK(BordersOps, rounded, "rounded")
	EWUI_CAT_PFX(BordersOps, radius, "rounded-")
	EWUI_CAT_PFX(BordersOps, radius_t, "rounded-t-")
	EWUI_CAT_PFX(BordersOps, radius_r, "rounded-r-")
	EWUI_CAT_PFX(BordersOps, radius_b, "rounded-b-")
	EWUI_CAT_PFX(BordersOps, radius_l, "rounded-l-")
	EWUI_CAT_PFX(BordersOps, radius_tl, "rounded-tl-")
	EWUI_CAT_PFX(BordersOps, radius_tr, "rounded-tr-")
	EWUI_CAT_PFX(BordersOps, radius_br, "rounded-br-")
	EWUI_CAT_PFX(BordersOps, radius_bl, "rounded-bl-")
	EWUI_CAT_TOK(BordersOps, rounded_none, "rounded-none")
	EWUI_CAT_TOK(BordersOps, rounded_sm, "rounded-sm")
	EWUI_CAT_TOK(BordersOps, rounded_md, "rounded-md")
	EWUI_CAT_TOK(BordersOps, rounded_lg, "rounded-lg")
	EWUI_CAT_TOK(BordersOps, rounded_xl, "rounded-xl")
	EWUI_CAT_TOK(BordersOps, rounded_2xl, "rounded-2xl")
	EWUI_CAT_TOK(BordersOps, rounded_3xl, "rounded-3xl")
	EWUI_CAT_TOK(BordersOps, rounded_full, "rounded-full")

	/* Outline */
	EWUI_CAT_TOK(BordersOps, outline, "outline")
	EWUI_CAT_TOK(BordersOps, outline_none, "outline-none")
	EWUI_CAT_PFX(BordersOps, outline_width, "outline-")
	BordersOps& outline_color(const char* value) { this->addPrefixed("outline-", value); return *this; }
	BordersOps& outline_color(Color color) { this->addColor("outline-", color); return *this; }
	EWUI_CAT_PFX(BordersOps, outline_offset, "outline-offset-")
	EWUI_CAT_PFX(BordersOps, outline_style, "outline-")

	/* Ring */
	EWUI_CAT_TOK(BordersOps, ring, "ring")
	EWUI_CAT_PFX(BordersOps, ring_width, "ring-")
	BordersOps& ring_color(const char* value) { this->addPrefixed("ring-", value); return *this; }
	BordersOps& ring_color(Color color) { this->addColor("ring-", color); return *this; }
	EWUI_CAT_TOK(BordersOps, ring_inset, "ring-inset")
	EWUI_CAT_PFX(BordersOps, ring_offset_width, "ring-offset-")
	BordersOps& ring_offset_color(const char* value) { this->addPrefixed("ring-offset-", value); return *this; }
	BordersOps& ring_offset_color(Color color) { this->addColor("ring-offset-", color); return *this; }
};

template <typename Derived>
class EffectsOps: public Derived {
public:
	explicit EffectsOps(const Derived& base): Derived(base) {}

	/* Shadows */
	EWUI_CAT_TOK(EffectsOps, shadow, "shadow")
	EWUI_CAT_TOK(EffectsOps, shadow_none, "shadow-none")
	EWUI_CAT_TOK(EffectsOps, shadow_sm, "shadow-sm")
	EWUI_CAT_PFX(EffectsOps, shadow_size, "shadow-")
	EWUI_CAT_TOK(EffectsOps, shadow_md, "shadow-md")
	EWUI_CAT_TOK(EffectsOps, shadow_lg, "shadow-lg")
	EWUI_CAT_TOK(EffectsOps, shadow_xl, "shadow-xl")
	EWUI_CAT_TOK(EffectsOps, shadow_2xl, "shadow-2xl")
	EffectsOps& shadow_color(const char* value) { this->addPrefixed("shadow-", value); return *this; }
	EffectsOps& shadow_color(Color color) { this->addColor("shadow-", color); return *this; }

	/* Opacity */
	EWUI_CAT_PFX(EffectsOps, opacity, "opacity-")
	EWUI_CAT_INT(EffectsOps, opacity_percent, "opacity-")

	/* Blend */
	EWUI_CAT_PFX(EffectsOps, mix_blend_mode, "mix-blend-")

	/* Masks */
	EWUI_CAT_TOK(EffectsOps, mask_none, "mask-none")
	EffectsOps& mask_image_url(const char* url) {
		std::string token("mask-[url('");
		token += url;
		token += "')]";
		this->add(token.c_str());
		return *this;
	}
	EWUI_CAT_PFX(EffectsOps, mask_size, "mask-size-")
	EWUI_CAT_PFX(EffectsOps, mask_position, "mask-position-")
	EWUI_CAT_TOK(EffectsOps, mask_repeat, "mask-repeat")
	EWUI_CAT_TOK(EffectsOps, mask_no_repeat, "mask-no-repeat")
	EWUI_CAT_TOK(EffectsOps, mask_repeat_x, "mask-repeat-x")
	EWUI_CAT_TOK(EffectsOps, mask_repeat_y, "mask-repeat-y")
	EWUI_CAT_PFX(EffectsOps, mask_mode, "mask-")
	EWUI_CAT_PFX(EffectsOps, mask_type, "mask-type-")
	EWUI_CAT_PFX(EffectsOps, mask_composite, "mask-composite-")
	EWUI_CAT_PFX(EffectsOps, mask_clip, "mask-clip-")
	EWUI_CAT_PFX(EffectsOps, mask_origin, "mask-origin-")
};

template <typename Derived>
class FiltersOps: public Derived {
public:
	explicit FiltersOps(const Derived& base): Derived(base) {}

	EWUI_CAT_PFX(FiltersOps, blur, "blur-")
	EWUI_CAT_PFX(FiltersOps, brightness, "brightness-")
	EWUI_CAT_PFX(FiltersOps, contrast, "contrast-")
	EWUI_CAT_PFX(FiltersOps, hue_rotate, "hue-rotate-")
	EWUI_CAT_PFX(FiltersOps, saturate, "saturate-")
	EWUI_CAT_TOK(FiltersOps, grayscale, "grayscale")
	EWUI_CAT_TOK(FiltersOps, grayscale_0, "grayscale-0")
	EWUI_CAT_TOK(FiltersOps, sepia, "sepia")
	EWUI_CAT_TOK(FiltersOps, sepia_0, "sepia-0")
	EWUI_CAT_TOK(FiltersOps, invert, "invert")
	EWUI_CAT_TOK(FiltersOps, invert_0, "invert-0")
	EWUI_CAT_PFX(FiltersOps, drop_shadow, "drop-shadow-")
	EWUI_CAT_TOK(FiltersOps, filter_none, "filter-none")

	EWUI_CAT_PFX(FiltersOps, backdrop_blur, "backdrop-blur-")
	EWUI_CAT_PFX(FiltersOps, backdrop_brightness, "backdrop-brightness-")
	EWUI_CAT_PFX(FiltersOps, backdrop_contrast, "backdrop-contrast-")
	EWUI_CAT_PFX(FiltersOps, backdrop_hue_rotate, "backdrop-hue-rotate-")
	EWUI_CAT_PFX(FiltersOps, backdrop_saturate, "backdrop-saturate-")
	EWUI_CAT_TOK(FiltersOps, backdrop_grayscale, "backdrop-grayscale")
	EWUI_CAT_TOK(FiltersOps, backdrop_grayscale_0, "backdrop-grayscale-0")
	EWUI_CAT_TOK(FiltersOps, backdrop_sepia, "backdrop-sepia")
	EWUI_CAT_TOK(FiltersOps, backdrop_sepia_0, "backdrop-sepia-0")
	EWUI_CAT_TOK(FiltersOps, backdrop_invert, "backdrop-invert")
	EWUI_CAT_TOK(FiltersOps, backdrop_invert_0, "backdrop-invert-0")
	EWUI_CAT_PFX(FiltersOps, backdrop_opacity, "backdrop-opacity-")
	EWUI_CAT_TOK(FiltersOps, backdrop_none, "backdrop-filter-none")
};

template <typename Derived>
class TablesOps: public Derived {
public:
	explicit TablesOps(const Derived& base): Derived(base) {}

	EWUI_CAT_TOK(TablesOps, table, "table")
	EWUI_CAT_TOK(TablesOps, inline_table, "inline-table")
	EWUI_CAT_TOK(TablesOps, caption, "table-caption")
	EWUI_CAT_TOK(TablesOps, cell, "table-cell")
	EWUI_CAT_TOK(TablesOps, row, "table-row")
	EWUI_CAT_TOK(TablesOps, row_group, "table-row-group")
	EWUI_CAT_TOK(TablesOps, header_group, "table-header-group")
	EWUI_CAT_TOK(TablesOps, footer_group, "table-footer-group")
	EWUI_CAT_TOK(TablesOps, column, "table-column")
	EWUI_CAT_TOK(TablesOps, column_group, "table-column-group")
	EWUI_CAT_PFX(TablesOps, layout, "table-")
	EWUI_CAT_TOK(TablesOps, collapse, "border-collapse")
	EWUI_CAT_TOK(TablesOps, separate, "border-separate")
	EWUI_CAT_PFX(TablesOps, spacing, "border-spacing-")
	EWUI_CAT_PFX(TablesOps, spacing_x, "border-spacing-x-")
	EWUI_CAT_PFX(TablesOps, spacing_y, "border-spacing-y-")
	EWUI_CAT_TOK(TablesOps, caption_top, "caption-top")
	EWUI_CAT_TOK(TablesOps, caption_bottom, "caption-bottom")
};

template <typename Derived>
class TransitionsAnimationOps: public Derived {
public:
	explicit TransitionsAnimationOps(const Derived& base): Derived(base) {}

	EWUI_CAT_TOK(TransitionsAnimationOps, transition, "transition")
	EWUI_CAT_TOK(TransitionsAnimationOps, transition_none, "transition-none")
	EWUI_CAT_TOK(TransitionsAnimationOps, transition_all, "transition-all")
	EWUI_CAT_TOK(TransitionsAnimationOps, transition_colors, "transition-colors")
	EWUI_CAT_TOK(TransitionsAnimationOps, transition_transform, "transition-transform")
	EWUI_CAT_TOK(TransitionsAnimationOps, transition_opacity, "transition-opacity")
	EWUI_CAT_PFX(TransitionsAnimationOps, duration, "duration-")
	EWUI_CAT_PFX(TransitionsAnimationOps, animate, "animate-")
	EWUI_CAT_TOK(TransitionsAnimationOps, animate_none, "animate-none")
	EWUI_CAT_TOK(TransitionsAnimationOps, animate_spin, "animate-spin")
	EWUI_CAT_TOK(TransitionsAnimationOps, animate_ping, "animate-ping")
	EWUI_CAT_TOK(TransitionsAnimationOps, animate_pulse, "animate-pulse")
	EWUI_CAT_TOK(TransitionsAnimationOps, animate_bounce, "animate-bounce")
};

template <typename Derived>
class TransformsOps: public Derived {
public:
	explicit TransformsOps(const Derived& base): Derived(base) {}

	EWUI_CAT_TOK(TransformsOps, transform_none, "transform-none")
	EWUI_CAT_TOK(TransformsOps, transform_gpu, "transform-gpu")
	EWUI_CAT_TOK(TransformsOps, transform_cpu, "transform-cpu")
	EWUI_CAT_PFX(TransformsOps, origin, "origin-")
	EWUI_CAT_PFX(TransformsOps, scale, "scale-")
	EWUI_CAT_PFX(TransformsOps, scale_x, "scale-x-")
	EWUI_CAT_PFX(TransformsOps, scale_y, "scale-y-")
	EWUI_CAT_PFX(TransformsOps, rotate, "rotate-")
	EWUI_CAT_PFX(TransformsOps, rotate_x, "rotate-x-")
	EWUI_CAT_PFX(TransformsOps, rotate_y, "rotate-y-")
	EWUI_CAT_PFX(TransformsOps, rotate_z, "rotate-z-")
	EWUI_CAT_PFX(TransformsOps, translate_x, "translate-x-")
	EWUI_CAT_PFX(TransformsOps, translate_y, "translate-y-")
	EWUI_CAT_PFX(TransformsOps, translate_z, "translate-z-")
	EWUI_CAT_PFX(TransformsOps, skew_x, "skew-x-")
	EWUI_CAT_PFX(TransformsOps, skew_y, "skew-y-")
	EWUI_CAT_PFX(TransformsOps, perspective, "perspective-")
	EWUI_CAT_PFX(TransformsOps, perspective_origin, "perspective-origin-")
	EWUI_CAT_PFX(TransformsOps, transform_style, "transform-style-")
	EWUI_CAT_TOK(TransformsOps, transform_style_flat, "transform-style-flat")
	EWUI_CAT_TOK(TransformsOps, transform_style_preserve_3d, "transform-style-preserve-3d")
	EWUI_CAT_TOK(TransformsOps, backface_hidden, "backface-hidden")
	EWUI_CAT_TOK(TransformsOps, backface_visible, "backface-visible")
};

template <typename Derived>
class InteractivityOps: public Derived {
public:
	explicit InteractivityOps(const Derived& base): Derived(base) {}

	EWUI_CAT_PFX(InteractivityOps, pointer_events, "pointer-events-")
	EWUI_CAT_TOK(InteractivityOps, pointer_events_none, "pointer-events-none")
	EWUI_CAT_TOK(InteractivityOps, pointer_events_auto, "pointer-events-auto")
	EWUI_CAT_PFX(InteractivityOps, cursor, "cursor-")
	EWUI_CAT_PFX(InteractivityOps, select, "select-")
	EWUI_CAT_TOK(InteractivityOps, select_none, "select-none")
	EWUI_CAT_TOK(InteractivityOps, select_text, "select-text")
	EWUI_CAT_TOK(InteractivityOps, select_all, "select-all")
	EWUI_CAT_TOK(InteractivityOps, select_auto, "select-auto")
	EWUI_CAT_PFX(InteractivityOps, resize, "resize-")
	EWUI_CAT_TOK(InteractivityOps, resize_none, "resize-none")
	EWUI_CAT_TOK(InteractivityOps, resize_x, "resize-x")
	EWUI_CAT_TOK(InteractivityOps, resize_y, "resize-y")
	EWUI_CAT_TOK(InteractivityOps, resize_both, "resize-both")
	EWUI_CAT_PFX(InteractivityOps, scroll_behavior, "scroll-")
	EWUI_CAT_TOK(InteractivityOps, scroll_smooth, "scroll-smooth")
	EWUI_CAT_TOK(InteractivityOps, scroll_auto, "scroll-auto")
	EWUI_CAT_PFX(InteractivityOps, scroll_margin, "scroll-m-")
	EWUI_CAT_PFX(InteractivityOps, scroll_margin_x, "scroll-mx-")
	EWUI_CAT_PFX(InteractivityOps, scroll_margin_y, "scroll-my-")
	EWUI_CAT_PFX(InteractivityOps, scroll_margin_t, "scroll-mt-")
	EWUI_CAT_PFX(InteractivityOps, scroll_margin_r, "scroll-mr-")
	EWUI_CAT_PFX(InteractivityOps, scroll_margin_b, "scroll-mb-")
	EWUI_CAT_PFX(InteractivityOps, scroll_margin_l, "scroll-ml-")
	EWUI_CAT_PFX(InteractivityOps, scroll_padding, "scroll-p-")
	EWUI_CAT_PFX(InteractivityOps, scroll_padding_x, "scroll-px-")
	EWUI_CAT_PFX(InteractivityOps, scroll_padding_y, "scroll-py-")
	EWUI_CAT_PFX(InteractivityOps, scroll_padding_t, "scroll-pt-")
	EWUI_CAT_PFX(InteractivityOps, scroll_padding_r, "scroll-pr-")
	EWUI_CAT_PFX(InteractivityOps, scroll_padding_b, "scroll-pb-")
	EWUI_CAT_PFX(InteractivityOps, scroll_padding_l, "scroll-pl-")
	EWUI_CAT_TOK(InteractivityOps, snap_none, "snap-none")
	EWUI_CAT_TOK(InteractivityOps, snap_x, "snap-x")
	EWUI_CAT_TOK(InteractivityOps, snap_y, "snap-y")
	EWUI_CAT_TOK(InteractivityOps, snap_both, "snap-both")
	EWUI_CAT_TOK(InteractivityOps, snap_mandatory, "snap-mandatory")
	EWUI_CAT_TOK(InteractivityOps, snap_proximity, "snap-proximity")
	EWUI_CAT_TOK(InteractivityOps, snap_start, "snap-start")
	EWUI_CAT_TOK(InteractivityOps, snap_end, "snap-end")
	EWUI_CAT_TOK(InteractivityOps, snap_center, "snap-center")
	EWUI_CAT_TOK(InteractivityOps, snap_align_none, "snap-align-none")
	EWUI_CAT_TOK(InteractivityOps, snap_normal, "snap-normal")
	EWUI_CAT_TOK(InteractivityOps, snap_always, "snap-always")
	EWUI_CAT_TOK(InteractivityOps, scrollbar_auto, "scrollbar-auto")
	EWUI_CAT_TOK(InteractivityOps, scrollbar_thin, "scrollbar-thin")
	EWUI_CAT_TOK(InteractivityOps, scrollbar_gutter_auto, "scrollbar-gutter-auto")
	EWUI_CAT_TOK(InteractivityOps, scrollbar_gutter_stable, "scrollbar-gutter-stable")
	EWUI_CAT_TOK(InteractivityOps, scrollbar_gutter_both_edges, "scrollbar-gutter-both-edges")
	InteractivityOps& scrollbar_thumb(const char* value) {
		this->addPrefixed("scrollbar-thumb-", value);
		return *this;
	}
	InteractivityOps& scrollbar_thumb(Color color) {
		this->addColor("scrollbar-thumb-", color);
		return *this;
	}
	InteractivityOps& scrollbar_track(const char* value) {
		this->addPrefixed("scrollbar-track-", value);
		return *this;
	}
	InteractivityOps& scrollbar_track(Color color) {
		this->addColor("scrollbar-track-", color);
		return *this;
	}
};

#undef EWUI_CAT_TOK
#undef EWUI_CAT_PFX
#undef EWUI_CAT_INT

#define EWUI_CAT_ACCESSOR(NAME, TYPE) \
	template <typename Derived> \
	TYPE<Derived> StyleOps<Derived>::NAME() { return TYPE<Derived>(self()); }

EWUI_CAT_ACCESSOR(layout, LayoutOps)
EWUI_CAT_ACCESSOR(flexbox_grid, FlexboxGridOps)
EWUI_CAT_ACCESSOR(spacing, SpacingOps)
EWUI_CAT_ACCESSOR(sizing, SizingOps)
EWUI_CAT_ACCESSOR(typography, TypographyOps)
EWUI_CAT_ACCESSOR(backgrounds, BackgroundsOps)
EWUI_CAT_ACCESSOR(borders, BordersOps)
EWUI_CAT_ACCESSOR(effects, EffectsOps)
EWUI_CAT_ACCESSOR(filters, FiltersOps)
EWUI_CAT_ACCESSOR(tables, TablesOps)
EWUI_CAT_ACCESSOR(transitions, TransitionsAnimationOps)
EWUI_CAT_ACCESSOR(transforms, TransformsOps)
EWUI_CAT_ACCESSOR(interactivity, InteractivityOps)
#undef EWUI_CAT_ACCESSOR

class StyleWriter : public StyleOps<StyleWriter> {
	Widget* widget_;
	std::string prefix_;
public:
	using Prefix = StyleWriter;

	StyleWriter(Widget* widget = NULL, const std::string& prefix = std::string())
		: widget_(widget), prefix_(prefix) {}

	Widget* targetWidget() const { return widget_; }
	std::string prefix() const { return prefix_; }

	void writeToken(const char* token) {
		if(widget_ == NULL)
			return;
		std::string full = prefix_;
		full += token;
		widget_->addClass(full.c_str());
	}
};

/* Alias used in style closures: .hover([](Tw& s) { s.bg("blue-600"); }) */
using Tw = StyleWriter;

class Element : public StyleOps<Element> {
public:
	struct Node {
		Widget* widget;
		bool adopted;
		explicit Node(Widget* w): widget(w), adopted(false) {}
		~Node() {
			if(widget != NULL && !adopted)
				delete widget;
		}
	};

	using Prefix = StyleWriter;

	explicit Element(Widget* widget = NULL)
		: node(widget != NULL ? std::make_shared<Node>(widget) : std::shared_ptr<Node>()) {}

	const char* styleTypeName() const {
		Widget* w = targetWidget();
		return w != NULL ? w->styleType() : NULL;
	}

	Widget* targetWidget() const { return node ? node->widget : NULL; }
	Widget* widget() const { return targetWidget(); }
	std::string prefix() const { return std::string(); }

	template <typename T>
	T* widgetAs() const { return static_cast<T*>(targetWidget()); }

	void writeToken(const char* token) {
		Widget* w = targetWidget();
		if(w != NULL)
			w->addClass(token);
	}

	/* Container tree construction. Takes a handle by value so temporaries work:
	 * .child(label("Hi").text_xl()). */
	Element& child(Element child) {
		Widget* parent = targetWidget();
		Widget* w = child.targetWidget();
		if(parent != NULL && w != NULL && parent->isContainer()) {
			child.node->adopted = true;
			static_cast<Container*>(parent)->add(w);
		}
		return *this;
	}

	template <typename... Args>
	Element& children(Args... args) {
		int unpack[] = {0, (child(args), 0)...};
		(void)unpack;
		return *this;
	}

	Element& id(const char* name) {
		Widget* w = targetWidget();
		if(w != NULL)
			w->setName(name);
		return *this;
	}

	Element& name(const char* value) { return id(value); }

	template <typename F>
	Element& when(bool condition, F fn) {
		if(condition)
			fn(*this);
		return *this;
	}

	template <typename F>
	Element& styled(F fn) {
		fn(*this);
		return *this;
	}

	Element& on_click(const std::function<void()>& fn) {
		Widget* w = targetWidget();
		if(w != NULL)
			w->setOnClick(fn);
		return *this;
	}

	Element& disable() {
		Widget* w = targetWidget();
		if(w != NULL)
			w->disable();
		return *this;
	}

	Element& enable() {
		Widget* w = targetWidget();
		if(w != NULL)
			w->enable();
		return *this;
	}

	/* Transfer ownership to WidgetWin/RootWidget or a manual container. */
	Widget* release() {
		if(!node)
			return NULL;
		node->adopted = true;
		return node->widget;
	}

private:
	std::shared_ptr<Node> node;
};

/* Element factories mirroring EWUI's div()/label()/button()/input(). */
inline Element div() { return Element(new Container()); }
inline Element root() { return Element(new RootWidget()); }
inline Element blank() { return Element(new Blank()); }
inline Element label(const std::string& text = std::string()) { return Element(new Label(text)); }
inline Element button(const std::string& text = std::string()) { return Element(new LabelButton(text)); }
inline Element input(const std::string& text = std::string()) {
	Element e(new EditLine());
	EditLine* edit = static_cast<EditLine*>(e.widget());
	if(edit != NULL && !text.empty())
		edit->setContent(text);
	return e;
}
inline Element checkbox(const std::string& text = std::string()) { return Element(new Checkbox(text)); }
inline Element radio(const std::string& text = std::string()) { return Element(new Radio(text)); }
inline Element radioGroup() { return Element(new RadioGroup()); }
inline Element toggle(const std::string& text = std::string()) { return Element(new Toggle(text)); }
inline Element toggleGroup() { return Element(new ToggleGroup()); }
inline Element progress(float value = 0) { return Element(new Progress(value)); }
inline Element collapsible() { return Element(new Collapsible()); }
inline Element accordion() { return Element(new Accordion()); }
inline Element accordionItem(const std::string& value = std::string(),
		const std::string& title = std::string()) { return Element(new AccordionItem(value, title)); }
inline Element tabs() { return Element(new Tabs()); }
inline Element tab(const std::string& text = std::string()) { return Element(new Tab(text)); }
inline Element avatar(const std::string& name = std::string(),
		const std::string& src = std::string()) { return Element(new Avatar(name, src)); }
inline Element avatarGroup() { return Element(new AvatarGroup()); }
inline Element link(const std::string& text = std::string(),
		const std::string& href = std::string()) { return Element(new Link(text, href)); }
inline Element numberInput(int value = 0, int minValue = 0,
		int maxValue = 100, int step = 1) { return Element(new NumberInput(value, minValue, maxValue, step)); }
inline Element otpInput(int count = 6, const std::string& value = std::string()) {
	return Element(new OtpInput(count, value));
}
inline Element pagination(int pages = 1, int page = 1) { return Element(new Pagination(pages, page)); }
inline Element toolbar() { return Element(new Toolbar()); }
inline Element toolbarGroup() { return Element(new ToolbarGroup()); }
inline Element toolbarSeparator(bool horizontal = false) { return Element(new ToolbarSeparator(horizontal)); }
inline Element titleBar(const std::string& title = std::string(),
		const std::string& subtitle = std::string()) { return Element(new TitleBar(title, subtitle)); }
inline Element toast(const std::string& message = std::string(), int lifeMs = 0) { return Element(new Toast(message, lifeMs)); }
inline Element toastStack(int limit = 3) { return Element(new ToastStack(limit)); }
inline Element canvas() { return Element(new Canvas()); }
inline Element markdown(const std::string& text = std::string()) { return Element(new Markdown(text)); }
inline Element webview(float dpr = 0.0f) { return Element(new WebView(dpr)); }

}

#endif
