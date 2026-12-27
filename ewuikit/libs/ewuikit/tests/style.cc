/* Host-side checks for the Tailwind utility resolver used by Widget++. */
#include <ewui/Style.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
using namespace Ewok;

int main() {
	Style s = Style::resolve("p-4 px-2.5 pt-[7px] ml-1 gap-0.5 w-full h-[31px] rounded-xl");
	assert(s.paddingLeft == 10 && s.paddingRight == 10 && s.paddingTop == 7 && s.paddingBottom == 16);
	assert(s.marginLeft == 4 && s.gap == 2 && s.width == -2 && s.height == 31 && s.radius == 12);

	StyleTheme custom = StyleTheme::defaults(false);
	custom.accent = 0xff34abcd;
	assert(Style::resolve("bg-accent", 0, 0, &custom).background == custom.accent);

	const char* cls = "bg-accent hover:bg-blue-600 md:dark:hover:bg-red-500 px-3 py-1.5";
	for(unsigned state = 0; state < 32; state++) {
		for(int width = 767; width < 769; width++) {
			uint32_t expected = (state & Style::Hover) ?
				(width >= 768 && (state & Style::Dark) ? 0xffef4444 : 0xff2563eb) :
				StyleTheme::defaults(state & Style::Dark).accent;
			s = Style::resolve(cls, state, width);
			assert(s.background == expected && s.paddingLeft == 12 && s.paddingTop == 6);
		}
	}

	s = Style::resolve("flex flex-col items-center justify-between gap-2 p-4 rounded-2xl "
			"bg-slate-900 text-white font-bold text-2xl shadow-lg border border-slate-700");
	assert(s.row == 0 && s.align == Style::Center && s.justify == Style::Between && s.gap == 8);
	assert(s.paddingLeft == 16 && s.radius == 16 && s.background == 0xff0f172a);
	assert(s.hasColor && s.color == 0xffffffff && s.bold == 1 && s.fontSize == 24);
	assert(s.shadow == 10 && s.borderWidth == 1 && s.hasBorderColor && s.borderColor == 0xff334155);

	s = Style::resolve("bg-gradient-to-r from-indigo-500 via-violet-500 to-sky-500");
	assert(s.hasGradient() && s.gradient == Style::Right && s.hasVia);
	s = Style::resolve("bg-[#505050ff] text-[#ffffff]");
	assert(s.hasBackground && s.background == 0xff505050);
	s = Style::resolve("sm:flex-row flex-col", 0, 640);
	assert(s.row == 1);
	s = Style::resolve("disabled:opacity-40", Style::Disabled);
	assert(s.opacity == 40);
	s = Style::resolve("indeterminate:bg-blue-500 selected:bg-indigo-500 aria-expanded:border-2 aria-pressed:opacity-60 focus-within:bg-slate-100",
			Style::Indeterminate | Style::Selected | Style::Expanded | Style::Pressed | Style::FocusWithin);
	assert(s.background == 0xfff1f5f9 && s.borderWidth == 2 && s.opacity == 60);
	assert(Style::resolve("indeterminate:bg-blue-500", Style::Indeterminate).background == 0xff3b82f6);
	assert(Style::resolve("selected:bg-indigo-500", Style::Selected).background == 0xff6366f1);
	assert(Style::resolve("checked:bg-red-500", Style::Indeterminate).background != 0xffef4444);

	/* Extended Tailwind layout utilities */
	s = Style::resolve("flex flex-row-reverse flex-wrap-reverse grow-2 shrink-0 "
			"basis-1/3 gap-x-2 gap-y-0.5 order-3 self-center content-between");
	assert(s.row == 1 && s.rowReverse == 1 && s.wrap == 2);
	assert(s.flexGrow == 2 && s.flexShrink == 0 && s.flexBasis == Style::dimensionPercent(333));
	assert(s.gapX == 8 && s.gapY == 2);
	assert(s.alignSelf == Style::Center && s.alignContent == Style::Between && s.order == 3);
	s = Style::resolve("flex-col-reverse flex-wrap grow shrink basis-full");
	assert(s.row == 0 && s.rowReverse == 1 && s.wrap == 1);
	assert(s.flexGrow == 1 && s.flexShrink == 1 && s.flexBasis == Style::DimensionFull);
	s = Style::resolve("flex-none grow-0 shrink-0");
	assert(s.flex == 0 && s.flexGrow == 0 && s.flexShrink == 0);
	s = Style::resolve("grid grid-cols-3 grid-rows-2 col-span-2 row-span-full "
			"col-start-2 row-start-auto");
	assert(s.columns == 3 && s.gridRows == 2 && s.colSpan == 2 && s.rowSpan == -2);
	assert(s.colStart == 2 && s.rowStart == -1);
	s = Style::resolve("place-items-center");
	assert(s.align == Style::Center && s.justifyItems == Style::Center);
	s = Style::resolve("place-content-between");
	assert(s.alignContent == Style::Between && s.justify == Style::Between);
	s = Style::resolve("place-self-end");
	assert(s.alignSelf == Style::End && s.justifySelf == Style::End);
	s = Style::resolve("justify-items-end justify-self-center justify-items-stretch");
	assert(s.justifyItems == Style::Stretch && s.justifySelf == Style::Center);
	s = Style::resolve("w-1/2 h-1/4 min-w-1/3 max-w-full basis-1/2");
	assert(s.width == Style::dimensionPercent(500) && s.height == Style::dimensionPercent(250));
	assert(s.minWidth == Style::dimensionPercent(333) && s.maxWidth == Style::DimensionFull);
	assert(Style::resolveDimension(s.width, 200) == 100);
	assert(Style::resolveDimension(s.minWidth, 300) == 99);
	assert(Style::resolveDimension(s.height, 200) == 50);
	s = Style::resolve("w-[50%] h-[120px] w-auto");
	assert(s.width == -1 && s.height == 120);
	s = Style::resolve("w-[50%]");
	assert(s.width == Style::dimensionPercent(500));
	s = Style::resolve("inset-0");
	assert(s.top == 0 && s.right == 0 && s.bottom == 0 && s.left == 0);
	s = Style::resolve("inset-x-2 inset-y-1/2");
	assert(s.left == 8 && s.right == 8 && s.top == Style::dimensionPercent(500));
	assert(s.bottom == Style::dimensionPercent(500));
	s = Style::resolve("top-1/2 right-4 -bottom-2 left-full top-auto");
	assert(s.top == -32768 && s.right == 16 && s.bottom == -8 && s.left == Style::DimensionFull);
	s = Style::resolve("order-first order-last order-none order-3 flex-2");
	assert(s.order == 3 && s.flex == 2);
	assert(Style::resolve("order-first").order == -9999);
	assert(Style::resolve("order-last").order == 9999);
	assert(Style::resolve("grow-[2] shrink-[3]").flexGrow == 2);
	assert(Style::resolve("grow-[2] shrink-[3]").flexShrink == 3);

	/* P0: display / overflow / margin / space */
	s = Style::resolve("hidden");
	assert(s.display == Style::DisplayNone);
	assert(Style::resolve("block").display == Style::DisplayBlock);
	assert(Style::resolve("inline-block").display == Style::DisplayInlineBlock);
	s = Style::resolve("flex flex-row");
	assert(s.display == Style::DisplayFlex && s.row == 1);
	assert(Style::resolve("inline-flex").display == Style::DisplayInlineFlex);
	assert(Style::resolve("grid").display == Style::DisplayGrid);
	assert(Style::resolve("inline-grid").display == Style::DisplayInlineGrid);
	assert(Style::resolve("overflow-hidden").overflowHidden == 1);
	assert(Style::resolve("overflow-x-clip").overflowX == 1);
	assert(Style::resolve("overflow-y-auto").overflowY == 2);
	s = Style::resolve("mx-auto mt-2");
	assert(s.marginLeft == Style::MarginAuto && s.marginRight == Style::MarginAuto);
	assert(s.marginTop == 8 && s.marginBottom == -1);
	s = Style::resolve("-m-4 -mt-2.5");
	assert(s.marginLeft == -16 && s.marginTop == -10 && s.marginRight == -16);
	s = Style::resolve("py-2 px-3");
	assert(s.paddingTop == 8 && s.paddingLeft == 12 && s.paddingRight == 12);
	s = Style::resolve("space-x-4 space-y-1 space-x-reverse");
	assert(s.spaceX == 16 && s.spaceY == 4 && s.spaceXReverse == 1);
	assert(Style::resolve("-space-x-2").spaceX == -8);

	/* P0: sizing */
	assert(Style::resolve("w-screen").width == Style::DimensionViewportW);
	assert(Style::resolve("h-screen").height == Style::DimensionViewportH);
	assert(Style::resolve("w-fit").width == Style::DimensionFit);
	assert(Style::resolve("h-fit").height == Style::DimensionFit);
	assert(Style::resolve("max-w-sm").maxWidth == 384);
	assert(Style::resolve("max-w-xl").maxWidth == 576);
	assert(Style::resolve("max-w-prose").maxWidth == 520);
	assert(Style::resolve("max-w-screen-lg").maxWidth == 1024);
	assert(Style::resolve("max-w-none").maxWidth == -1);
	assert(Style::resolve("w-1/2").width == Style::dimensionPercent(500));

	/* P0: typography */
	assert(Style::resolve("font-mono").fontFamily == 2);
	assert(Style::resolve("font-sans").fontFamily == 0);
	assert(Style::resolve("font-serif").fontFamily == 1);
	assert(Style::resolve("font-thin").fontWeight == 100);
	assert(Style::resolve("font-medium").fontWeight == 500);
	assert(Style::resolve("font-bold").fontWeight == 700);
	assert(Style::resolve("font-black").fontWeight == 900 && Style::resolve("font-black").bold == 1);
	assert(Style::resolve("font-[550]").fontWeight == 550);
	assert(Style::resolve("italic").italic == 1);
	assert(Style::resolve("not-italic").italic == 0);
	assert(Style::resolve("uppercase").textTransform == 1);
	assert(Style::resolve("lowercase").textTransform == 2);
	assert(Style::resolve("capitalize").textTransform == 3);
	assert(Style::resolve("underline").textDecoration == 1);
	assert(Style::resolve("line-through").textDecoration == 4);
	assert(Style::resolve("underline decoration-2 decoration-red-500 underline-offset-4").decorationThickness == 2);
	s = Style::resolve("underline decoration-2 decoration-red-500 underline-offset-4");
	assert(s.textDecoration == 1 && s.decorationThickness == 2 && s.underlineOffset == 4);
	assert(s.hasTextDecorationColor && s.textDecorationColor == 0xffef4444);
	assert(Style::resolve("leading-none").lineHeightFactor == 1000);
	assert(Style::resolve("leading-tight").lineHeightFactor == 1250);
	assert(Style::resolve("leading-loose").lineHeightFactor == 2000);
	s = Style::resolve("truncate");
	assert(s.textOverflow == 1 && s.whiteSpace == 1 && s.overflowHidden == 1);
	assert(Style::resolve("text-ellipsis").textOverflow == 1);
	assert(Style::resolve("whitespace-nowrap").whiteSpace == 1);

	/* P0: borders / rounded / outline / ring */
	s = Style::resolve("border-t border-r-2 border-b-[3px] border-x-red-500");
	assert(s.borderTopWidth == 1 && s.borderRightWidth == 2 && s.borderBottomWidth == 3);
	assert(s.borderLeftWidth == -1 && s.hasBorderRightColor && s.borderRightColor == 0xffef4444);
	assert(s.hasBorderLeftColor && s.borderLeftColor == 0xffef4444);
	assert(Style::resolve("rounded-t-lg").radiusTL == 8);
	assert(Style::resolve("rounded-bl-full").radiusBL == 32767);
	assert(Style::resolve("rounded-tr-[10px]").radiusTR == 10);
	assert(Style::resolve("rounded-2xl").radius == 16);
	s = Style::resolve("outline outline-2 outline-offset-4 outline-blue-500");
	assert(s.outlineWidth == 2 && s.outlineOffset == 4);
	assert(s.hasOutlineColor && s.outlineColor == 0xff3b82f6);
	assert(Style::resolve("outline-none").outlineWidth == 0);
	s = Style::resolve("ring ring-2 ring-blue-500 ring-inset ring-offset-2 ring-offset-white");
	assert(s.ringWidth == 2 && s.ringInset == 1 && s.ringOffsetWidth == 2);
	assert(s.hasRingColor && s.ringColor == 0xff3b82f6);
	assert(s.hasRingOffsetColor && s.ringOffsetColor == 0xffffffff);
	s = Style::resolve("hover:ring-2 focus:ring-offset-2", Style::Hover);
	assert(s.ringWidth == 2 && s.ringOffsetWidth == -1);

	/* P0: backgrounds and images */
	s = Style::resolve("bg-cover bg-center bg-no-repeat");
	assert(s.bgSize == 1 && s.bgPosX == 50 && s.bgPosY == 50 && s.bgRepeat == 1);
	assert(Style::resolve("bg-contain bg-top-left bg-repeat-x").bgSize == 2);
	assert(Style::resolve("bg-contain bg-top-left bg-repeat-x").bgPosX == 0);
	assert(Style::resolve("bg-contain bg-top-left bg-repeat-x").bgRepeat == 2);
	s = Style::resolve("bg-[url('/usr/system/icons/ewok.png')]");
	assert(s.bgImage > 0 && Style::backgroundImagePath(s.bgImage) != NULL);
	assert(Style::resolve("bg-none").bgImage == 0);

	/* P0: colors / currentColor / CSS variables */
	assert(Style::resolve("bg-neutral-500").background == 0xff737373);
	assert(Style::resolve("text-stone-500").color == 0xff78716c);
	s = Style::resolve("text-red-500 bg-current");
	assert(s.hasBackground && s.background == 0xffef4444);
	s = Style::resolve("bg-current");
	assert(s.hasBackground && s.background == StyleTheme::defaults(false).primary);
	s = Style::resolve("bg-(--color-blue-500)");
	assert(s.hasBackground && s.background == 0xff3b82f6);
	s = Style::resolve("text-[var(--color-neutral-500)]");
	assert(s.hasColor && s.color == 0xff737373);
	s = Style::resolve("bg-[var(--color-accent)]", 0, 0, &custom);
	assert(s.hasBackground && s.background == custom.accent);

	/* P0: transition metadata */
	s = Style::resolve("transition-colors duration-300");
	assert(s.transitionMask == Style::TransitionColors && s.duration == 300);
	s = Style::resolve("transition duration-200");
	assert(s.transitionMask == Style::TransitionAll && s.duration == 200);
	s = Style::resolve("duration-300 transition");
	assert(s.duration == 300 && s.transitionMask == Style::TransitionAll);
	assert(Style::resolve("transition-none").transitionMask == 0);
	/* P1: extended variants and breakpoints */
	s = Style::resolve("motion-safe:animate-spin motion-reduce:animate-none");
	assert(s.animation == Style::None);
	s = Style::resolve("motion-safe:animate-spin", Style::MotionSafe);
	assert(s.animation == Style::Spin);
	s = Style::resolve("open:bg-red-500 invalid:border-red-500 required:border-blue-500 read-only:bg-slate-100 placeholder:text-slate-400");
	assert(s.background == 0 && s.hasBorderColor == false && s.hasColor == false);
	assert(Style::resolve("read-only:bg-slate-100", Style::ReadOnly).background == 0xfff1f5f9);
	assert(Style::resolve("required:border-blue-500", Style::Required).borderColor == 0xff3b82f6);
	assert(Style::resolve("open:bg-red-500", Style::Open).background == 0xffef4444);
	assert(Style::resolve("invalid:border-red-500", Style::Invalid).borderColor == 0xffef4444);
	assert(Style::resolve("before:bg-red-500", Style::Before).background == 0xffef4444);
	assert(Style::resolve("after:bg-blue-500", Style::After).background == 0xff3b82f6);
	s = Style::resolve("aria-[selected=true]:bg-blue-500", Style::Selected);
	assert(s.hasBackground);
	s = Style::resolve("data-[state=open]:rotate-45", Style::Open);
	assert(s.rotate == 45);
	s = Style::resolve("motion-safe:bg-red-500 motion-reduce:bg-blue-500", Style::MotionReduce);
	assert(s.background == 0xff3b82f6);
	assert(Style::resolve("print:hidden", Style::Print).display == Style::DisplayNone);
	assert(Style::resolve("rtl:flex-row-reverse", Style::Rtl).rowReverse == 1);
	assert(Style::resolve("max-md:flex-col", 0, 700).row == 0);
	assert(Style::resolve("max-md:flex-col", 0, 800).row != 0);
	assert(Style::resolve("@md:bg-red-500", 0, 800, NULL, 800).background == 0xffef4444);
	assert(Style::resolve("@md:bg-red-500", 0, 1900, NULL, 700).background != 0xffef4444);

	/* P1: transforms (scale-x/y, origin, 3d, percent translate) */
	s = Style::resolve("scale-x-50 scale-y-150 rotate-45 origin-top-left");
	assert(s.scaleX == 50 && s.scaleY == 150 && s.rotate == 45);
	assert(s.originX == 0 && s.originY == 0);
	s = Style::resolve("translate-x-1/2 translate-y-full");
	assert(Style::resolveTranslate(s.translateX, 200) == 100);
	assert(Style::resolveTranslate(s.translateY, 200) == 200);
	s = Style::resolve("rotate-x-45 rotate-y-30 perspective-500 perspective-origin-center transform-style-preserve-3d backface-hidden");
	assert(s.rotateX == 45 && s.rotateY == 30 && s.perspective == 500 && s.transformStyle == 1 && s.backfaceHidden == 1);

	/* P1: grid templates / auto flow / ends */
	s = Style::resolve("grid grid-cols-[200px_1fr_2fr] grid-rows-[repeat(2,minmax(0,1fr))_auto]");
	assert(s.gridColsId > 0 && s.gridRowsId > 0);
	assert(strcmp(Style::gridTemplateString(s.gridColsId), "200px_1fr_2fr") == 0);
	assert(strcmp(Style::gridTemplateString(s.gridRowsId), "repeat(2,minmax(0,1fr))_auto") == 0);
	s = Style::resolve("grid-flow-col-dense auto-rows-[80px] auto-cols-fr col-end-5 row-end-3");
	assert(s.gridAutoFlow == 3 && s.autoRowsKind == 0 && s.autoRowsValue == 80);
	assert(s.autoColsKind == 1 && s.autoColsValue == 1 && s.colEnd == 5 && s.rowEnd == 3);
	assert(Style::resolve("grid-cols-3").gridColsId == 0);

	/* P1: table utilities */
	assert(Style::resolve("table").display == Style::DisplayTable);
	assert(Style::resolve("inline-table").display == Style::DisplayInlineTable);
	assert(Style::resolve("table-row").display == Style::DisplayTableRow);
	assert(Style::resolve("table-cell").display == Style::DisplayTableCell);
	assert(Style::resolve("table-header-group").display == Style::DisplayTableHeaderGroup);
	assert(Style::resolve("table-caption").display == Style::DisplayTableCaption);
	s = Style::resolve("border-collapse border-spacing-x-4 border-spacing-y-2 table-fixed caption-bottom");
	assert(s.borderCollapse == 1 && s.borderSpacingX == 16 && s.borderSpacingY == 8);
	assert(s.tableLayout == 1 && s.captionSide == 1);

	/* P1: text shadow / blend modes / masks */
	s = Style::resolve("text-shadow-sm");
	assert(s.textShadowOn == 1 && s.textShadowY == 1);
	s = Style::resolve("text-shadow-[2px_3px_4px_#ff0000]");
	assert(s.textShadowX == 2 && s.textShadowY == 3 && s.textShadowBlur == 4 && s.hasTextShadowColor);
	assert(s.textShadowColor == 0xffff0000);
	s = Style::resolve("text-shadow-none");
	assert(s.textShadowOn == 0);
	assert(Style::resolve("mix-blend-multiply").mixBlendMode == Style::BlendMultiply);
	assert(Style::resolve("bg-blend-screen").bgBlendMode == Style::BlendScreen);
	s = Style::resolve("mask-[url('/usr/system/icons/ewok.png')] mask-size-cover mask-position-center mask-repeat-x mask-alpha mask-composite-add mask-clip-border mask-origin-content mask-type-luminance");
	assert(s.maskImage > 0 && s.maskPosX == 50 && s.maskPosY == 50 && s.maskSize == 1 && s.maskRepeat == 2);
	assert(s.maskMode == 0 && s.maskComposite == 0 && s.maskClip == 0 && s.maskOrigin == 2 && s.maskType == 1);

	/* P1: filters / backdrop filters */
	s = Style::resolve("blur-sm brightness-110 contrast-90 grayscale sepia hue-rotate-90 -hue-rotate-30 invert saturate-150");
	assert(s.filterBlur > 0 && s.filterBrightness == 110 && s.filterContrast == 90);
	assert(s.filterGrayscale > 0 && s.filterSepia > 0 && s.filterInvert > 0 && s.filterSaturate == 150);
	assert(s.hasFilter());
	s = Style::resolve("drop-shadow-sm drop-shadow-red-500");
	assert(s.filterDropEnabled == 1);
	s = Style::resolve("backdrop-blur-md backdrop-brightness-75 backdrop-saturate-50 backdrop-opacity-50");
	assert(s.backdropBlur > 0 && s.backdropBrightness == 75 && s.backdropSaturate == 50);
	assert(s.hasBackdropFilter());
	s = Style::resolve("filter-none backdrop-filter-none");
	assert(!s.hasFilter() && !s.hasBackdropFilter());

	/* P1: interactivity */
	assert(Style::resolve("pointer-events-none").pointerEvents == 0);
	assert(Style::resolve("pointer-events-auto").pointerEvents == 1);
	assert(Style::resolve("cursor-pointer").cursor == 2);
	assert(Style::resolve("select-none").userSelect == 0);
	assert(Style::resolve("select-text").userSelect == 1);
	assert(Style::resolve("resize-y").resizeMode == 3);
	s = Style::resolve("scroll-smooth scroll-mt-4 scroll-px-2 scroll-pb-3 snap-y snap-mandatory snap-start snap-always");
	assert(s.scrollBehavior == 1 && s.scrollMarginTop == 16 && s.scrollPaddingBottom == 12);
	assert(s.scrollSnapType == 2 && s.scrollSnapStrictness == 1 && s.scrollSnapAlign == 1 && s.scrollSnapStop == 1);
	s = Style::resolve("scrollbar-thin scrollbar-gutter-stable scrollbar-thumb-blue-500 scrollbar-track-slate-100");
	assert(s.scrollbarWidth == 1 && s.scrollbarGutter == 1 && s.hasScrollbarColor);
	assert(s.scrollbarColorThumb == 0xff3b82f6 && s.scrollbarColorTrack == 0xfff1f5f9);

	puts("WIDGET_STYLE_OK");
	return 0;
}
