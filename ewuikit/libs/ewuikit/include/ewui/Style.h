#ifndef EWOK_WIDGET_STYLE_H
#define EWOK_WIDGET_STYLE_H
#include <stdint.h>

namespace Ewok {
struct StyleTheme {
    uint32_t surface, primary, secondary, accent, onAccent, line;
    static StyleTheme defaults(bool dark);
};

struct StyleOp { uint32_t value; uint8_t field; uint64_t states; uint8_t breakpoint, semantic; };
struct StyleProgram { const StyleOp* ops; unsigned count; };

// Negative values mean unset, except dimensions where -2 means 100%.
struct Style {
    enum State : uint64_t {
        Hover=1ULL<<0, Active=1ULL<<1, Focus=1ULL<<2, Disabled=1ULL<<3, Dark=1ULL<<4,
        First=1ULL<<5, Last=1ULL<<6, Odd=1ULL<<7, Even=1ULL<<8,
        GroupHover=1ULL<<9, GroupActive=1ULL<<10, GroupFocus=1ULL<<11,
        PeerHover=1ULL<<12, PeerActive=1ULL<<13, PeerFocus=1ULL<<14, PeerDisabled=1ULL<<15,
        Only=1ULL<<16, Checked=1ULL<<17, PeerChecked=1ULL<<18, Indeterminate=1ULL<<19,
        Selected=1ULL<<20, Expanded=1ULL<<21, Pressed=1ULL<<22,
        FocusVisible=1ULL<<23, FocusWithin=1ULL<<24,
        MotionSafe=1ULL<<25, MotionReduce=1ULL<<26, Print=1ULL<<27,
        Rtl=1ULL<<28, Ltr=1ULL<<29, ForcedColors=1ULL<<30,
        Open=1ULL<<31, Invalid=1ULL<<32, PlaceholderShown=1ULL<<33,
        Required=1ULL<<34, ReadOnly=1ULL<<35, Visited=1ULL<<36,
        Target=1ULL<<37, Autofill=1ULL<<38, UserValid=1ULL<<39, UserInvalid=1ULL<<40,
        Before=1ULL<<41, After=1ULL<<42, Marker=1ULL<<43, Selection=1ULL<<44,
        Closed=1ULL<<45 };
    enum Align { Start=0, Center=1, End=2, Between=3, Stretch=4, Around=5, Evenly=6 };
    enum Direction { Right=0, Down, Left, Up, DownRight, DownLeft, UpRight, UpLeft, Radial, Conic };
    int gradient;
    int stop; // end percentage; zero means 100
    enum Animation { None=0, Spin, Ping, Pulse, Bounce };
    int animation, rotate, scale, translateX, translateY, skewX, skewY;
    int shadowX, shadowY, shadowSpread;
    uint32_t shadowColor;
    bool hasShadowColor, insetShadow, group, peer;
    struct Frame { int rotate, scale, scaleX, scaleY, translateX, translateY, opacity, skewX, skewY; };
    // Scale and opacity are percentages. Translation uses pixels and rotation degrees.
    Frame sample(unsigned elapsedMs, int width, int height) const;
    static uint32_t mix(uint32_t from, uint32_t to, unsigned elapsedMs, unsigned durationMs);
    uint32_t from, via, to;
    bool hasFrom, hasVia, hasTo;
    bool hasGradient() const { return gradient>=Right && gradient<=Conic && hasFrom && hasTo; }
    uint32_t gradientColor(int x,int y,int w,int h) const;
    uint32_t background, color, borderColor;
    bool hasBackground, hasColor, hasBorderColor;
    int width, height, minWidth, minHeight, maxWidth, maxHeight;
    int paddingLeft, paddingRight, paddingTop, paddingBottom;
    int marginLeft, marginRight, marginTop, marginBottom;
    int gap, flex, row, wrap, align, justify;
    int fontSize, bold, textAlign, lineHeight;
    int radius, borderWidth, opacity, shadow, duration;
    int absolute, overflowHidden;
    int top, bottom, left, right; // -32768 when unset
    int columns;
    // Extended flex / grid / positioning properties (-1 means unset).
    int rowReverse;    // main-axis direction reversal (0/1)
    int flexGrow;      // grow-* / grow-0
    int flexShrink;    // shrink-* / shrink-0
    int flexBasis;     // basis-* (dimension encoding)
    int gapX, gapY;    // gap-x-* / gap-y-*
    int alignSelf;     // self-*
    int alignContent;  // content-*
    int justifyItems;  // justify-items-* (grid cell alignment)
    int justifySelf;   // justify-self-*
    int order;         // order-*
    int gridRows;      // grid-rows-*
    int colSpan, rowSpan;   // col-span-* / row-span-* (negative full)
    int colStart, rowStart; // col-start-* / row-start-*

    // Additional Tailwind P0 properties.
    enum Display {
        DisplayNone = 0, DisplayBlock, DisplayInline, DisplayInlineBlock,
        DisplayFlex, DisplayInlineFlex, DisplayGrid, DisplayInlineGrid,
        DisplayContents, DisplayTable, DisplayInlineTable, DisplayTableCaption,
        DisplayTableCell, DisplayTableColumn, DisplayTableColumnGroup,
        DisplayTableFooterGroup, DisplayTableHeaderGroup, DisplayTableRowGroup,
        DisplayTableRow
    };
    int display;             // -1 unset; DisplayNone hides/layout-skips
    int overflowX, overflowY; // -1 inherit overflowHidden; >0 clips
    int spaceX, spaceY;       // space-x-* / space-y-* sibling margin (px)
    int spaceXReverse, spaceYReverse;
    int fontWeight;          // 100..900, -1 unset
    int italic;              // -1 unset, 0/1
    int fontFamily;          // -1 unset, 0 sans/default, 1 serif, 2 mono
    int textTransform;       // -1 unset; 0 none 1 uppercase 2 lowercase 3 capitalize
    int textDecoration;      // -1 unset; bitmask 1 underline 2 overline 4 line-through
    uint32_t textDecorationColor;
    bool hasTextDecorationColor;
    int decorationThickness; // -1 unset (default 1 px)
    int underlineOffset;     // -1 unset (default 1 px)
    int textOverflow;        // -1 unset; 0 clip, 1 ellipsis
    int whiteSpace;          // -1 unset; 0 normal, 1 nowrap
    int lineHeightFactor;    // -1 unset; permille factor of font-size
    int bgImage;             // 0 none, >0 interned URL id
    int bgSize;              // -1 auto, 0 auto, 1 cover, 2 contain
    int bgPosX, bgPosY;      // -1 unset => 0%, 0..100 percent
    int bgRepeat;            // -1 unset (repeat), 0 repeat, 1 no-repeat, 2 repeat-x, 3 repeat-y
    int outlineWidth;        // -1 unset, 0 none
    uint32_t outlineColor;
    bool hasOutlineColor;
    int outlineOffset;
    int outlineStyle;        // -1 unset, 0 solid, 1 dashed, 2 dotted, 3 double
    int ringWidth;           // -1 unset, 0 none
    uint32_t ringColor;
    bool hasRingColor;
    int ringInset;
    int ringOffsetWidth;
    uint32_t ringOffsetColor;
    bool hasRingOffsetColor;
    int borderTopWidth, borderRightWidth, borderBottomWidth, borderLeftWidth;
    uint32_t borderTopColor, borderRightColor, borderBottomColor, borderLeftColor;
    bool hasBorderTopColor, hasBorderRightColor, hasBorderBottomColor, hasBorderLeftColor;
    int radiusTL, radiusTR, radiusBR, radiusBL;
    int transitionMask;      // Transition* bitmask
    uint32_t currentMask;    // Current* bitmask for currentColor resolution

    // P1 transforms / grid / tables / effects / filters / interactivity.
    int scaleX, scaleY;      // -1 unset fallback scale
    int rotateX, rotateY;    // degrees (Z uses rotate)
    int originX, originY;    // percent 0..100, -1 unset => 50
    int perspective;         // px, -1 unset
    int perspectiveOriginX, perspectiveOriginY;
    int backfaceHidden;      // -1 unset, 0/1
    int transformStyle;      // -1 unset, 0 flat, 1 preserve-3d
    int translateZ;          // px
    int gridColsId, gridRowsId; // interned grid template strings (0 none)
    int gridAutoFlow;        // -1 row, 0 row, 1 col, 2 row-dense, 3 col-dense
    int autoRowsKind, autoRowsValue; // -1 auto, 0 px, 1 fr
    int autoColsKind, autoColsValue;
    int colEnd, rowEnd;      // -1 auto, 1-based end line
    int borderCollapse;      // -1 unset, 0 separate, 1 collapse
    int borderSpacingX, borderSpacingY;
    int tableLayout;         // -1 unset, 0 auto, 1 fixed
    int captionSide;         // -1 unset, 0 top, 1 bottom
    int textShadowOn;        // -1 unset, 0 none, 1 enabled
    int textShadowX, textShadowY, textShadowBlur;
    uint32_t textShadowColor;
    bool hasTextShadowColor;
    int mixBlendMode;        // -1 unset, BlendMode value
    int bgBlendMode;
    int maskImage;           // interned URL id, 0 none
    int maskSize;            // -1 auto, 0 auto, 1 cover, 2 contain
    int maskPosX, maskPosY;
    int maskRepeat;
    int maskMode;            // -1 unset, 0 alpha, 1 luminance, 2 match
    int maskComposite;       // -1 unset, 0 add, 1 subtract, 2 intersect, 3 exclude
    int maskClip;            // -1 unset, 0 border, 1 padding, 2 content, 3 text, 4 no-clip
    int maskOrigin;
    int maskType;            // 0 alpha, 1 luminance
    int filterBlur, filterBrightness, filterContrast, filterGrayscale;
    int filterHueRotate, filterInvert, filterSaturate, filterSepia;
    int filterDropX, filterDropY, filterDropBlur;
    uint32_t filterDropColor;
    bool hasFilterDropColor, filterDropEnabled;
    int backdropBlur, backdropBrightness, backdropContrast, backdropGrayscale;
    int backdropHueRotate, backdropInvert, backdropSaturate, backdropSepia;
    int cursor;
    int pointerEvents;       // -1 unset, 0 none, 1 auto
    int userSelect;
    int resizeMode;
    int scrollBehavior;      // -1 unset, 0 auto, 1 smooth
    int scrollMarginTop, scrollMarginRight, scrollMarginBottom, scrollMarginLeft;
    int scrollPaddingTop, scrollPaddingRight, scrollPaddingBottom, scrollPaddingLeft;
    int scrollSnapType;      // -1 none, 0 none, 1 x, 2 y, 3 both
    int scrollSnapStrictness; // -1 unset, 0 proximity, 1 mandatory
    int scrollSnapAlign;     // -1 none, 0 none, 1 start, 2 end, 3 center
    int scrollSnapStop;      // -1 unset, 0 normal, 1 always
    int scrollbarWidth;      // -1 unset, 0 auto, 1 thin
    int scrollbarGutter;     // -1 unset, 0 auto, 1 stable, 2 both
    uint32_t scrollbarColorTrack, scrollbarColorThumb;
    bool hasScrollbarColor;

    // Dimension encoding: -1 unset/auto, -2 100%, -3 fit-content,
    // -4 viewport width, -5 viewport height, <= -100000 fraction/percent
    // (permille), >= 0 pixels.  Helpers keep resolution consistent in the
    // layout engine and tests.
    static const int DimensionUnset = -1;
    static const int DimensionFull = -2;
    static const int DimensionFit = -3;
    static const int DimensionViewportW = -4;
    static const int DimensionViewportH = -5;
    static const int MarginAuto = -32768;
    static const int TranslatePercentBase = -300000;
    static int translatePercent(int permille) { return -301000 - permille; }
    static bool isTranslatePercent(int v) { return v <= TranslatePercentBase; }
    static int resolveTranslate(int v, int available) {
        if(v <= TranslatePercentBase)
            return (int)((long long)available * (-v - 301000) / 1000);
        return v;
    }
    enum BlendMode { BlendNormal=0, BlendMultiply, BlendScreen, BlendOverlay,
        BlendDarken, BlendLighten, BlendColorDodge, BlendColorBurn,
        BlendHardLight, BlendSoftLight, BlendDifference, BlendExclusion,
        BlendHue, BlendSaturation, BlendColor, BlendLuminosity };
    enum TransitionFlags {
        TransitionColors = 1, TransitionTransform = 2,
        TransitionOpacity = 4, TransitionShadow = 8,
        TransitionAll = 15
    };
    enum CurrentFlags {
        CurrentBg = 1u, CurrentFg = 2u, CurrentBorder = 4u, CurrentShadow = 8u,
        CurrentBorderTop = 16u, CurrentBorderRight = 32u,
        CurrentBorderBottom = 64u, CurrentBorderLeft = 128u,
        CurrentOutline = 256u, CurrentRing = 512u, CurrentRingOffset = 1024u,
        CurrentDecoration = 2048u
    };
    static int dimensionPercent(int permille) { return -100000 - permille; }
    static bool isDimensionPercent(int value) { return value <= -100000; }
    static bool isDimensionSpecified(int value) {
        return value >= 0 || value == DimensionFull || value == DimensionFit ||
            value == DimensionViewportW || value == DimensionViewportH ||
            isDimensionPercent(value);
    }
    static int resolveDimension(int value, int available) {
        if(value == DimensionFull)
            return available;
        if(value <= -100000)
            return (int)((long long)available * (-value - 100000) / 1000);
        return value;
    }
    static const char* backgroundImagePath(int id);
    static const char* gridTemplateString(int id);
    uint32_t applyFilterColor(uint32_t color, bool backdrop = false) const;
    static uint32_t blendPixels(uint32_t dst, uint32_t src, int mode);
    bool hasFilter() const;
    bool hasBackdropFilter() const;
    // opacity is a percentage; shadow is a suggested extent in pixels.
    static Style resolve(const char* classes, uint64_t state=0, int viewport=0,
                         const StyleTheme* theme=0, int containerWidth=0);
    static Style resolve(const StyleProgram& program, uint64_t state=0, int viewport=0,
                         const StyleTheme* theme=0, int containerWidth=0);
    static void clearCache();
    /* HiDPI scale applied to resolved pixel lengths (1.0 = no scaling).
       Widget::computedStyle() refreshes it from x_hidpi_ratio(). */
    static void setHidpiScale(float scale);
    static float hidpiScale();
};
}
#endif
