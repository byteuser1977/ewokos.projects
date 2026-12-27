#include <ewui/Style.h>
#include <string.h>

namespace Ewok {

static float styleHidpiScale = 1.0f;

StyleTheme StyleTheme::defaults(bool dark) {
    return dark ? StyleTheme{0xff1c1c1e,0xfff5f5f7,0xffaeaeb2,0xff0a84ff,0xffffffff,0xff38383a}
                : StyleTheme{0xffffffff,0xff1d1d1f,0xff636366,0xff007aff,0xffffffff,0xffd1d1d6};
}

namespace {
// Stable opcode order shared with the host compiler.
enum Field {
    W,H,MinW,MinH,MaxW,MaxH,PL,PR,PT,PB,ML,MR,MT,MB,Gap,Flex,Row,Wrap,Align,Justify,
    Size,Bold,Text,Leading,Radius,Border,Opacity,Shadow,Duration,Absolute,Overflow,Top,Bottom,Left,Right,Bg,Fg,Stroke,Gradient,From,Via,To,Transition,Columns,Stop,Animation,Rotate,Scale,TX,TY,SkewX,SkewY,
    ShadowColor,ShadowX,ShadowY,Spread,Inset,Group,Peer,
    RowReverse,GapX,GapY,FlexGrow,FlexShrink,FlexBasis,AlignSelf,AlignContent,JustifyItems,JustifySelf,Order,GridRows,ColSpan,RowSpan,ColStart,RowStart,
    Display,OverflowX,OverflowY,SpaceX,SpaceY,SpaceXReverse,SpaceYReverse,
    FontWeight,Italic,FontFamily,TextTransform,TextDecoration,TextDecorationColor,
    DecorationThickness,UnderlineOffset,TextOverflow,WhiteSpace,LineHeightFactor,
    BgImage,BgSize,BgPosX,BgPosY,BgRepeat,
    OutlineWidth,OutlineColor,OutlineOffset,OutlineStyle,
    RingWidth,RingColor,RingInset,RingOffsetWidth,RingOffsetColor,
    BorderTopWidth,BorderRightWidth,BorderBottomWidth,BorderLeftWidth,
    BorderTopColor,BorderRightColor,BorderBottomColor,BorderLeftColor,
    RadiusTL,RadiusTR,RadiusBR,RadiusBL,TransitionMask,
    ScaleX,ScaleY,RotateX,RotateY,OriginX,OriginY,Perspective,PerspectiveOriginX,PerspectiveOriginY,
    BackfaceHidden,TransformStyle,TranslateZ,
    GridColsId,GridRowsId,GridAutoFlow,AutoRowsKind,AutoRowsValue,AutoColsKind,AutoColsValue,ColEnd,RowEnd,
    BorderCollapse,BorderSpacingX,BorderSpacingY,TableLayout,CaptionSide,
    TextShadowOn,TextShadowX,TextShadowY,TextShadowBlur,TextShadowColor,
    MixBlendMode,BgBlendMode,
    MaskImage,MaskSize,MaskPosX,MaskPosY,MaskRepeat,MaskMode,MaskComposite,MaskClip,MaskOrigin,MaskType,
    FilterBlur,FilterBrightness,FilterContrast,FilterGrayscale,FilterHueRotate,FilterInvert,FilterSaturate,FilterSepia,
    FilterDropX,FilterDropY,FilterDropBlur,FilterDropColor,FilterDropEnabled,
    BackdropBlur,BackdropBrightness,BackdropContrast,BackdropGrayscale,BackdropHueRotate,BackdropInvert,BackdropSaturate,BackdropSepia,
    Cursor,PointerEvents,UserSelect,ResizeMode,ScrollBehavior,
    ScrollMarginTop,ScrollMarginRight,ScrollMarginBottom,ScrollMarginLeft,
    ScrollPaddingTop,ScrollPaddingRight,ScrollPaddingBottom,ScrollPaddingLeft,
    ScrollSnapType,ScrollSnapStrictness,ScrollSnapAlign,ScrollSnapStop,
    ScrollbarWidth,ScrollbarGutter,ScrollbarColorTrack,ScrollbarColorThumb,
    Fields
};
int Style::* const members[] = {
    &Style::width,&Style::height,&Style::minWidth,&Style::minHeight,&Style::maxWidth,&Style::maxHeight,
    &Style::paddingLeft,&Style::paddingRight,&Style::paddingTop,&Style::paddingBottom,
    &Style::marginLeft,&Style::marginRight,&Style::marginTop,&Style::marginBottom,
    &Style::gap,&Style::flex,&Style::row,&Style::wrap,&Style::align,&Style::justify,
    &Style::fontSize,&Style::bold,&Style::textAlign,&Style::lineHeight,
    &Style::radius,&Style::borderWidth,&Style::opacity,&Style::shadow,&Style::duration,
    &Style::absolute,&Style::overflowHidden,&Style::top,&Style::bottom,&Style::left,&Style::right
};
static_assert(sizeof members/sizeof members[0]==Bg,"Style field mismatch");
unsigned bucket(int w) {
    return w>=1536?5:w>=1280?4:w>=1024?3:w>=768?2:w>=640?1:0;
}

struct Builder {
    Style result;
    uint64_t state;
    unsigned screen, screenContainer;
    int viewportWidth, containerWidth;
    StyleTheme theme;
    uint64_t ranks[Fields];
    Builder(uint64_t s,int vp,StyleTheme t,int cw):result{},state(s),screen(bucket(vp)),
            screenContainer(bucket(cw)),viewportWidth(vp),containerWidth(cw),theme(t),ranks{} {
        for(auto m:members) result.*m=-1;
        result.columns=result.gradient=-1;
        result.scale=100;
        result.shadowColor=0x50000000;
        result.top=result.bottom=result.left=result.right=-32768;
        result.rowReverse=result.gapX=result.gapY=-1;
        result.flexGrow=result.flexShrink=result.flexBasis=-1;
        result.alignSelf=result.alignContent=-1;
        result.justifyItems=result.justifySelf=-1;
        result.order=result.gridRows=-1;
        result.colSpan=result.rowSpan=-1;
        result.colStart=result.rowStart=-1;
        result.display=-1;
        result.overflowX=result.overflowY=-1;
        result.spaceX=result.spaceY=-1;
        result.spaceXReverse=result.spaceYReverse=-1;
        result.fontWeight=result.italic=result.fontFamily=-1;
        result.textTransform=result.textDecoration=-1;
        result.hasTextDecorationColor=false;
        result.decorationThickness=result.underlineOffset=-1;
        result.textOverflow=result.whiteSpace=result.lineHeightFactor=-1;
        result.bgImage=0;
        result.bgSize=result.bgPosX=result.bgPosY=result.bgRepeat=-1;
        result.outlineWidth=-1;
        result.hasOutlineColor=false;
        result.outlineOffset=result.outlineStyle=-1;
        result.ringWidth=-1;
        result.hasRingColor=false;
        result.ringInset=result.ringOffsetWidth=-1;
        result.hasRingOffsetColor=false;
        result.borderTopWidth=result.borderRightWidth=result.borderBottomWidth=result.borderLeftWidth=-1;
        result.hasBorderTopColor=result.hasBorderRightColor=false;
        result.hasBorderBottomColor=result.hasBorderLeftColor=false;
        result.radiusTL=result.radiusTR=result.radiusBR=result.radiusBL=-1;
        result.transitionMask=0;
        result.currentMask=0;
        result.scaleX=result.scaleY=-1;
        result.rotateX=result.rotateY=0;
        result.originX=result.originY=-1;
        result.perspective=-1;
        result.perspectiveOriginX=result.perspectiveOriginY=-1;
        result.backfaceHidden=result.transformStyle=-1;
        result.translateZ=0;
        result.gridColsId=result.gridRowsId=0;
        result.gridAutoFlow=-1;
        result.autoRowsKind=result.autoColsKind=-1;
        result.autoRowsValue=result.autoColsValue=0;
        result.colEnd=result.rowEnd=-1;
        result.borderCollapse=result.borderSpacingX=result.borderSpacingY=-1;
        result.tableLayout=result.captionSide=-1;
        result.textShadowOn=-1;
        result.textShadowX=result.textShadowY=result.textShadowBlur=0;
        result.hasTextShadowColor=false;
        result.mixBlendMode=result.bgBlendMode=-1;
        result.maskImage=0;
        result.maskSize=result.maskPosX=result.maskPosY=result.maskRepeat=-1;
        result.maskMode=result.maskComposite=result.maskClip=result.maskOrigin=result.maskType=-1;
        result.filterBlur=0; result.filterBrightness=100; result.filterContrast=100;
        result.filterGrayscale=0; result.filterHueRotate=0; result.filterInvert=0;
        result.filterSaturate=100; result.filterSepia=0;
        result.filterDropX=result.filterDropY=result.filterDropBlur=0;
        result.hasFilterDropColor=false;
        result.filterDropEnabled=0;
        result.backdropBlur=0; result.backdropBrightness=100; result.backdropContrast=100;
        result.backdropGrayscale=0; result.backdropHueRotate=0; result.backdropInvert=0;
        result.backdropSaturate=100; result.backdropSepia=0;
        result.cursor=-1;
        result.pointerEvents=-1;
        result.userSelect=-1;
        result.resizeMode=-1;
        result.scrollBehavior=-1;
        result.scrollMarginTop=result.scrollMarginRight=result.scrollMarginBottom=result.scrollMarginLeft=-1;
        result.scrollPaddingTop=result.scrollPaddingRight=result.scrollPaddingBottom=result.scrollPaddingLeft=-1;
        result.scrollSnapType=result.scrollSnapStrictness=result.scrollSnapAlign=result.scrollSnapStop=-1;
        result.scrollbarWidth=-1;
        result.scrollbarGutter=-1;
        result.scrollbarColorTrack=result.scrollbarColorThumb=0;
        result.hasScrollbarColor=false;
    }
    void operator()(StyleOp op) {
        if(op.field>=Fields) return;
        bool cq=(op.breakpoint&0x10)!=0;
        bool maxq=(op.breakpoint&0x20)!=0;
        int bp=op.breakpoint&0x0f;
        int width=cq?containerWidth:viewportWidth;
        if(bp>0 && bp<=5) {
            static const int thresholds[]={0,640,768,1024,1280,1536};
            if(width<=0) return;
            if(maxq) { if(width>=thresholds[bp]) return; }
            else { if(width<thresholds[bp]) return; }
        }
        if((state&op.states)!=op.states) return;
        // More conditions win, then state priority, larger screen, then source order.
        uint64_t rank=(uint64_t)(op.breakpoint&0x0f)+8ULL*op.states;
        for(uint64_t bits=op.states;bits;bits&=bits-1) rank+=8388608ULL;
        if(rank<ranks[op.field]) return;
        ranks[op.field]=rank;
        if(op.field<Bg) { result.*members[op.field]=(int)op.value; return; }
        switch(op.field) {
        case Display: result.display=(int)op.value; return;
        case OverflowX: result.overflowX=(int)op.value; return;
        case OverflowY: result.overflowY=(int)op.value; return;
        case SpaceX: result.spaceX=(int)op.value; return;
        case SpaceY: result.spaceY=(int)op.value; return;
        case SpaceXReverse: result.spaceXReverse=(int)op.value; return;
        case SpaceYReverse: result.spaceYReverse=(int)op.value; return;
        case FontWeight: result.fontWeight=(int)op.value; return;
        case Italic: result.italic=(int)op.value; return;
        case FontFamily: result.fontFamily=(int)op.value; return;
        case TextTransform: result.textTransform=(int)op.value; return;
        case TextDecoration: result.textDecoration=(int)op.value; return;
        case DecorationThickness: result.decorationThickness=(int)op.value; return;
        case UnderlineOffset: result.underlineOffset=(int)op.value; return;
        case TextOverflow: result.textOverflow=(int)op.value; return;
        case WhiteSpace: result.whiteSpace=(int)op.value; return;
        case LineHeightFactor: result.lineHeightFactor=(int)op.value; return;
        case BgImage: result.bgImage=(int)op.value; return;
        case BgSize: result.bgSize=(int)op.value; return;
        case BgPosX: result.bgPosX=(int)op.value; return;
        case BgPosY: result.bgPosY=(int)op.value; return;
        case BgRepeat: result.bgRepeat=(int)op.value; return;
        case OutlineWidth: result.outlineWidth=(int)op.value; return;
        case OutlineOffset: result.outlineOffset=(int)op.value; return;
        case OutlineStyle: result.outlineStyle=(int)op.value; return;
        case RingWidth: result.ringWidth=(int)op.value; return;
        case RingInset: result.ringInset=(int)op.value; return;
        case RingOffsetWidth: result.ringOffsetWidth=(int)op.value; return;
        case BorderTopWidth: result.borderTopWidth=(int)op.value; return;
        case BorderRightWidth: result.borderRightWidth=(int)op.value; return;
        case BorderBottomWidth: result.borderBottomWidth=(int)op.value; return;
        case BorderLeftWidth: result.borderLeftWidth=(int)op.value; return;
        case RadiusTL: result.radiusTL=(int)op.value; return;
        case RadiusTR: result.radiusTR=(int)op.value; return;
        case RadiusBR: result.radiusBR=(int)op.value; return;
        case RadiusBL: result.radiusBL=(int)op.value; return;
        case TransitionMask: result.transitionMask=(int)op.value; return;
        case ScaleX: result.scaleX=(int)op.value; return;
        case ScaleY: result.scaleY=(int)op.value; return;
        case RotateX: result.rotateX=(int)op.value; return;
        case RotateY: result.rotateY=(int)op.value; return;
        case OriginX: result.originX=(int)op.value; return;
        case OriginY: result.originY=(int)op.value; return;
        case Perspective: result.perspective=(int)op.value; return;
        case PerspectiveOriginX: result.perspectiveOriginX=(int)op.value; return;
        case PerspectiveOriginY: result.perspectiveOriginY=(int)op.value; return;
        case BackfaceHidden: result.backfaceHidden=(int)op.value; return;
        case TransformStyle: result.transformStyle=(int)op.value; return;
        case TranslateZ: result.translateZ=(int)op.value; return;
        case GridColsId: result.gridColsId=(int)op.value; return;
        case GridRowsId: result.gridRowsId=(int)op.value; return;
        case GridAutoFlow: result.gridAutoFlow=(int)op.value; return;
        case AutoRowsKind: result.autoRowsKind=(int)op.value; return;
        case AutoRowsValue: result.autoRowsValue=(int)op.value; return;
        case AutoColsKind: result.autoColsKind=(int)op.value; return;
        case AutoColsValue: result.autoColsValue=(int)op.value; return;
        case ColEnd: result.colEnd=(int)op.value; return;
        case RowEnd: result.rowEnd=(int)op.value; return;
        case BorderCollapse: result.borderCollapse=(int)op.value; return;
        case BorderSpacingX: result.borderSpacingX=(int)op.value; return;
        case BorderSpacingY: result.borderSpacingY=(int)op.value; return;
        case TableLayout: result.tableLayout=(int)op.value; return;
        case CaptionSide: result.captionSide=(int)op.value; return;
        case TextShadowOn: result.textShadowOn=(int)op.value; return;
        case TextShadowX: result.textShadowX=(int)op.value; return;
        case TextShadowY: result.textShadowY=(int)op.value; return;
        case TextShadowBlur: result.textShadowBlur=(int)op.value; return;
        case MixBlendMode: result.mixBlendMode=(int)op.value; return;
        case BgBlendMode: result.bgBlendMode=(int)op.value; return;
        case MaskImage: result.maskImage=(int)op.value; return;
        case MaskSize: result.maskSize=(int)op.value; return;
        case MaskPosX: result.maskPosX=(int)op.value; return;
        case MaskPosY: result.maskPosY=(int)op.value; return;
        case MaskRepeat: result.maskRepeat=(int)op.value; return;
        case MaskMode: result.maskMode=(int)op.value; return;
        case MaskComposite: result.maskComposite=(int)op.value; return;
        case MaskClip: result.maskClip=(int)op.value; return;
        case MaskOrigin: result.maskOrigin=(int)op.value; return;
        case MaskType: result.maskType=(int)op.value; return;
        case FilterBlur: result.filterBlur=(int)op.value; return;
        case FilterBrightness: result.filterBrightness=(int)op.value; return;
        case FilterContrast: result.filterContrast=(int)op.value; return;
        case FilterGrayscale: result.filterGrayscale=(int)op.value; return;
        case FilterHueRotate: result.filterHueRotate=(int)op.value; return;
        case FilterInvert: result.filterInvert=(int)op.value; return;
        case FilterSaturate: result.filterSaturate=(int)op.value; return;
        case FilterSepia: result.filterSepia=(int)op.value; return;
        case FilterDropX: result.filterDropX=(int)op.value; return;
        case FilterDropY: result.filterDropY=(int)op.value; return;
        case FilterDropBlur: result.filterDropBlur=(int)op.value; return;
        case FilterDropEnabled: result.filterDropEnabled=(int)op.value; return;
        case BackdropBlur: result.backdropBlur=(int)op.value; return;
        case BackdropBrightness: result.backdropBrightness=(int)op.value; return;
        case BackdropContrast: result.backdropContrast=(int)op.value; return;
        case BackdropGrayscale: result.backdropGrayscale=(int)op.value; return;
        case BackdropHueRotate: result.backdropHueRotate=(int)op.value; return;
        case BackdropInvert: result.backdropInvert=(int)op.value; return;
        case BackdropSaturate: result.backdropSaturate=(int)op.value; return;
        case BackdropSepia: result.backdropSepia=(int)op.value; return;
        case Cursor: result.cursor=(int)op.value; return;
        case PointerEvents: result.pointerEvents=(int)op.value; return;
        case UserSelect: result.userSelect=(int)op.value; return;
        case ResizeMode: result.resizeMode=(int)op.value; return;
        case ScrollBehavior: result.scrollBehavior=(int)op.value; return;
        case ScrollMarginTop: result.scrollMarginTop=(int)op.value; return;
        case ScrollMarginRight: result.scrollMarginRight=(int)op.value; return;
        case ScrollMarginBottom: result.scrollMarginBottom=(int)op.value; return;
        case ScrollMarginLeft: result.scrollMarginLeft=(int)op.value; return;
        case ScrollPaddingTop: result.scrollPaddingTop=(int)op.value; return;
        case ScrollPaddingRight: result.scrollPaddingRight=(int)op.value; return;
        case ScrollPaddingBottom: result.scrollPaddingBottom=(int)op.value; return;
        case ScrollPaddingLeft: result.scrollPaddingLeft=(int)op.value; return;
        case ScrollSnapType: result.scrollSnapType=(int)op.value; return;
        case ScrollSnapStrictness: result.scrollSnapStrictness=(int)op.value; return;
        case ScrollSnapAlign: result.scrollSnapAlign=(int)op.value; return;
        case ScrollSnapStop: result.scrollSnapStop=(int)op.value; return;
        case ScrollbarWidth: result.scrollbarWidth=(int)op.value; return;
        case ScrollbarGutter: result.scrollbarGutter=(int)op.value; return;
        case Animation: result.animation=op.value; return;
        case Rotate: result.rotate=(int)op.value; return;
        case Scale: result.scale=op.value; return;
        case TX: result.translateX=(int)op.value; return;
        case TY: result.translateY=(int)op.value; return;
        case SkewX: result.skewX=(int)op.value; return;
        case SkewY: result.skewY=(int)op.value; return;
        case ShadowX: result.shadowX=(int)op.value; return;
        case ShadowY: result.shadowY=(int)op.value; return;
        case Spread: result.shadowSpread=(int)op.value; return;
        case Inset: result.insetShadow=op.value; return;
        case Stop: result.stop=op.value; return;
        case Group: result.group=true; return;
        case Peer: result.peer=true; return;
        case RowReverse: result.rowReverse=(int)op.value; return;
        case GapX: result.gapX=(int)op.value; return;
        case GapY: result.gapY=(int)op.value; return;
        case FlexGrow: result.flexGrow=(int)op.value; return;
        case FlexShrink: result.flexShrink=(int)op.value; return;
        case FlexBasis: result.flexBasis=(int)op.value; return;
        case AlignSelf: result.alignSelf=(int)op.value; return;
        case AlignContent: result.alignContent=(int)op.value; return;
        case JustifyItems: result.justifyItems=(int)op.value; return;
        case JustifySelf: result.justifySelf=(int)op.value; return;
        case Order: result.order=(int)op.value; return;
        case GridRows: result.gridRows=(int)op.value; return;
        case ColSpan: result.colSpan=(int)op.value; return;
        case RowSpan: result.rowSpan=(int)op.value; return;
        case ColStart: result.colStart=(int)op.value; return;
        case RowStart: result.rowStart=(int)op.value; return;
        default: break;
        }
        if(op.field==Columns) {result.columns=(int)op.value; return;}
        if(op.field==Gradient) {result.gradient=(int)op.value; return;}
        if(op.field==Transition) {
            if(result.duration<0) result.duration=(int)op.value;
            return;
        }
        if(op.semantic==7) {
            // currentColor: remember which paint slot used it; resolved after
            // all ops have run so text color/theme fallback is known.
            switch(op.field) {
            case Bg: result.hasBackground=true; result.background=0; result.currentMask|=Style::CurrentBg; return;
            case Fg: result.hasColor=true; result.color=0; result.currentMask|=Style::CurrentFg; return;
            case TextDecorationColor: result.hasTextDecorationColor=true; result.textDecorationColor=0; result.currentMask|=Style::CurrentDecoration; return;
            case Stroke: result.hasBorderColor=true; result.borderColor=0; result.currentMask|=Style::CurrentBorder; return;
            case ShadowColor: result.hasShadowColor=true; result.shadowColor=0; result.currentMask|=Style::CurrentShadow; return;
            case BorderTopColor: result.hasBorderTopColor=true; result.borderTopColor=0; result.currentMask|=Style::CurrentBorderTop; return;
            case BorderRightColor: result.hasBorderRightColor=true; result.borderRightColor=0; result.currentMask|=Style::CurrentBorderRight; return;
            case BorderBottomColor: result.hasBorderBottomColor=true; result.borderBottomColor=0; result.currentMask|=Style::CurrentBorderBottom; return;
            case BorderLeftColor: result.hasBorderLeftColor=true; result.borderLeftColor=0; result.currentMask|=Style::CurrentBorderLeft; return;
            case OutlineColor: result.hasOutlineColor=true; result.outlineColor=0; result.currentMask|=Style::CurrentOutline; return;
            case RingColor: result.hasRingColor=true; result.ringColor=0; result.currentMask|=Style::CurrentRing; return;
            case RingOffsetColor: result.hasRingOffsetColor=true; result.ringOffsetColor=0; result.currentMask|=Style::CurrentRingOffset; return;
            default: return;
            }
        }
        uint32_t v=op.value;
        if(op.semantic) {
            const uint32_t colors[]={0,theme.surface,theme.primary,theme.secondary,
                                     theme.accent,theme.onAccent,theme.line};
            if(op.semantic>6) return;
            v=colors[op.semantic];
            v=(v&0xffffff)|((((v>>24)*(op.value>>24)+127)/255)<<24);
        }
        if(op.field==ShadowColor) {result.shadowColor=v; result.hasShadowColor=true;}
        if(op.field==TextShadowColor) {result.textShadowColor=v; result.hasTextShadowColor=true;}
        if(op.field==FilterDropColor) {result.filterDropColor=v; result.hasFilterDropColor=true;}
        if(op.field==ScrollbarColorTrack) {result.scrollbarColorTrack=v; result.hasScrollbarColor=true;}
        if(op.field==ScrollbarColorThumb) {result.scrollbarColorThumb=v; result.hasScrollbarColor=true;}
        if(op.field==TextDecorationColor) {result.textDecorationColor=v; result.hasTextDecorationColor=true;}
        if(op.field==OutlineColor) {result.outlineColor=v; result.hasOutlineColor=true;}
        if(op.field==RingColor) {result.ringColor=v; result.hasRingColor=true;}
        if(op.field==RingOffsetColor) {result.ringOffsetColor=v; result.hasRingOffsetColor=true;}
        if(op.field==BorderTopColor) {result.borderTopColor=v; result.hasBorderTopColor=true;}
        if(op.field==BorderRightColor) {result.borderRightColor=v; result.hasBorderRightColor=true;}
        if(op.field==BorderBottomColor) {result.borderBottomColor=v; result.hasBorderBottomColor=true;}
        if(op.field==BorderLeftColor) {result.borderLeftColor=v; result.hasBorderLeftColor=true;}
        if(op.field==From) {result.from=v; result.hasFrom=true;}
        if(op.field==Via) {result.via=v; result.hasVia=true;}
        if(op.field==To) {result.to=v; result.hasTo=true;}
        if(op.field==Bg) {result.background=v; result.hasBackground=true;}
        if(op.field==Fg) {result.color=v; result.hasColor=true;}
        if(op.field==Stroke) {result.borderColor=v; result.hasBorderColor=true;}
    }
};

bool eq(const char* a,const char* b) {return strcmp(a,b)==0;}
bool prefix(const char* s,const char* p) {return strncmp(s,p,strlen(p))==0;}
int digits(const char*& p) {
    if(*p<'0'||*p>'9') return -1;
    int v=0;
    do {
        v=v*10+(*p++-'0');
        if(v>32767) return -1;
    } while(*p>='0'&&*p<='9');
    return v;
}
int number(const char* s,int scale=1) {
    if(eq(s,"px")) return 1;
    bool literal=*s=='[';
    if(literal) { ++s; scale=1; }
    int v=digits(s);
    if(v<0) return -1;
    v*=scale;
    if(scale==4 && prefix(s,".5")) { v+=2; s+=2; }
    if(literal && prefix(s,"px")) s+=2;
    return v<=32767 && (literal?eq(s,"]"):!*s) ? v:-1;
}
// Tailwind sizing/position value: spacing scale, full/auto, fraction
// (e.g. 1/2), arbitrary [50%] or [31px].
const int LengthInvalid = -1000000;
int length(const char* s,int scale=4) {
    if(eq(s,"full")) return -2;
    if(eq(s,"auto")) return -1;
    if(*s=='[') {
        const char* p=s+1;
        int n=digits(p);
        if(n>=0 && *p=='%' && eq(p+1,"]") && n<=100)
            return Style::dimensionPercent(n*10);
        int v=number(s,1);
        return v<0 ? LengthInvalid : v;
    }
    const char* p=s;
    int num=digits(p);
    if(num>=0 && *p=='/') {
        ++p;
        int den=digits(p);
        if(den>0 && !*p) {
            int permille=(num*1000+den/2)/den;
            if(permille<0 || permille>1000) return LengthInvalid;
            return Style::dimensionPercent(permille);
        }
    }
    int v=number(s,scale);
    return v<0 ? LengthInvalid : v;
}
bool alignValue(const char* s,int& v) {
    if(eq(s,"auto")) v=-1;
    else if(eq(s,"start")) v=Style::Start;
    else if(eq(s,"center")) v=Style::Center;
    else if(eq(s,"end")) v=Style::End;
    else if(eq(s,"stretch")) v=Style::Stretch;
    else if(eq(s,"between")) v=Style::Between;
    else if(eq(s,"around")) v=Style::Around;
    else if(eq(s,"evenly")) v=Style::Evenly;
    else return false;
    return true;
}
int radiusSize(const char* s) {
    if(!*s || eq(s,"DEFAULT")) return 4;
    if(eq(s,"none")) return 0;
    if(eq(s,"sm")) return 2;
    if(eq(s,"md")) return 6;
    if(eq(s,"lg")) return 8;
    if(eq(s,"xl")) return 12;
    if(eq(s,"2xl")) return 16;
    if(eq(s,"3xl")) return 24;
    if(eq(s,"full")) return 32767;
    return number(s,1);
}
int overflowValue(const char* s) {
    if(eq(s,"hidden") || eq(s,"clip")) return 1;
    if(eq(s,"auto") || eq(s,"scroll")) return 2;
    if(eq(s,"visible")) return 0;
    return -1;
}

int parseScaleValue(const char* s) {
    if(*s == '[') {
        const char* p=s+1;
        int integer=digits(p);
        if(integer<0 || integer>10) return -1;
        int k=integer*100;
        if(*p=='.') {
            ++p;
            if(*p<'0'||*p>'9') return -1;
            k+=10*(*p++-'0');
            if(*p>='0'&&*p<='9') k+=*p++-'0';
        }
        if(!eq(p,"]")) return -1;
        return k;
    }
    return number(s,1);
}
const int AngleInvalid = -1000000;
int parseAngleValue(const char* s) {
    bool neg=false;
    if(*s=='-') { neg=true; s++; }
    int v=-1;
    if(*s=='[') {
        const char* p=s+1;
        v=digits(p);
        if(v<0) return AngleInvalid;
        if(prefix(p,"deg")) p+=3;
        if(!eq(p,"]")) return AngleInvalid;
    } else {
        const char* p=s;
        v=digits(p);
        if(v<0) return AngleInvalid;
        if(prefix(p,"deg")) p+=3;
        if(*p) return AngleInvalid;
    }
    return neg?-v:v;
}
int parsePercentValue(const char* s) {
    if(*s=='[') {
        const char* p=s+1;
        int v=digits(p);
        if(v<0) return -1;
        int frac=0, base=1;
        if(*p=='.') {
            ++p;
            while(*p>='0'&&*p<='9' && base<10000) { frac=frac*10+(*p++-'0'); base*=10; }
        }
        if(!eq(p,"%]") && !eq(p,"]")) return -1;
        return v*100 + (frac*100+base/2)/base;
    }
    int v=number(s,1);
    return v;
}
int parseBlurValue(const char* s) {
    if(*s==0) return 8;
    if(eq(s,"none")) return 0;
    if(eq(s,"sm")) return 4;
    if(eq(s,"md")) return 12;
    if(eq(s,"lg")) return 16;
    if(eq(s,"xl")) return 24;
    if(eq(s,"2xl")) return 40;
    if(eq(s,"3xl")) return 64;
    return length(s,1)==LengthInvalid ? -1 : length(s,1);
}
int blendModeValue(const char* s) {
    if(eq(s,"normal")) return Style::BlendNormal;
    if(eq(s,"multiply")) return Style::BlendMultiply;
    if(eq(s,"screen")) return Style::BlendScreen;
    if(eq(s,"overlay")) return Style::BlendOverlay;
    if(eq(s,"darken")) return Style::BlendDarken;
    if(eq(s,"lighten")) return Style::BlendLighten;
    if(eq(s,"color-dodge")) return Style::BlendColorDodge;
    if(eq(s,"color-burn")) return Style::BlendColorBurn;
    if(eq(s,"hard-light")) return Style::BlendHardLight;
    if(eq(s,"soft-light")) return Style::BlendSoftLight;
    if(eq(s,"difference")) return Style::BlendDifference;
    if(eq(s,"exclusion")) return Style::BlendExclusion;
    if(eq(s,"hue")) return Style::BlendHue;
    if(eq(s,"saturation")) return Style::BlendSaturation;
    if(eq(s,"color")) return Style::BlendColor;
    if(eq(s,"luminosity")) return Style::BlendLuminosity;
    return -1;
}
bool parseAutoTrack(const char* s,int& kind,int& val) {
    if(eq(s,"auto")||eq(s,"min-content")||eq(s,"max-content")||eq(s,"min")||eq(s,"max")) {
        kind=-1; val=0; return true;
    }
    if(eq(s,"fr")) { kind=1; val=1; return true; }
    if(*s=='[') {
        const char* p=s+1;
        int v=digits(p);
        if(v<0) return false;
        if(prefix(p,"px")) p+=2;
        else if(prefix(p,"fr")) { p+=2; if(eq(p,"]")) { kind=1; val=v; return true; } return false; }
        if(!eq(p,"]")) return false;
        kind=0; val=v; return true;
    }
    int v=number(s,4);
    if(v>=0) { kind=0; val=v; return true; }
    return false;
}
bool hex(const char* s,uint32_t& v) {
    unsigned n=0;
    v=0;
    for(;*s && *s!=']';s++,n++){
        char c=*s;
        if(c>='A'&&c<='F') c+='a'-'A';
        if(c>='a'&&c<='f') v=v*16+(c-'a'+10);
        else if(c>='0'&&c<='9') v=v*16+(c-'0');
        else return false;
    }
    if(!eq(s,"]")) return false;
    if(n==3) v=((v&0xf00)<<8 | (v&0xf0)<<4 | (v&15))*17;
    if(n==8) v=(v>>8)|(v<<24);
    else if(n==3||n==6) v|=0xff000000;
    else return false;
    return true;
}

struct Palette { const char* name; uint32_t colors[11]; };
const Palette palettes[] = {
    {"fuchsia",{0xfdf4ff,0xfae8ff,0xf5d0fe,0xf0abfc,0xe879f9,0xd946ef,0xc026d3,0xa21caf,0x86198f,0x701a75,0x4a044e}},
    {"yellow",{0xfefce8,0xfef9c3,0xfef08a,0xfde047,0xfacc15,0xeab308,0xca8a04,0xa16207,0x854d0e,0x713f12,0x422006}},
    {"orange",{0xfff7ed,0xffedd5,0xfed7aa,0xfdba74,0xfb923c,0xf97316,0xea580c,0xc2410c,0x9a3412,0x7c2d12,0x431407}},
    {"rose",{0xfff1f2,0xffe4e6,0xfecdd3,0xfda4af,0xfb7185,0xf43f5e,0xe11d48,0xbe123c,0x9f1239,0x881337,0x4c0519}},
    {"pink",{0xfdf2f8,0xfce7f3,0xfbcfe8,0xf9a8d4,0xf472b6,0xec4899,0xdb2777,0xbe185d,0x9d174d,0x831843,0x500724}},
    {"cyan",{0xecfeff,0xcffafe,0xa5f3fc,0x67e8f9,0x22d3ee,0x06b6d4,0x0891b2,0x0e7490,0x155e75,0x164e63,0x083344}},
    {"teal",{0xf0fdfa,0xccfbf1,0x99f6e4,0x5eead4,0x2dd4bf,0x14b8a6,0x0d9488,0x0f766e,0x115e59,0x134e4a,0x042f2e}},
    {"lime",{0xf7fee7,0xecfccb,0xd9f99d,0xbef264,0xa3e635,0x84cc16,0x65a30d,0x4d7c0f,0x3f6212,0x365314,0x1a2e05}},
    {"blue",{0xeff6ff,0xdbeafe,0xbfdbfe,0x93c5fd,0x60a5fa,0x3b82f6,0x2563eb,0x1d4ed8,0x1e40af,0x1e3a8a,0x172554}},
    {"gray",{0xf9fafb,0xf3f4f6,0xe5e7eb,0xd1d5db,0x9ca3af,0x6b7280,0x4b5563,0x374151,0x1f2937,0x111827,0x030712}},
    {"zinc",{0xfafafa,0xf4f4f5,0xe4e4e7,0xd4d4d8,0xa1a1aa,0x71717a,0x52525b,0x3f3f46,0x27272a,0x18181b,0x09090b}},
    {"slate",{0xf8fafc,0xf1f5f9,0xe2e8f0,0xcbd5e1,0x94a3b8,0x64748b,0x475569,0x334155,0x1e293b,0x0f172a,0x020617}},
    {"red",{0xfef2f2,0xfee2e2,0xfecaca,0xfca5a5,0xf87171,0xef4444,0xdc2626,0xb91c1c,0x991b1b,0x7f1d1d,0x450a0a}},
    {"green",{0xf0fdf4,0xdcfce7,0xbbf7d0,0x86efac,0x4ade80,0x22c55e,0x16a34a,0x15803d,0x166534,0x14532d,0x052e16}},
    {"emerald",{0xecfdf5,0xd1fae5,0xa7f3d0,0x6ee7b7,0x34d399,0x10b981,0x059669,0x047857,0x065f46,0x064e3b,0x022c22}},
    {"violet",{0xf5f3ff,0xede9fe,0xddd6fe,0xc4b5fd,0xa78bfa,0x8b5cf6,0x7c3aed,0x6d28d9,0x5b21b6,0x4c1d95,0x2e1065}},
    {"purple",{0xfaf5ff,0xf3e8ff,0xe9d5ff,0xd8b4fe,0xc084fc,0xa855f7,0x9333ea,0x7e22ce,0x6b21a8,0x581c87,0x3b0764}},
    {"amber",{0xfffbeb,0xfef3c7,0xfde68a,0xfcd34d,0xfbbf24,0xf59e0b,0xd97706,0xb45309,0x92400e,0x78350f,0x451a03}},
    {"sky",{0xf0f9ff,0xe0f2fe,0xbae6fd,0x7dd3fc,0x38bdf8,0x0ea5e9,0x0284c7,0x0369a1,0x075985,0x0c4a6e,0x082f49}},
    {"indigo",{0xeef2ff,0xe0e7ff,0xc7d2fe,0xa5b4fc,0x818cf8,0x6366f1,0x4f46e5,0x4338ca,0x3730a3,0x312e81,0x1e1b4b}},
    {"neutral",{0xfafafa,0xf5f5f5,0xe5e5e5,0xd4d4d4,0xa3a3a3,0x737373,0x525252,0x404040,0x262626,0x171717,0x0a0a0a}},
    {"stone",{0xfafaf9,0xf5f5f4,0xe7e5e4,0xd6d3d1,0xa8a29e,0x78716c,0x57534e,0x44403c,0x292524,0x1c1917,0x0c0a09}}
};

bool rgba(const char* s,uint32_t& v) {
    if(!prefix(s,"rgba(")) return false;
    s+=5;
    v=0;
    for(int i=0;i<3;i++) {
        int c=digits(s);
        if(c<0 || c>255 || *s!=',') return false;
        ++s;
        v=(v<<8)|c;
    }
    int a=digits(s);
    if(a<0 || a>1) return false;
    int base=1;
    if(*s=='.') {
        ++s;
        while(*s>='0' && *s<='9' && base<100000) {
            base*=10;
            a=10*a+(*s++-'0');
        }
    }
    if(a>base || !eq(s,")]")) return false;
    v|=((255u*a+base/2)/base)<<24;
    return true;
}
bool namedColor(char* s,uint32_t& v,uint8_t& semantic) {
    semantic=0;
    if(eq(s,"white")) { v=0xffffffff; return true; }
    if(eq(s,"transparent")) { v=0; return true; }
    if(eq(s,"black")) { v=0xff000000; return true; }
    static const char* const roles[]={"surface","primary","secondary","accent","on-accent","line",
                                      "card","inset","brand","brand-fill","on-brand","border"};
    static const uint8_t ids[]={1,2,3,4,5,6,1,1,4,4,5,6};
    for(unsigned i=0;i<sizeof ids;i++)
        if(eq(s,roles[i])) { semantic=ids[i]; return true; }
    char* dash=strchr(s,'-');
    if(!dash) return false;
    *dash=0;
    const char* p=dash+1;
    int shade=digits(p);
    if(*p || (shade!=50 && shade!=950 && (shade<100||shade>900||shade%100))) return false;
    for(auto& pal:palettes) if(eq(s,pal.name)) {
        v|=pal.colors[shade==950?10:shade/100];
        return true;
    }
    return false;
}

bool cssVarColor(const char* name, uint32_t& v, uint8_t& semantic) {
    if(!prefix(name,"--color-"))
        return false;
    const char* rest=name+8;
    char buf[64];
    unsigned n=strlen(rest);
    if(n>=sizeof(buf)) return false;
    memcpy(buf,rest,n+1);
    return namedColor(buf,v,semantic);
}

bool color(char* s,StyleOp& op) {
    int alpha=100;
    if(char* slash=strchr(s,'/')) {
        *slash=0;
        const char* p=slash+1;
        alpha=digits(p);
        if(*p||alpha<0||alpha>100) return false;
    }
    auto semanticValue=[&]() { return (uint32_t)(((255*alpha+50)/100)<<24) | 0x00ffffffu; };
    if(eq(s,"current") || eq(s,"currentColor")) {
        op.semantic=7;
        op.value=semanticValue();
        return true;
    }
    if(eq(s,"inherit")) {
        op.semantic=2;
        op.value=semanticValue();
        return true;
    }
    const char* vstart=NULL;
    const char* vend=NULL;
    if(prefix(s,"[var(") && s[strlen(s)-1]==']')
        vstart=s+5;
    else if(prefix(s,"var("))
        vstart=s+4;
    else if(s[0]=='(' && prefix(s+1,"--") && s[strlen(s)-1]==')')
        vstart=s+1;
    if(vstart != NULL) {
        const char* close=strchr(vstart,')');
        if(close == NULL) return false;
        const char* tail=close+1;
        if(!eq(tail,"") && !eq(tail,"]")) return false;
        char name[80];
        unsigned n=(unsigned)(close-vstart);
        if(n==0 || n>=sizeof(name)) return false;
        memcpy(name,vstart,n);
        name[n]=0;
        uint32_t v=0xff000000;
        uint8_t semantic=0;
        if(!cssVarColor(name,v,semantic)) return false;
        if(semantic) {
            op.semantic=semantic;
            op.value=semanticValue();
            return true;
        }
        op.value=(v&0xffffff)|((((v>>24)*alpha+50)/100)<<24);
        return true;
    }
    uint32_t v=0xff000000;
    uint8_t semantic=0;
    if(prefix(s,"[rgba(")) {
        if(!rgba(s+1,v)) return false;
    } else if(prefix(s,"[#")) {
        if(!hex(s+2,v)) return false;
    } else if(!namedColor(s,v,semantic)) {
        return false;
    }
    if(semantic) {
        op.semantic=semantic;
        op.value=semanticValue();
        return true;
    }
    op.value=(v&0xffffff)|((((v>>24)*alpha+50)/100)<<24);
    return true;
}

// Interned background-image URL table (StyleOp stores a small integer id).
static char styleUrls[128][160];
static unsigned styleUrlCount = 0;
int internUrl(const char* url) {
    if(url == NULL || url[0] == 0)
        return 0;
    for(unsigned i = 0; i < styleUrlCount; ++i)
        if(eq(styleUrls[i], url))
            return (int)i + 1;
    if(styleUrlCount >= sizeof(styleUrls) / sizeof(styleUrls[0]))
        return 0;
    unsigned n = strlen(url);
    if(n >= sizeof(styleUrls[0]))
        n = sizeof(styleUrls[0]) - 1;
    memcpy(styleUrls[styleUrlCount], url, n);
    styleUrls[styleUrlCount][n] = 0;
    return (int)(++styleUrlCount);
}

struct Token { const char* name; Field field; int value; };
const Token tokens[]={
    {"bg-linear-45",Gradient,Style::UpRight},
    {"animate-spin",Animation,Style::Spin},{"animate-bounce",Animation,Style::Bounce},
    {"animate-pulse",Animation,Style::Pulse},{"animate-ping",Animation,Style::Ping},
    {"animate-none",Animation,Style::None},{"bg-radial",Gradient,Style::Radial},{"bg-conic",Gradient,Style::Conic},
    {"transition-transform",Transition,150},{"transition-all",Transition,150},{"transition-opacity",Transition,150},
    {"group",Group,1},{"peer",Peer,1},
    {"grid",Columns,1},{"flex-1",Flex,1},{"flex-none",Flex,0},{"flex-auto",Flex,1},
    {"flex-wrap",Wrap,1},{"flex-nowrap",Wrap,0},{"flex-wrap-reverse",Wrap,2},
    {"grow",FlexGrow,1},{"grow-0",FlexGrow,0},{"shrink",FlexShrink,1},{"shrink-0",FlexShrink,0},
    {"basis-auto",FlexBasis,-1},{"basis-full",FlexBasis,-2},
    {"items-start",Align,Style::Start},{"items-end",Align,Style::End},{"items-center",Align,Style::Center},
    {"items-stretch",Align,Style::Stretch},{"justify-start",Justify,Style::Start},
    {"justify-end",Justify,Style::End},{"justify-center",Justify,Style::Center},
    {"justify-between",Justify,Style::Between},{"justify-around",Justify,Style::Around},
    {"justify-evenly",Justify,Style::Evenly},{"absolute",Absolute,1},{"relative",Absolute,0},
    {"static",Absolute,0},
    {"self-auto",AlignSelf,-1},{"self-start",AlignSelf,Style::Start},
    {"self-end",AlignSelf,Style::End},{"self-center",AlignSelf,Style::Center},
    {"self-stretch",AlignSelf,Style::Stretch},
    {"content-normal",AlignContent,-1},{"content-start",AlignContent,Style::Start},
    {"content-center",AlignContent,Style::Center},{"content-end",AlignContent,Style::End},
    {"content-between",AlignContent,Style::Between},{"content-around",AlignContent,Style::Around},
    {"content-evenly",AlignContent,Style::Evenly},{"content-stretch",AlignContent,Style::Stretch},
    {"justify-items-start",JustifyItems,Style::Start},
    {"justify-items-end",JustifyItems,Style::End},
    {"justify-items-center",JustifyItems,Style::Center},
    {"justify-items-stretch",JustifyItems,Style::Stretch},
    {"justify-self-auto",JustifySelf,-1},{"justify-self-start",JustifySelf,Style::Start},
    {"justify-self-end",JustifySelf,Style::End},{"justify-self-center",JustifySelf,Style::Center},
    {"justify-self-stretch",JustifySelf,Style::Stretch},
    {"order-first",Order,-9999},{"order-last",Order,9999},{"order-none",Order,0},
    {"overflow-hidden",Overflow,1},{"overflow-visible",Overflow,0},
    {"text-left",Text,Style::Start},{"text-center",Text,Style::Center},{"text-right",Text,Style::End},
    {"text-xs",Size,12},{"text-sm",Size,14},{"text-base",Size,16},{"text-lg",Size,18},
    {"text-xl",Size,20},{"text-2xl",Size,24},{"text-3xl",Size,30},{"text-4xl",Size,36},
    {"text-5xl",Size,48},{"text-6xl",Size,60},{"text-7xl",Size,72},
    {"text-8xl",Size,96},{"text-9xl",Size,128},{"font-normal",Bold,0},{"font-medium",Bold,0},
    {"font-semibold",Bold,1},{"font-bold",Bold,1},{"font-extrabold",Bold,1},
    {"rounded-none",Radius,0},{"rounded-sm",Radius,2},{"rounded",Radius,4},
    {"rounded-md",Radius,6},{"rounded-lg",Radius,8},{"rounded-xl",Radius,12},
    {"rounded-2xl",Radius,16},{"rounded-3xl",Radius,24},{"rounded-full",Radius,32767},
    {"border",Border,1},{"shadow-none",Shadow,0},{"shadow-sm",Shadow,2},{"shadow",Shadow,4},
    {"shadow-md",Shadow,6},{"shadow-lg",Shadow,10},{"shadow-xl",Shadow,16},{"shadow-2xl",Shadow,24},
    {"transition",Transition,150},{"transition-colors",Transition,150},{"transition-none",Duration,0},
    {"w-full",W,-2},{"h-full",H,-2}
};

template<class Sink> bool parseToken(char* s,Sink& sink) {
    StyleOp op={};
    while(char* c=strchr(s,':')) {
        *c=0;
        if(eq(s,"dark")) op.states|=Style::Dark;
        else if(eq(s,"hover")) op.states|=Style::Hover;
        else if(eq(s,"active")) op.states|=Style::Active;
        else if(eq(s,"focus")) op.states|=Style::Focus;
        else if(eq(s,"disabled")) op.states|=Style::Disabled;
        else if(eq(s,"first")) op.states|=Style::First;
        else if(eq(s,"last")) op.states|=Style::Last;
        else if(eq(s,"odd")) op.states|=Style::Odd;
        else if(eq(s,"even")) op.states|=Style::Even;
        else if(eq(s,"group-hover")) op.states|=Style::GroupHover;
        else if(eq(s,"group-active")) op.states|=Style::GroupActive;
        else if(eq(s,"group-focus")) op.states|=Style::GroupFocus;
        else if(eq(s,"peer-hover")) op.states|=Style::PeerHover;
        else if(eq(s,"peer-active")) op.states|=Style::PeerActive;
        else if(eq(s,"peer-focus")) op.states|=Style::PeerFocus;
        else if(eq(s,"peer-disabled")) op.states|=Style::PeerDisabled;
        else if(eq(s,"only")) op.states|=Style::Only;
        else if(eq(s,"checked")) op.states|=Style::Checked;
        else if(eq(s,"peer-checked")) op.states|=Style::PeerChecked;
        else if(eq(s,"indeterminate")) op.states|=Style::Indeterminate;
        else if(eq(s,"selected")) op.states|=Style::Selected;
        else if(eq(s,"expanded")||eq(s,"aria-expanded")) op.states|=Style::Expanded;
        else if(eq(s,"pressed")||eq(s,"aria-pressed")) op.states|=Style::Pressed;
        else if(eq(s,"focus-visible")) op.states|=Style::FocusVisible;
        else if(eq(s,"focus-within")) op.states|=Style::FocusWithin;
        else if(eq(s,"open")) op.states|=Style::Open;
        else if(eq(s,"closed")) op.states|=Style::Closed;
        else if(eq(s,"invalid")) op.states|=Style::Invalid;
        else if(eq(s,"required")) op.states|=Style::Required;
        else if(eq(s,"read-only")) op.states|=Style::ReadOnly;
        else if(eq(s,"placeholder")||eq(s,"placeholder-shown")) op.states|=Style::PlaceholderShown;
        else if(eq(s,"visited")) op.states|=Style::Visited;
        else if(eq(s,"target")) op.states|=Style::Target;
        else if(eq(s,"autofill")) op.states|=Style::Autofill;
        else if(eq(s,"user-valid")) op.states|=Style::UserValid;
        else if(eq(s,"user-invalid")) op.states|=Style::UserInvalid;
        else if(eq(s,"motion-safe")) op.states|=Style::MotionSafe;
        else if(eq(s,"motion-reduce")) op.states|=Style::MotionReduce;
        else if(eq(s,"print")) op.states|=Style::Print;
        else if(eq(s,"rtl")) op.states|=Style::Rtl;
        else if(eq(s,"ltr")) op.states|=Style::Ltr;
        else if(eq(s,"forced-colors")) op.states|=Style::ForcedColors;
        else if(eq(s,"before")) op.states|=Style::Before;
        else if(eq(s,"after")) op.states|=Style::After;
        else if(eq(s,"marker")) op.states|=Style::Marker;
        else if(eq(s,"selection")) op.states|=Style::Selection;
        else if(eq(s,"aria-checked")) op.states|=Style::Checked;
        else if(eq(s,"aria-selected")) op.states|=Style::Selected;
        else if(eq(s,"aria-disabled")) op.states|=Style::Disabled;
        else if(eq(s,"aria-invalid")) op.states|=Style::Invalid;
        else if(eq(s,"aria-required")) op.states|=Style::Required;
        else if(eq(s,"aria-readonly")) op.states|=Style::ReadOnly;
        else if(eq(s,"aria-open")) op.states|=Style::Open;
        else if(eq(s,"data-open")||eq(s,"data-[state=open]")||eq(s,"data-[open]")) op.states|=Style::Open;
        else if(eq(s,"data-closed")||eq(s,"data-[state=closed]")||eq(s,"data-[closed]")) op.states|=Style::Closed;
        else if(eq(s,"data-checked")||eq(s,"data-[state=checked]")||eq(s,"data-[checked]")) op.states|=Style::Checked;
        else if(eq(s,"data-selected")||eq(s,"data-[state=selected]")||eq(s,"data-[selected]")) op.states|=Style::Selected;
        else if(eq(s,"data-disabled")||eq(s,"data-[state=disabled]")||eq(s,"data-[disabled]")) op.states|=Style::Disabled;
        else if(eq(s,"data-invalid")||eq(s,"data-[state=invalid]")||eq(s,"data-[invalid]")) op.states|=Style::Invalid;
        else if(eq(s,"data-expanded")||eq(s,"data-[state=expanded]")||eq(s,"data-[expanded]")) op.states|=Style::Expanded;
        else if(eq(s,"data-pressed")) op.states|=Style::Pressed;
        else if(prefix(s,"aria-[") || prefix(s,"data-[")) {
            /* generic aria-[...]/data-[...] attribute selectors */
            size_t slen=strlen(s);
            if(slen>8 && s[slen-1]==']') {
                const char* b=s+6;
                const char* e=s+slen-1;
                char val[48]; size_t vn=0;
                const char* eqpos=NULL;
                for(const char* q=b;q<e;q++) if(*q=='=') {eqpos=q;break;}
                const char* vs=eqpos?eqpos+1:b;
                for(const char* q=vs;q<e && vn<sizeof(val)-1;q++) {
                    if(*q=='=' || *q=='[' || *q==']') continue;
                    val[vn++]=*q;
                }
                val[vn]=0;
                if(strstr(val,"checked")||strstr(val,"true")&&strstr(b,"checked")) op.states|=Style::Checked;
                else if(strstr(val,"selected")) op.states|=Style::Selected;
                else if(strstr(val,"open")) op.states|=Style::Open;
                else if(strstr(val,"closed")) op.states|=Style::Closed;
                else if(strstr(val,"disabled")) op.states|=Style::Disabled;
                else if(strstr(val,"invalid")) op.states|=Style::Invalid;
                else if(strstr(val,"required")) op.states|=Style::Required;
                else if(strstr(val,"expanded")) op.states|=Style::Expanded;
                else if(strstr(val,"pressed")) op.states|=Style::Pressed;
                else if(strstr(val,"readonly")) op.states|=Style::ReadOnly;
                else if(strstr(val,"valid")) op.states|=Style::UserValid;
            }
        }
        else {
            bool containerQuery=false;
            bool maxQuery=false;
            const char* q=s;
            if(*q=='@') { containerQuery=true; q++; }
            if(prefix(q,"max-")) { maxQuery=true; q+=4; }
            int bp=eq(q,"sm")?1:eq(q,"md")?2:eq(q,"lg")?3:eq(q,"xl")?4:eq(q,"2xl")?5:0;
            if(!bp) return false;
            int code=bp | (containerQuery?0x10:0) | (maxQuery?0x20:0);
            if(!op.breakpoint) op.breakpoint=(uint8_t)code;
        }
        s=c+1;
    }
    auto emit=[&](int f,int v) {op.field=f; op.value=v; sink(op);};
    if(eq(s,"hidden")) { emit(Display,Style::DisplayNone); return true; }
    if(eq(s,"block")) { emit(Display,Style::DisplayBlock); return true; }
    if(eq(s,"inline-block")) { emit(Display,Style::DisplayInlineBlock); return true; }
    if(eq(s,"inline")) { emit(Display,Style::DisplayInline); return true; }
    if(eq(s,"grid")) { emit(Display,Style::DisplayGrid); return true; }
    if(eq(s,"inline-grid")) { emit(Display,Style::DisplayInlineGrid); return true; }
    if(eq(s,"contents")) { emit(Display,Style::DisplayContents); return true; }
    if(eq(s,"flex")||eq(s,"flex-row")) {
        emit(Row,1); emit(RowReverse,0); emit(Display,Style::DisplayFlex); return true;
    }
    if(eq(s,"inline-flex")) {
        emit(Row,1); emit(RowReverse,0); emit(Display,Style::DisplayInlineFlex); return true;
    }
    if(eq(s,"flex-row-reverse")) { emit(Row,1); emit(RowReverse,1); return true; }
    if(eq(s,"flex-col")) { emit(Row,0); emit(RowReverse,0); return true; }
    if(eq(s,"flex-col-reverse")) { emit(Row,0); emit(RowReverse,1); return true; }
    int placeVal;
    if(prefix(s,"place-items-") && alignValue(s+12,placeVal)) {
        emit(Align,placeVal); emit(JustifyItems,placeVal); return true;
    }
    if(prefix(s,"place-self-") && alignValue(s+11,placeVal)) {
        emit(AlignSelf,placeVal); emit(JustifySelf,placeVal); return true;
    }
    if(prefix(s,"place-content-") && alignValue(s+14,placeVal)) {
        emit(AlignContent,placeVal);
        if(placeVal!=Style::Stretch) emit(Justify,placeVal);
        return true;
    }

    /* --- P0 utilities --- */
    if(eq(s,"italic")) { emit(Italic,1); return true; }
    if(eq(s,"not-italic")) { emit(Italic,0); return true; }
    if(eq(s,"uppercase")) { emit(TextTransform,1); return true; }
    if(eq(s,"lowercase")) { emit(TextTransform,2); return true; }
    if(eq(s,"capitalize")) { emit(TextTransform,3); return true; }
    if(eq(s,"normal-case")) { emit(TextTransform,0); return true; }
    if(eq(s,"underline")) { emit(TextDecoration,1); return true; }
    if(eq(s,"overline")) { emit(TextDecoration,2); return true; }
    if(eq(s,"line-through")) { emit(TextDecoration,4); return true; }
    if(eq(s,"no-underline")) { emit(TextDecoration,0); return true; }
    if(eq(s,"truncate")) { emit(TextOverflow,1); emit(WhiteSpace,1); emit(Overflow,1); return true; }
    if(eq(s,"text-ellipsis")) { emit(TextOverflow,1); return true; }
    if(eq(s,"text-clip")) { emit(TextOverflow,0); return true; }
    if(eq(s,"whitespace-nowrap")) { emit(WhiteSpace,1); return true; }
    if(eq(s,"whitespace-normal")) { emit(WhiteSpace,0); return true; }
    if(prefix(s,"underline-offset-")) {
        int v=number(s+17,1);
        if(v<0) return false;
        emit(UnderlineOffset,v);
        return true;
    }
    if(prefix(s,"decoration-")) {
        const char* p=s+11;
        if(eq(p,"solid")||eq(p,"double")||eq(p,"dotted")||eq(p,"dashed")||eq(p,"wavy"))
            return true;
        int v=number(p,1);
        if(v>=0) { emit(DecorationThickness,v); return true; }
        op.field=TextDecorationColor;
        if(!color(s+11,op)) return false;
        sink(op);
        return true;
    }
    if(eq(s,"font-sans")) { emit(FontFamily,0); return true; }
    if(eq(s,"font-serif")) { emit(FontFamily,1); return true; }
    if(eq(s,"font-mono")) { emit(FontFamily,2); return true; }
    if(prefix(s,"font-")) {
        static const struct { const char* name; int weight; } weights[]={
            {"thin",100},{"extralight",200},{"light",300},{"normal",400},
            {"medium",500},{"semibold",600},{"bold",700},{"extrabold",800},{"black",900}
        };
        for(auto& w:weights) if(eq(s+5,w.name)) {
            emit(FontWeight,w.weight);
            emit(Bold,w.weight>=600?1:0);
            return true;
        }
        int w=number(s+5,1);
        if(w>=100 && w<=900) {
            emit(FontWeight,w);
            emit(Bold,w>=600?1:0);
            return true;
        }
    }
    if(prefix(s,"leading-")) {
        const char* p=s+8;
        static const struct { const char* name; int factor; } factors[]={
            {"none",1000},{"tight",1250},{"snug",1375},{"normal",1500},
            {"relaxed",1625},{"loose",2000}
        };
        for(auto& f:factors) if(eq(p,f.name)) {
            emit(LineHeightFactor,f.factor);
            return true;
        }
    }
    if(prefix(s,"overflow-x-") || prefix(s,"overflow-y-")) {
        bool x=prefix(s,"overflow-x-");
        int v=overflowValue(s+11);
        if(v<0) return false;
        emit(x?OverflowX:OverflowY,v);
        return true;
    }
    if(prefix(s,"overflow-")) {
        int v=overflowValue(s+9);
        if(v<0) return false;
        emit(Overflow,v);
        return true;
    }
    if(eq(s,"space-x-reverse")) { emit(SpaceXReverse,1); return true; }
    if(eq(s,"space-y-reverse")) { emit(SpaceYReverse,1); return true; }
    {
        bool spaceNeg=false;
        const char* sp=s;
        if(*sp=='-') { spaceNeg=true; sp++; }
        if(prefix(sp,"space-x-") || prefix(sp,"space-y-")) {
            bool x=prefix(sp,"space-x-");
            int v=number(sp+8,4);
            if(v<0) return false;
            emit(x?SpaceX:SpaceY,spaceNeg?-v:v);
            return true;
        }
    }
    if(eq(s,"bg-none")) { emit(BgImage,0); return true; }
    if(prefix(s,"bg-[url(") && s[strlen(s)-1]==']' && s[strlen(s)-2]==')') {
        const char* a=s+8;
        const char* b=s+strlen(s)-2;
        while(a<b && (*a==' '||*a=='\t')) a++;
        while(b>a && (b[-1]==' '||b[-1]=='\t')) b--;
        if(b>a && (*a=='\''||*a=='"')) a++;
        if(b>a && (b[-1]=='\''||b[-1]=='"')) b--;
        char url[160];
        unsigned n=(unsigned)(b-a);
        if(n==0 || n>=sizeof(url)) return false;
        memcpy(url,a,n);
        url[n]=0;
        int id=internUrl(url);
        if(id<=0) return false;
        emit(BgImage,id);
        return true;
    }
    if(prefix(s,"bg-size-")) {
        const char* p=s+8;
        if(eq(p,"auto")) { emit(BgSize,0); return true; }
        if(eq(p,"cover")) { emit(BgSize,1); return true; }
        if(eq(p,"contain")) { emit(BgSize,2); return true; }
        return false;
    }
    if(eq(s,"bg-auto")) { emit(BgSize,0); return true; }
    if(eq(s,"bg-cover")) { emit(BgSize,1); return true; }
    if(eq(s,"bg-contain")) { emit(BgSize,2); return true; }
    if(eq(s,"bg-center")) { emit(BgPosX,50); emit(BgPosY,50); return true; }
    if(eq(s,"bg-top")) { emit(BgPosX,50); emit(BgPosY,0); return true; }
    if(eq(s,"bg-bottom")) { emit(BgPosX,50); emit(BgPosY,100); return true; }
    if(eq(s,"bg-left")) { emit(BgPosX,0); emit(BgPosY,50); return true; }
    if(eq(s,"bg-right")) { emit(BgPosX,100); emit(BgPosY,50); return true; }
    if(eq(s,"bg-top-left")||eq(s,"bg-left-top")) { emit(BgPosX,0); emit(BgPosY,0); return true; }
    if(eq(s,"bg-top-right")||eq(s,"bg-right-top")) { emit(BgPosX,100); emit(BgPosY,0); return true; }
    if(eq(s,"bg-bottom-left")||eq(s,"bg-left-bottom")) { emit(BgPosX,0); emit(BgPosY,100); return true; }
    if(eq(s,"bg-bottom-right")||eq(s,"bg-right-bottom")) { emit(BgPosX,100); emit(BgPosY,100); return true; }
    if(eq(s,"bg-repeat")) { emit(BgRepeat,0); return true; }
    if(eq(s,"bg-no-repeat")) { emit(BgRepeat,1); return true; }
    if(eq(s,"bg-repeat-x")) { emit(BgRepeat,2); return true; }
    if(eq(s,"bg-repeat-y")) { emit(BgRepeat,3); return true; }
    if(prefix(s,"border-")) {
        const char* p=s+7;
        int mask=0;
        if(*p=='x') { mask=10; p++; }
        else if(*p=='y') { mask=5; p++; }
        else if(*p=='t') { mask=1; p++; }
        else if(*p=='r') { mask=2; p++; }
        else if(*p=='b') { mask=4; p++; }
        else if(*p=='l') { mask=8; p++; }
        if(mask && (*p==0 || *p=='-')) {
            int width=-1;
            int field=-1;
            if(*p=='-') {
                ++p;
                if(*p==0) return false;
                width=number(p,1);
                if(width<0) {
                    if(mask==1) field=BorderTopColor;
                    else if(mask==2) field=BorderRightColor;
                    else if(mask==4) field=BorderBottomColor;
                    else if(mask==8) field=BorderLeftColor;
                    else {
                        // x/y color: apply color to both sides
                        op.field=BorderTopColor;
                        if(!color((char*)p,op)) return false;
                        StyleOp saved=op;
                        int f1 = mask==10 ? BorderLeftColor : BorderTopColor;
                        int f2 = mask==10 ? BorderRightColor : BorderBottomColor;
                        op.field=f1; sink(op);
                        op=saved; op.field=f2; sink(op);
                        return true;
                    }
                    if(!color((char*)p,op)) return false;
                    op.field=field;
                    sink(op);
                    return true;
                }
            }
            else width=1;
            if(width>=0) {
                if(mask&1) emit(BorderTopWidth,width);
                if(mask&2) emit(BorderRightWidth,width);
                if(mask&4) emit(BorderBottomWidth,width);
                if(mask&8) emit(BorderLeftWidth,width);
                return true;
            }
        }
    }
    if(prefix(s,"rounded-")) {
        const char* p=s+8;
        int mask=0;
        const char* rest=NULL;
        if(prefix(p,"tl")) { mask=1; rest=p+2; }
        else if(prefix(p,"tr")) { mask=2; rest=p+2; }
        else if(prefix(p,"br")) { mask=4; rest=p+2; }
        else if(prefix(p,"bl")) { mask=8; rest=p+2; }
        else if(*p=='t') { mask=1; rest=p+1; }
        else if(*p=='r') { mask=2; rest=p+1; }
        else if(*p=='b') { mask=4; rest=p+1; }
        else if(*p=='l') { mask=8; rest=p+1; }
        if(mask) {
            if(rest && *rest=='-') ++rest;
            else if(rest && *rest!=0) mask=0;
            if(mask) {
                int r=radiusSize(rest?rest:"");
                if(r<0) return false;
                if(mask&1) emit(RadiusTL,r);
                if(mask&2) emit(RadiusTR,r);
                if(mask&4) emit(RadiusBR,r);
                if(mask&8) emit(RadiusBL,r);
                return true;
            }
        }
    }
    if(eq(s,"outline-none")||eq(s,"outline-hidden")) { emit(OutlineWidth,0); return true; }
    if(eq(s,"outline")) { emit(OutlineWidth,1); return true; }
    if(prefix(s,"outline-offset-")) {
        int v=number(s+15,1);
        if(v<0) return false;
        emit(OutlineOffset,v);
        return true;
    }
    if(prefix(s,"outline-")) {
        const char* p=s+8;
        if(eq(p,"solid")) { emit(OutlineStyle,0); return true; }
        if(eq(p,"dashed")) { emit(OutlineStyle,1); return true; }
        if(eq(p,"dotted")) { emit(OutlineStyle,2); return true; }
        if(eq(p,"double")) { emit(OutlineStyle,3); return true; }
        int v=number(p,1);
        if(v>=0) { emit(OutlineWidth,v); return true; }
        op.field=OutlineColor;
        if(!color(s+8,op)) return false;
        sink(op);
        return true;
    }
    if(eq(s,"ring-inset")) { emit(RingInset,1); return true; }
    if(prefix(s,"ring-offset-")) {
        const char* p=s+12;
        int v=number(p,1);
        if(v>=0) { emit(RingOffsetWidth,v); return true; }
        op.field=RingOffsetColor;
        if(!color(s+12,op)) return false;
        sink(op);
        return true;
    }
    if(eq(s,"ring")) { emit(RingWidth,1); return true; }
    if(prefix(s,"ring-")) {
        const char* p=s+5;
        int v=number(p,1);
        if(v>=0) { emit(RingWidth,v); return true; }
        op.field=RingColor;
        if(!color(s+5,op)) return false;
        sink(op);
        return true;
    }
    if(eq(s,"transition")||eq(s,"transition-all")||eq(s,"transition-colors")||
            eq(s,"transition-transform")||eq(s,"transition-opacity")||eq(s,"transition-none")) {
        int mask=0;
        if(eq(s,"transition")||eq(s,"transition-all")) mask=Style::TransitionAll;
        else if(eq(s,"transition-colors")) mask=Style::TransitionColors;
        else if(eq(s,"transition-transform")) mask=Style::TransitionTransform;
        else if(eq(s,"transition-opacity")) mask=Style::TransitionOpacity;
        emit(TransitionMask,mask);
        emit(Transition,eq(s,"transition-none")?0:150);
        return true;
    }
    /* Spacing: positive/negative margins, auto margins and padding. */
    {
        bool mneg=false;
        const char* sp=s;
        if(*sp=='-') { mneg=true; sp++; }
        if(*sp=='p' || *sp=='m') {
            bool isMargin=(*sp=='m');
            int base=isMargin?ML:PL;
            const char* p=sp+1;
            char side=0;
            if(*p && *p!='-') {
                if(strchr("xylrtb",*p)) { side=*p; p++; }
            }
            if(*p=='-') {
                ++p;
                if(mneg && !isMargin) return false;
                if(eq(p,"auto")) {
                    if(!isMargin || mneg) return false;
                    if(!side||side=='x'||side=='l') emit(base,Style::MarginAuto);
                    if(!side||side=='x'||side=='r') emit(base+1,Style::MarginAuto);
                    if(!side||side=='y'||side=='t') emit(base+2,Style::MarginAuto);
                    if(!side||side=='y'||side=='b') emit(base+3,Style::MarginAuto);
                    return true;
                }
                int v=number(p,4);
                if(v<0 || (side && !strchr("xylrtb",side))) return false;
                if(mneg) v=-v;
                if(!side||side=='x'||side=='l') emit(base,v);
                if(!side||side=='x'||side=='r') emit(base+1,v);
                if(!side||side=='y'||side=='t') emit(base+2,v);
                if(!side||side=='y'||side=='b') emit(base+3,v);
                return true;
            }
        }
    }
    /* --- P1 utilities --- */
    {
        bool neg=false;
        const char* sp=s;
        if(*sp=='-') { neg=true; sp++; }
        if(prefix(sp,"scale-x-") || prefix(sp,"scale-y-")) {
            bool x=prefix(sp,"scale-x-");
            int v=parseScaleValue(sp+8);
            if(v<0) return false;
            if(neg) v=-v;
            emit(x?ScaleX:ScaleY,v);
            return true;
        }
        if(prefix(sp,"scale-")) {
            int v=parseScaleValue(sp+6);
            if(v<0) return false;
            if(neg) v=-v;
            emit(Scale,v);
            return true;
        }
        if(prefix(sp,"rotate-x-") || prefix(sp,"rotate-y-") || prefix(sp,"rotate-z-")) {
            int which=prefix(sp,"rotate-x-")?0:prefix(sp,"rotate-y-")?1:2;
            int v=parseAngleValue(sp+9);
            if(v==AngleInvalid) return false;
            if(neg) v=-v;
            emit(which==0?RotateX:which==1?RotateY:Rotate, v);
            return true;
        }
        if(prefix(sp,"rotate-")) {
            int v=parseAngleValue(sp+7);
            if(v==AngleInvalid) return false;
            if(neg) v=-v;
            emit(Rotate,v);
            return true;
        }
        if(prefix(sp,"translate-x-") || prefix(sp,"translate-y-")) {
            bool x=prefix(sp,"translate-x-");
            int v=length(sp+12,4);
            if(v==LengthInvalid || v==-1) return false;
            int out;
            if(v==Style::DimensionFull)
                out=Style::translatePercent(1000);
            else if(Style::isDimensionPercent(v)) {
                int permille=-v-100000;
                out=Style::translatePercent(permille);
            }
            else out=v;
            if(neg) {
                if(v==Style::DimensionFull)
                    out=Style::translatePercent(-1000);
                else if(Style::isDimensionPercent(v)) {
                    int permille=-v-100000;
                    out=Style::translatePercent(-permille);
                }
                else out=-out;
            }
            emit(x?TX:TY,out);
            return true;
        }
        if(prefix(sp,"translate-z-")) {
            int v=number(sp+12,4);
            if(v<0) return false;
            if(neg) v=-v;
            emit(TranslateZ,v);
            return true;
        }
    }
    if(prefix(s,"origin-")) {
        static const struct { const char* name; int x,y; } origins[]={
            {"center",50,50},{"top",50,0},{"top-right",100,0},{"right",100,50},
            {"bottom-right",100,100},{"bottom",50,100},{"bottom-left",0,100},
            {"left",0,50},{"top-left",0,0}
        };
        for(auto& o:origins) if(eq(s+7,o.name)) {
            emit(OriginX,o.x); emit(OriginY,o.y); return true;
        }
        if(s[7]=='[') {
            const char* p=s+8;
            int x=digits(p); if(x<0||x>100) return false;
            if(*p=='%') p++;
            if(*p!='_') return false;
            p++;
            int y=digits(p); if(y<0||y>100) return false;
            if(*p=='%') p++;
            if(!eq(p,"]")) return false;
            emit(OriginX,x); emit(OriginY,y);
            return true;
        }
    }
    if(eq(s,"perspective-none")) { emit(Perspective,0); return true; }
    if(prefix(s,"perspective-origin-")) {
        static const struct { const char* name; int x,y; } origins[]={
            {"center",50,50},{"top",50,0},{"top-right",100,0},{"right",100,50},
            {"bottom-right",100,100},{"bottom",50,100},{"bottom-left",0,100},
            {"left",0,50},{"top-left",0,0}
        };
        for(auto& o:origins) if(eq(s+19,o.name)) {
            emit(PerspectiveOriginX,o.x); emit(PerspectiveOriginY,o.y); return true;
        }
    }
    if(prefix(s,"perspective-")) {
        const char* p=s+12;
        if(eq(p,"dramatic")) { emit(Perspective,100); return true; }
        if(eq(p,"near")) { emit(Perspective,300); return true; }
        if(eq(p,"normal")) { emit(Perspective,500); return true; }
        if(eq(p,"midrange")) { emit(Perspective,800); return true; }
        if(eq(p,"distant")) { emit(Perspective,1200); return true; }
        int v=length(p,1);
        if(v>=0) { emit(Perspective,v); return true; }
        return false;
    }
    if(eq(s,"transform-none")) {
        emit(Rotate,0); emit(RotateX,0); emit(RotateY,0); emit(Scale,100);
        emit(ScaleX,-1); emit(ScaleY,-1); emit(TX,0); emit(TY,0);
        emit(TranslateZ,0); emit(SkewX,0); emit(SkewY,0);
        return true;
    }
    if(eq(s,"transform-gpu")||eq(s,"transform-cpu")||eq(s,"transform")) return true;
    if(eq(s,"transform-style-flat")) { emit(TransformStyle,0); return true; }
    if(eq(s,"transform-style-preserve-3d")) { emit(TransformStyle,1); return true; }
    if(eq(s,"backface-visible")) { emit(BackfaceHidden,0); return true; }
    if(eq(s,"backface-hidden")) { emit(BackfaceHidden,1); return true; }

    /* Grid P1 */
    if((prefix(s,"grid-cols-[")||prefix(s,"grid-rows-[")) && s[strlen(s)-1]==']') {
        bool cols=prefix(s,"grid-cols-[");
        const char* a=s+11;
        const char* b=s+strlen(s)-1;
        char buf[160];
        unsigned n=(unsigned)(b-a);
        if(n==0 || n>=sizeof(buf)) return false;
        memcpy(buf,a,n);
        buf[n]=0;
        int id=internUrl(buf);
        if(id<=0) return false;
        if(cols) { emit(Columns,0); emit(GridColsId,id); }
        else { emit(GridRows,0); emit(GridRowsId,id); }
        return true;
    }
    if(prefix(s,"col-end-")||prefix(s,"row-end-")) {
        bool col=prefix(s,"col-end-");
        const char* p=s+8;
        if(eq(p,"auto")) { emit(col?ColEnd:RowEnd,-1); return true; }
        int n=digits(p);
        if(*p||n<1||n>64) return false;
        emit(col?ColEnd:RowEnd,n);
        return true;
    }
    if(eq(s,"grid-flow-row")) { emit(GridAutoFlow,0); return true; }
    if(eq(s,"grid-flow-col")) { emit(GridAutoFlow,1); return true; }
    if(eq(s,"grid-flow-dense")) { emit(GridAutoFlow,2); return true; }
    if(eq(s,"grid-flow-row-dense")) { emit(GridAutoFlow,2); return true; }
    if(eq(s,"grid-flow-col-dense")) { emit(GridAutoFlow,3); return true; }
    if(prefix(s,"auto-cols-")||prefix(s,"auto-rows-")) {
        bool cols=prefix(s,"auto-cols-");
        int kind=-1,val=0;
        if(!parseAutoTrack(s+10,kind,val)) return false;
        if(cols) { emit(AutoColsKind,kind); emit(AutoColsValue,val); }
        else { emit(AutoRowsKind,kind); emit(AutoRowsValue,val); }
        return true;
    }

    /* Table utilities */
    if(eq(s,"table")) { emit(Display,Style::DisplayTable); return true; }
    if(eq(s,"inline-table")) { emit(Display,Style::DisplayInlineTable); return true; }
    if(eq(s,"table-caption")) { emit(Display,Style::DisplayTableCaption); return true; }
    if(eq(s,"table-cell")) { emit(Display,Style::DisplayTableCell); return true; }
    if(eq(s,"table-column")) { emit(Display,Style::DisplayTableColumn); return true; }
    if(eq(s,"table-column-group")) { emit(Display,Style::DisplayTableColumnGroup); return true; }
    if(eq(s,"table-footer-group")) { emit(Display,Style::DisplayTableFooterGroup); return true; }
    if(eq(s,"table-header-group")) { emit(Display,Style::DisplayTableHeaderGroup); return true; }
    if(eq(s,"table-row-group")) { emit(Display,Style::DisplayTableRowGroup); return true; }
    if(eq(s,"table-row")) { emit(Display,Style::DisplayTableRow); return true; }
    if(eq(s,"border-collapse")) { emit(BorderCollapse,1); return true; }
    if(eq(s,"border-separate")) { emit(BorderCollapse,0); return true; }
    if(prefix(s,"border-spacing-x-")||prefix(s,"border-spacing-y-")) {
        bool x=prefix(s,"border-spacing-x-");
        int v=length(s+(x?17:17),4);
        if(v==LengthInvalid || v<0 || v==Style::DimensionFull || Style::isDimensionPercent(v)) return false;
        emit(x?BorderSpacingX:BorderSpacingY,v);
        return true;
    }
    if(prefix(s,"border-spacing-")) {
        int v=length(s+15,4);
        if(v==LengthInvalid || v<0 || v==Style::DimensionFull || Style::isDimensionPercent(v)) return false;
        emit(BorderSpacingX,v); emit(BorderSpacingY,v);
        return true;
    }
    if(eq(s,"table-auto")) { emit(TableLayout,0); return true; }
    if(eq(s,"table-fixed")) { emit(TableLayout,1); return true; }
    if(eq(s,"caption-top")) { emit(CaptionSide,0); return true; }
    if(eq(s,"caption-bottom")) { emit(CaptionSide,1); return true; }

    /* Text shadow / blend modes / masks */
    if(eq(s,"text-shadow-none")) { emit(TextShadowOn,0); return true; }
    if(eq(s,"text-shadow")||prefix(s,"text-shadow-")) {
        const char* p=eq(s,"text-shadow")?NULL:s+12;
        if(p==NULL) { emit(TextShadowOn,1); emit(TextShadowX,0); emit(TextShadowY,2); emit(TextShadowBlur,4); return true; }
        struct Preset { const char* n; int x,y,blur; } ps[]={
            {"2xs",0,1,0},{"xs",0,1,1},{"sm",0,1,2},{"md",0,2,4},{"lg",0,4,8}
        };
        for(auto& pr:ps) if(eq(p,pr.n)) {
            emit(TextShadowOn,1); emit(TextShadowX,pr.x); emit(TextShadowY,pr.y); emit(TextShadowBlur,pr.blur);
            return true;
        }
        if(*p=='[' && s[strlen(s)-1]==']') {
            char buf[160];
            unsigned n=(unsigned)strlen(p)-2;
            if(n>=sizeof(buf)) return false;
            memcpy(buf,p+1,n); buf[n]=0;
            char* parts[4]; int np=0;
            char* q=buf;
            while(np<4) {
                parts[np++]=q;
                char* us=strchr(q,'_');
                if(!us) break;
                *us=0; q=us+1;
            }
            if(np<2) return false;
            auto shadowNum=[](const char* v,int& out)->bool {
                int neg=0; if(*v=='-') {neg=1;v++;}
                int n=0; int cnt=0;
                while(*v>='0'&&*v<='9') { n=n*10+(*v-'0'); v++; cnt++; }
                if(cnt==0) return false;
                if(v[0]=='p'&&v[1]=='x') v+=2;
                if(*v) return false;
                out=neg ? -n : n;
                return true;
            };
            int x=0,y=0,blur=0;
            if(!shadowNum(parts[0],x)||!shadowNum(parts[1],y)) return false;
            if(np>=3 && !shadowNum(parts[2],blur)) return false;
            if(blur<0) blur=0;
            emit(TextShadowOn,1); emit(TextShadowX,x); emit(TextShadowY,y); emit(TextShadowBlur,blur);
            if(np>=4) {
                char cbuf[48];
                const char* cpart=parts[3];
                if(cpart[0]=='#') {
                    size_t clen=strlen(cpart);
                    if(clen>0 && clen+2<sizeof(cbuf)) {
                        cbuf[0]='[';
                        memcpy(cbuf+1,cpart,clen);
                        cbuf[clen+1]=']'; cbuf[clen+2]=0;
                        cpart=cbuf;
                    }
                }
                op.field=TextShadowColor;
                if(color((char*)cpart,op)) sink(op);
            }
            return true;
        }
        op.field=TextShadowColor;
        if(!color(s+12,op)) return false;
        sink(op);
        emit(TextShadowOn,1);
        return true;
    }
    if(prefix(s,"mix-blend-")) {
        int m=blendModeValue(s+10);
        if(m<0) return false;
        emit(MixBlendMode,m);
        return true;
    }
    if(prefix(s,"bg-blend-")) {
        int m=blendModeValue(s+9);
        if(m<0) return false;
        emit(BgBlendMode,m);
        return true;
    }
    if(eq(s,"mask-none")) { emit(MaskImage,0); return true; }
    if(prefix(s,"mask-[url(") && s[strlen(s)-1]==']' && s[strlen(s)-2]==')') {
        const char* a=s+10;
        const char* b=s+strlen(s)-2;
        while(a<b && (*a==' '||*a=='\t')) a++;
        while(b>a && (b[-1]==' '||b[-1]=='\t')) b--;
        if(b>a && (*a=='\''||*a=='"')) a++;
        if(b>a && (b[-1]=='\''||b[-1]=='"')) b--;
        char url[160];
        unsigned n=(unsigned)(b-a);
        if(n==0 || n>=sizeof(url)) return false;
        memcpy(url,a,n); url[n]=0;
        int id=internUrl(url);
        if(id<=0) return false;
        emit(MaskImage,id);
        return true;
    }
    if(eq(s,"mask-alpha")) { emit(MaskMode,0); emit(MaskType,0); return true; }
    if(eq(s,"mask-luminance")) { emit(MaskMode,1); emit(MaskType,1); return true; }
    if(eq(s,"mask-match")) { emit(MaskMode,2); return true; }
    if(eq(s,"mask-type-alpha")) { emit(MaskType,0); return true; }
    if(eq(s,"mask-type-luminance")) { emit(MaskType,1); return true; }
    if(eq(s,"mask-auto")) { emit(MaskSize,0); return true; }
    if(eq(s,"mask-cover")) { emit(MaskSize,1); return true; }
    if(eq(s,"mask-contain")) { emit(MaskSize,2); return true; }
    if(eq(s,"mask-center")) { emit(MaskPosX,50); emit(MaskPosY,50); return true; }
    if(eq(s,"mask-top")) { emit(MaskPosX,50); emit(MaskPosY,0); return true; }
    if(eq(s,"mask-bottom")) { emit(MaskPosX,50); emit(MaskPosY,100); return true; }
    if(eq(s,"mask-left")) { emit(MaskPosX,0); emit(MaskPosY,50); return true; }
    if(eq(s,"mask-right")) { emit(MaskPosX,100); emit(MaskPosY,50); return true; }
    if(eq(s,"mask-top-left")||eq(s,"mask-left-top")) { emit(MaskPosX,0); emit(MaskPosY,0); return true; }
    if(eq(s,"mask-top-right")||eq(s,"mask-right-top")) { emit(MaskPosX,100); emit(MaskPosY,0); return true; }
    if(eq(s,"mask-bottom-left")||eq(s,"mask-left-bottom")) { emit(MaskPosX,0); emit(MaskPosY,100); return true; }
    if(eq(s,"mask-bottom-right")||eq(s,"mask-right-bottom")) { emit(MaskPosX,100); emit(MaskPosY,100); return true; }
    if(prefix(s,"mask-position-")) {
        const char* p=s+14;
        if(eq(p,"center")) { emit(MaskPosX,50); emit(MaskPosY,50); return true; }
        if(eq(p,"top")) { emit(MaskPosX,50); emit(MaskPosY,0); return true; }
        if(eq(p,"bottom")) { emit(MaskPosX,50); emit(MaskPosY,100); return true; }
        if(eq(p,"left")) { emit(MaskPosX,0); emit(MaskPosY,50); return true; }
        if(eq(p,"right")) { emit(MaskPosX,100); emit(MaskPosY,50); return true; }
        if(eq(p,"top-left")) { emit(MaskPosX,0); emit(MaskPosY,0); return true; }
        if(eq(p,"top-right")) { emit(MaskPosX,100); emit(MaskPosY,0); return true; }
        if(eq(p,"bottom-left")) { emit(MaskPosX,0); emit(MaskPosY,100); return true; }
        if(eq(p,"bottom-right")) { emit(MaskPosX,100); emit(MaskPosY,100); return true; }
        return false;
    }
    if(eq(s,"mask-repeat")) { emit(MaskRepeat,0); return true; }
    if(eq(s,"mask-no-repeat")) { emit(MaskRepeat,1); return true; }
    if(eq(s,"mask-repeat-x")) { emit(MaskRepeat,2); return true; }
    if(eq(s,"mask-repeat-y")) { emit(MaskRepeat,3); return true; }
    if(prefix(s,"mask-clip-")) {
        const char* p=s+10;
        if(eq(p,"border")) { emit(MaskClip,0); return true; }
        if(eq(p,"padding")) { emit(MaskClip,1); return true; }
        if(eq(p,"content")) { emit(MaskClip,2); return true; }
        if(eq(p,"text")) { emit(MaskClip,3); return true; }
        if(eq(p,"no-clip")||eq(p,"border-box")) { emit(MaskClip,4); return true; }
        return false;
    }
    if(eq(s,"mask-no-clip")) { emit(MaskClip,4); return true; }
    if(prefix(s,"mask-origin-")) {
        const char* p=s+12;
        if(eq(p,"border")) { emit(MaskOrigin,0); return true; }
        if(eq(p,"padding")) { emit(MaskOrigin,1); return true; }
        if(eq(p,"content")) { emit(MaskOrigin,2); return true; }
        return false;
    }
    if(prefix(s,"mask-composite-")) {
        const char* p=s+15;
        if(eq(p,"add")) { emit(MaskComposite,0); return true; }
        if(eq(p,"subtract")) { emit(MaskComposite,1); return true; }
        if(eq(p,"intersect")) { emit(MaskComposite,2); return true; }
        if(eq(p,"exclude")) { emit(MaskComposite,3); return true; }
        return false;
    }
    if(prefix(s,"mask-size-")) {
        const char* p=s+10;
        if(eq(p,"auto")) { emit(MaskSize,0); return true; }
        if(eq(p,"cover")) { emit(MaskSize,1); return true; }
        if(eq(p,"contain")) { emit(MaskSize,2); return true; }
        return false;
    }

    /* Filters / backdrop filters */
    {
        auto filterName=[&](const char* f, bool bd)->int {
            if(eq(f,"filter-none")) {
                int blur=bd?BackdropBlur:FilterBlur;
                emit(blur,0);
                emit(bd?BackdropBrightness:FilterBrightness,100);
                emit(bd?BackdropContrast:FilterContrast,100);
                emit(bd?BackdropGrayscale:FilterGrayscale,0);
                emit(bd?BackdropHueRotate:FilterHueRotate,0);
                emit(bd?BackdropInvert:FilterInvert,0);
                emit(bd?BackdropSaturate:FilterSaturate,100);
                emit(bd?BackdropSepia:FilterSepia,0);
                return 1;
            }
            if(eq(f,"blur")||prefix(f,"blur-")) {
                int v=parseBlurValue(eq(f,"blur")?"":f+5);
                if(v<0) return -1;
                emit(bd?BackdropBlur:FilterBlur,v);
                return 1;
            }
            if(prefix(f,"brightness-")) {
                int v=parsePercentValue(f+11);
                if(v<0) return -1;
                emit(bd?BackdropBrightness:FilterBrightness,v);
                return 1;
            }
            if(prefix(f,"contrast-")) {
                int v=parsePercentValue(f+9);
                if(v<0) return -1;
                emit(bd?BackdropContrast:FilterContrast,v);
                return 1;
            }
            if(eq(f,"grayscale")||prefix(f,"grayscale-")) {
                int v=eq(f,"grayscale")?100:parsePercentValue(f+10);
                if(v<0) return -1;
                emit(bd?BackdropGrayscale:FilterGrayscale,v);
                return 1;
            }
            if(prefix(f,"hue-rotate-")) {
                int v=parseAngleValue(f+11);
                if(v==AngleInvalid) return -1;
                emit(bd?BackdropHueRotate:FilterHueRotate,v);
                return 1;
            }
            if(eq(f,"invert")||prefix(f,"invert-")) {
                int v=eq(f,"invert")?100:parsePercentValue(f+7);
                if(v<0) return -1;
                emit(bd?BackdropInvert:FilterInvert,v);
                return 1;
            }
            if(eq(f,"saturate")||prefix(f,"saturate-")) {
                int v=eq(f,"saturate")?150:parsePercentValue(f+9);
                if(v<0) return -1;
                emit(bd?BackdropSaturate:FilterSaturate,v);
                return 1;
            }
            if(eq(f,"sepia")||prefix(f,"sepia-")) {
                int v=eq(f,"sepia")?100:parsePercentValue(f+6);
                if(v<0) return -1;
                emit(bd?BackdropSepia:FilterSepia,v);
                return 1;
            }
            if(!bd && (eq(f,"drop-shadow")||prefix(f,"drop-shadow-"))) {
                const char* p=eq(f,"drop-shadow")?NULL:f+12;
                if(p==NULL) {
                    emit(FilterDropEnabled,1); emit(FilterDropX,0); emit(FilterDropY,1);
                    emit(FilterDropBlur,2);
                    return 1;
                }
                if(eq(p,"none")) { emit(FilterDropEnabled,0); return 1; }
                struct DP { const char* n; int x,y,blur; } dps[]={
                    {"sm",0,1,2},{"md",0,4,6},{"lg",0,8,12},{"xl",0,12,20},{"2xl",0,20,32}
                };
                for(auto& d:dps) if(eq(p,d.n)) {
                    emit(FilterDropEnabled,1); emit(FilterDropX,d.x); emit(FilterDropY,d.y);
                    emit(FilterDropBlur,d.blur);
                    return 1;
                }
                if(*p=='[' && f[strlen(f)-1]==']') {
                    char buf[160];
                    unsigned n=(unsigned)strlen(p)-2;
                    if(n>=sizeof(buf)) return -1;
                    memcpy(buf,p+1,n); buf[n]=0;
                    char* parts[4]; int np=0; char* q=buf;
                    while(np<4) {
                        parts[np++]=q;
                        char* us=strchr(q,'_');
                        if(!us) break;
                        *us=0; q=us+1;
                    }
                    if(np<2) return -1;
                    int x=number(parts[0],1), y=number(parts[1],1);
                    if(x<0||y<0) return -1;
                    int blur=0;
                    if(np>=3) { blur=number(parts[2],1); if(blur<0) blur=0; }
                    emit(FilterDropEnabled,1); emit(FilterDropX,x); emit(FilterDropY,y);
                    emit(FilterDropBlur,blur);
                    if(np>=4) {
                        op.field=FilterDropColor;
                        if(color(parts[3],op)) sink(op);
                    }
                    return 1;
                }
                return -1;
            }
            return 0;
        };
        if(prefix(s,"backdrop-")) {
            int r=filterName(s+9,true);
            if(r!=0) return r>0;
        }
        else {
            int r=filterName(s,false);
            if(r!=0) return r>0;
        }
    }

    /* Interactivity */
    if(eq(s,"pointer-events-none")) { emit(PointerEvents,0); return true; }
    if(eq(s,"pointer-events-auto")) { emit(PointerEvents,1); return true; }
    if(prefix(s,"cursor-")) {
        static const char* const names[]={
            "auto","default","pointer","text","move","not-allowed","wait",
            "help","crosshair","grab","grabbing","none","zoom-in","zoom-out","progress"
        };
        for(unsigned i=0;i<sizeof(names)/sizeof(names[0]);++i)
            if(eq(s+7,names[i])) { emit(Cursor,(int)i); return true; }
        return false;
    }
    if(eq(s,"select-none")) { emit(UserSelect,0); return true; }
    if(eq(s,"select-text")) { emit(UserSelect,1); return true; }
    if(eq(s,"select-all")) { emit(UserSelect,2); return true; }
    if(eq(s,"select-auto")) { emit(UserSelect,3); return true; }
    if(eq(s,"resize-none")) { emit(ResizeMode,0); return true; }
    if(eq(s,"resize-y")) { emit(ResizeMode,3); return true; }
    if(eq(s,"resize-x")) { emit(ResizeMode,2); return true; }
    if(eq(s,"resize")) { emit(ResizeMode,1); return true; }
    if(eq(s,"resize-both")) { emit(ResizeMode,1); return true; }
    if(eq(s,"scroll-smooth")) { emit(ScrollBehavior,1); return true; }
    if(eq(s,"scroll-auto")) { emit(ScrollBehavior,0); return true; }
    {
        bool sneg=false;
        const char* sp=s;
        if(*sp=='-') { sneg=true; sp++; }
        if(prefix(sp,"scroll-m")||prefix(sp,"scroll-p")) {
            bool margin=prefix(sp,"scroll-m");
            const char* p=sp+(margin?8:8);
            char side=0;
            if(*p && *p!='-') {
                if(strchr("xylrtb",*p)) { side=*p; p++; }
            }
            if(*p!='-') return false;
            ++p;
            int v=number(p,4);
            if(v<0 || (sneg && !margin)) return false;
            if(sneg) v=-v;
            int baseTop=margin?ScrollMarginTop:ScrollPaddingTop;
            (void)baseTop;
            if(!side||side=='x'||side=='l') emit(margin?ScrollMarginLeft:ScrollPaddingLeft,v);
            if(!side||side=='x'||side=='r') emit(margin?ScrollMarginRight:ScrollPaddingRight,v);
            if(!side||side=='y'||side=='t') emit(margin?ScrollMarginTop:ScrollPaddingTop,v);
            if(!side||side=='y'||side=='b') emit(margin?ScrollMarginBottom:ScrollPaddingBottom,v);
            return true;
        }
    }
    if(eq(s,"snap-none")) { emit(ScrollSnapType,0); return true; }
    if(eq(s,"snap-x")) { emit(ScrollSnapType,1); return true; }
    if(eq(s,"snap-y")) { emit(ScrollSnapType,2); return true; }
    if(eq(s,"snap-both")) { emit(ScrollSnapType,3); return true; }
    if(eq(s,"snap-mandatory")) { emit(ScrollSnapStrictness,1); return true; }
    if(eq(s,"snap-proximity")) { emit(ScrollSnapStrictness,0); return true; }
    if(eq(s,"snap-start")) { emit(ScrollSnapAlign,1); return true; }
    if(eq(s,"snap-end")) { emit(ScrollSnapAlign,2); return true; }
    if(eq(s,"snap-center")) { emit(ScrollSnapAlign,3); return true; }
    if(eq(s,"snap-align-none")) { emit(ScrollSnapAlign,0); return true; }
    if(eq(s,"snap-normal")) { emit(ScrollSnapStop,0); return true; }
    if(eq(s,"snap-always")) { emit(ScrollSnapStop,1); return true; }
    if(eq(s,"scrollbar-auto")) { emit(ScrollbarWidth,0); return true; }
    if(eq(s,"scrollbar-thin")) { emit(ScrollbarWidth,1); return true; }
    if(eq(s,"scrollbar-gutter-auto")) { emit(ScrollbarGutter,0); return true; }
    if(eq(s,"scrollbar-gutter-stable")) { emit(ScrollbarGutter,1); return true; }
    if(eq(s,"scrollbar-gutter-both-edges")) { emit(ScrollbarGutter,2); return true; }
    if(prefix(s,"scrollbar-thumb-")||prefix(s,"scrollbar-track-")) {
        bool thumb=prefix(s,"scrollbar-thumb-");
        const char* p=s+(thumb?16:16);
        op.field=thumb?ScrollbarColorThumb:ScrollbarColorTrack;
        if(!color((char*)p,op)) return false;
        sink(op);
        return true;
    }

    for(auto& t:tokens) if(eq(t.name,s)) { emit(t.field,t.value);return true; }
    if(prefix(s,"to-") && s[strlen(s)-1]=='%') {
        const char* p=s+3;
        int v=digits(p);
        if(!eq(p,"%") || v<=0 || v>100) return false;
        emit(Stop,v);
        return true;
    }
    if(prefix(s,"shadow-") || prefix(s,"inset-shadow-")) {
        bool inset=*s=='i';
        char* spec=s+(inset?13:7);
        if(inset) {
            for(auto& t:tokens) if(t.field==Shadow && eq(t.name,s+6)) {
                emit(Shadow,t.value);
                emit(Inset,1);
                return true;
            }
        }
        if(*spec!='[') {
            op.field=ShadowColor;
            if(!color(spec,op)) return false;
            sink(op);
            return true;
        }
        const char* p=spec+1;
        int metrics[4]={};
        int n=0;
        for(;n<4;n++) {
            bool neg=*p=='-';
            if(neg) p++;
            int v=digits(p);
            if(v<0 || v>512 || (neg && n==2)) return false;
            metrics[n]=neg?-v:v;
            if(prefix(p,"px")) p+=2;
            if(*p!='_') return false;
            ++p;
            if(*p=='#' || prefix(p,"rgba(")) break;
        }
        uint32_t c;
        if(n<2 || n>3 || !(*p=='#'?hex(p+1,c):rgba(p,c))) return false;
        emit(ShadowX,metrics[0]); emit(ShadowY,metrics[1]);
        emit(Spread,metrics[3]); emit(Inset,inset); emit(ShadowColor,c);
        emit(Shadow,metrics[2]?metrics[2]:1);
        return true;
    }
    if(prefix(s,"scale-[")) {
        const char* p=s+7;
        int integer=digits(p);
        if(integer<0 || integer>10) return false;
        int k=integer*100;
        if(*p=='.') {
            ++p;
            if(*p<'0'||*p>'9') return false;
            k+=10*(*p++-'0');
            if(*p>='0'&&*p<='9') k+=*p++-'0';
        }
        if(!eq(p,"]")) return false;
        emit(Scale,k);
        return true;
    }
    if(prefix(s,"grid-cols-")) {
        const char* p=s+10;
        int n=digits(p);
        if(*p||n<1||n>32) return false;
        emit(GridColsId,0);
        emit(Columns,n);
        return true;
    }
    if(prefix(s,"grid-rows-")) {
        const char* p=s+10;
        int n=digits(p);
        if(*p||n<1||n>32) return false;
        emit(GridRowsId,0);
        emit(GridRows,n);
        return true;
    }
    if(prefix(s,"col-span-") || prefix(s,"row-span-")) {
        bool col=prefix(s,"col-span-");
        const char* p=s+9;
        int v;
        if(eq(p,"full")) v=-2;
        else {
            v=digits(p);
            if(*p||v<1||v>32) return false;
        }
        emit(col?ColSpan:RowSpan,v);
        return true;
    }
    if(prefix(s,"col-start-") || prefix(s,"row-start-")) {
        bool col=prefix(s,"col-start-");
        const char* p=s+10;
        if(eq(p,"auto")) {
            emit(col?ColStart:RowStart,-1);
            return true;
        }
        int n=digits(p);
        if(*p||n<1||n>64) return false;
        emit(col?ColStart:RowStart,n);
        return true;
    }
    if(prefix(s,"size-")) {
        int n=length(s+5,4);
        if(n==LengthInvalid || n==-1) return false;
        emit(W,n); emit(H,n);
        return true;
    }
    if(prefix(s,"inset-x-") || prefix(s,"inset-y-")) {
        bool x=prefix(s,"inset-x-");
        int v=length(s+8,4);
        if(v==LengthInvalid) return false;
        if(v==-1) v=-32768;
        emit(x?Left:Top,v); emit(x?Right:Bottom,v);
        return true;
    }
    if(prefix(s,"inset-")) {
        int v=length(s+6,4);
        if(v==LengthInvalid) return false;
        if(v==-1) v=-32768;
        emit(Top,v); emit(Right,v); emit(Bottom,v); emit(Left,v);
        return true;
    }
    static const struct { const char* name; int field; bool offset; } lengths[]={
        {"min-w-",MinW,false},{"min-h-",MinH,false},{"max-w-",MaxW,false},{"max-h-",MaxH,false},
        {"basis-",FlexBasis,false},{"gap-x-",GapX,false},{"gap-y-",GapY,false},{"gap-",Gap,false},
        {"w-",W,false},{"h-",H,false},
        {"top-",Top,true},{"bottom-",Bottom,true},{"left-",Left,true},{"right-",Right,true}
    };
    static const Token numeric[]={
        {"rotate-",Rotate,1},{"scale-",Scale,1},{"translate-x-",TX,4},{"translate-y-",TY,4},
        {"skew-x-",SkewX,1},{"skew-y-",SkewY,1},
        {"leading-",Leading,4},
        {"border-",Border,1},{"text-",Size,1},{"rounded-",Radius,1},
        {"opacity-",Opacity,1},{"duration-",Duration,1},{"flex-",Flex,1},
        {"grow-",FlexGrow,1},{"shrink-",FlexShrink,1},{"order-",Order,1}
    };
    bool negative=*s=='-';
    if(negative) s++;
    for(auto& l:lengths) if(prefix(s,l.name)) {
        if(negative && !l.offset) return false;
        const char* rest=s+strlen(l.name);
        if(l.field==MaxW) {
            static const struct { const char* name; int value; } named[]={
                {"none",-1},{"min",Style::DimensionFit},{"max",Style::DimensionFit},{"fit",Style::DimensionFit},
                {"xs",320},{"sm",384},{"md",448},{"lg",512},{"xl",576},{"2xl",672},
                {"3xl",768},{"4xl",896},{"5xl",1024},{"6xl",1152},{"7xl",1280},{"prose",520},
                {"screen-sm",640},{"screen-md",768},{"screen-lg",1024},
                {"screen-xl",1280},{"screen-2xl",1536}
            };
            for(auto& m:named) if(eq(rest,m.name)) {
                emit(MaxW,m.value);
                return true;
            }
        }
        if(l.field==W || l.field==MinW || l.field==MaxW ||
                l.field==H || l.field==MinH || l.field==MaxH) {
            if(eq(rest,"screen")) {
                emit(l.field,(l.field==W||l.field==MinW||l.field==MaxW) ?
                        Style::DimensionViewportW : Style::DimensionViewportH);
                return true;
            }
            if(eq(rest,"fit")) {
                emit(l.field,Style::DimensionFit);
                return true;
            }
        }
        int v=length(rest,4);
        if(v==LengthInvalid) return false;
        if(negative) {
            if(v<0) return false;
            v=-v;
        }
        if(l.offset) {
            if(v==-1) v=-32768;
        }
        else if(l.field==Gap || l.field==GapX || l.field==GapY) {
            if(v==-1) return false;
        }
        emit(l.field,v);
        return true;
    }
    for(auto& n:numeric) if(prefix(s,n.name)) {
        bool negOk=n.field==TX||n.field==TY||n.field==Rotate||n.field==SkewX||n.field==SkewY;
        if(negative && !negOk) return false;
        int v=number(s+strlen(n.name),n.value);
        if(v<0) break;
        if((n.field==Scale&&v>1000)||(n.field==Opacity&&v>100)||(n.field==Size&&(v<1||v>128))) return false;
        emit(n.field,negative?-v:v);
        return true;
    }
    if(negative) return false;
    if(prefix(s,"bg-linear-to-")||prefix(s,"bg-gradient-to-")) {
        const char* d=s+(prefix(s,"bg-linear-to-")?13:15);
        static const char* const directions[]={"r","b","l","t","br","bl","tr","tl"};
        for(int i=0;i<8;i++) if(eq(d,directions[i])) {emit(Gradient,i); return true;}
        return false;
    }
    if(prefix(s,"from-")) {op.field=From;s+=5;}
    else if(prefix(s,"via-")) {op.field=Via;s+=4;}
    else if(prefix(s,"to-")) {op.field=To;s+=3;}
    else if(prefix(s,"bg-")) {op.field=Bg;s+=3;}
    else if(prefix(s,"text-")) {op.field=Fg;s+=5;}
    else if(prefix(s,"border-")) {op.field=Stroke;s+=7;}
    else return false;
    if(!color(s,op)) return false;
    sink(op);
    return true;
}

template<class Sink> bool parse(const char* s,Sink& sink) {
    bool ok=true;
    while(*s) {
        if((unsigned char)*s<=32) {s++; continue;}
        const char* start=s;
        while((unsigned char)*s>32) s++;
        char part[128];
        unsigned len=s-start;
        if(len>=sizeof part) {ok=false; continue;}
        memcpy(part,start,len);
        part[len]=0;
        if(!parseToken(part,sink)) ok=false;
    }
    return ok;
}

// Direct-mapped by content. Long lists bypass the cache; never retain caller strings.
struct Slot {
    char text[256];
    uint64_t state;
    unsigned screen;
    int containerWidth;
    StyleTheme theme;
    Style style;
};
Slot slots[64];
unsigned char busy;
}

static int styleScalePx(int value) {
    if(value == 0 || styleHidpiScale == 1.0f)
        return value;
    float scaled = value * styleHidpiScale;
    return (int)(scaled >= 0 ? scaled + 0.5f : scaled - 0.5f);
}

static void scaleStyleLengths(Style& s) {
    if(styleHidpiScale == 1.0f)
        return;
    auto opt = [](int& v) { if(v > 0) v = styleScalePx(v); };
    auto dim = [](int& v) { if(v >= 0) v = styleScalePx(v); };
    auto margin = [](int& v) {
        if(v == -1 || v == Style::MarginAuto)
            return;
        v = styleScalePx(v);
    };
    auto offset = [](int& v) {
        if(v == -32768)
            return;
        if(Style::isDimensionPercent(v) || v == Style::DimensionFull || v == -1)
            return;
        v = styleScalePx(v);
    };
    auto signedPx = [](int& v) {
        if(v == 0 || v == -1)
            return;
        v = styleScalePx(v);
    };
    auto radius = [](int& v) {
        if(v < 0 || v >= 30000)
            return;
        v = styleScalePx(v);
    };

    /* Sizing / spacing */
    dim(s.width); dim(s.height); dim(s.minWidth); dim(s.minHeight);
    dim(s.maxWidth); dim(s.maxHeight); dim(s.flexBasis);
    opt(s.paddingLeft); opt(s.paddingRight); opt(s.paddingTop); opt(s.paddingBottom);
    margin(s.marginLeft); margin(s.marginRight); margin(s.marginTop); margin(s.marginBottom);
    opt(s.gap); opt(s.gapX); opt(s.gapY);
    signedPx(s.spaceX); signedPx(s.spaceY);
    offset(s.top); offset(s.right); offset(s.bottom); offset(s.left);

    /* Typography */
    opt(s.fontSize);
    opt(s.lineHeight);
    opt(s.decorationThickness);
    opt(s.underlineOffset);

    /* Borders / outlines / rings */
    opt(s.borderWidth);
    opt(s.borderTopWidth); opt(s.borderRightWidth);
    opt(s.borderBottomWidth); opt(s.borderLeftWidth);
    radius(s.radius); radius(s.radiusTL); radius(s.radiusTR);
    radius(s.radiusBR); radius(s.radiusBL);
    opt(s.outlineWidth);
    signedPx(s.outlineOffset);
    opt(s.ringWidth);
    opt(s.ringOffsetWidth);
    opt(s.borderSpacingX); opt(s.borderSpacingY);

    /* Shadows */
    opt(s.shadow);
    signedPx(s.shadowX); signedPx(s.shadowY); signedPx(s.shadowSpread);
    signedPx(s.textShadowX); signedPx(s.textShadowY); opt(s.textShadowBlur);

    /* Transforms */
    if(!Style::isTranslatePercent(s.translateX))
        signedPx(s.translateX);
    if(!Style::isTranslatePercent(s.translateY))
        signedPx(s.translateY);
    signedPx(s.translateZ);
    opt(s.perspective);

    /* Grid auto tracks in px (kind 0) */
    if(s.autoRowsKind == 0) opt(s.autoRowsValue);
    if(s.autoColsKind == 0) opt(s.autoColsValue);

    /* Filters */
    opt(s.filterBlur);
    signedPx(s.filterDropX); signedPx(s.filterDropY); opt(s.filterDropBlur);
    opt(s.backdropBlur);

    /* Scroll spacing */
    margin(s.scrollMarginTop); margin(s.scrollMarginRight);
    margin(s.scrollMarginBottom); margin(s.scrollMarginLeft);
    opt(s.scrollPaddingTop); opt(s.scrollPaddingRight);
    opt(s.scrollPaddingBottom); opt(s.scrollPaddingLeft);
}

static void finalizeStyle(Style& s, const StyleTheme& theme) {
    scaleStyleLengths(s);
    if(!s.currentMask)
        return;
    uint32_t base = (s.hasColor && !(s.currentMask & Style::CurrentFg)) ? s.color : theme.primary;
    if(s.currentMask & Style::CurrentFg) s.color = base;
    if(s.currentMask & Style::CurrentBg) s.background = base;
    if(s.currentMask & Style::CurrentBorder) s.borderColor = base;
    if(s.currentMask & Style::CurrentShadow) s.shadowColor = base;
    if(s.currentMask & Style::CurrentBorderTop) s.borderTopColor = base;
    if(s.currentMask & Style::CurrentBorderRight) s.borderRightColor = base;
    if(s.currentMask & Style::CurrentBorderBottom) s.borderBottomColor = base;
    if(s.currentMask & Style::CurrentBorderLeft) s.borderLeftColor = base;
    if(s.currentMask & Style::CurrentOutline) s.outlineColor = base;
    if(s.currentMask & Style::CurrentRing) s.ringColor = base;
    if(s.currentMask & Style::CurrentRingOffset) s.ringOffsetColor = base;
    if(s.currentMask & Style::CurrentDecoration) s.textDecorationColor = base;
    s.currentMask = 0;
}

const char* Style::backgroundImagePath(int id) {
    if(id <= 0 || (unsigned)id > styleUrlCount)
        return NULL;
    return styleUrls[id - 1];
}

const char* Style::gridTemplateString(int id) {
    if(id <= 0 || (unsigned)id > styleUrlCount)
        return NULL;
    return styleUrls[id - 1];
}

Style::Frame Style::sample(unsigned ms,int width,int height) const {
    Frame f{rotate,scale,scaleX>=0?scaleX:scale,scaleY>=0?scaleY:scale,
            resolveTranslate(translateX,width),resolveTranslate(translateY,height),
            opacity<0?100:opacity,skewX,skewY};
    unsigned period=duration>0?(unsigned)duration:animation==Pulse?2000:1000;
    int t=(int)((ms%period)*1000ULL/period);
    switch(animation) {
    case Spin: f.rotate+=360*t/1000; break;
    case Pulse: {
        int q=t<=500?2*t:2*(1000-t);
        int eased=q*q/1000*(3000-2*q)/1000;
        f.opacity=f.opacity*(2000-eased)/2000;
        break;
    }
    case Ping: {
        int fade=t>=750?0:1000-t*1000/750;
        int k=fade*fade/1000;
        f.scale=f.scale*(2000-k)/1000;
        f.scaleX=f.scaleX*(2000-k)/1000;
        f.scaleY=f.scaleY*(2000-k)/1000;
        f.opacity=f.opacity*k/1000;
        break;
    }
    case Bounce: {
        int q=t<=500?2*t:2*(1000-t);
        f.translateY-=(int)((int64_t)height*(1000000-q*q)/4000000);
        break;
    }
    }
    return f;
}
uint32_t Style::mix(uint32_t a,uint32_t b,unsigned elapsed,unsigned duration) {
    if(!duration || elapsed>=duration) return b;
    uint32_t result=0;
    unsigned t=(uint64_t)elapsed*65536/duration;
    for(int shift=0;shift<=24;shift+=8) {
        unsigned v=((a>>shift)&255)*(65536-t)+((b>>shift)&255)*t;
        result|=((v+32768)>>16)<<shift;
    }
    return result;
}

// Interpolate in premultiplied alpha so transparent stops do not darken the hue.
uint32_t Style::gradientColor(int x,int y,int w,int h) const {
    if(!hasGradient() || w<1 || h<1) return hasBackground?background:0;
    auto fraction=[](int pos,int size) -> unsigned {
        if(pos<=0 || size==1) return 0;
        if(pos>=size-1) return 256;
        return (uint64_t)pos*256/(size-1);
    };
    unsigned t;
    if(gradient==Radial || gradient==Conic) {
        // Center the field on the box. Conic starts at twelve o'clock, clockwise.
        double dx=2.0*x-(w-1), dy=2.0*y-(h-1);
        if(gradient==Radial) {
            auto root=[](double v) {
#if defined(__aarch64__)
                double r;
                __asm__("fsqrt %d0, %d1" : "=w"(r) : "w"(v));
                return r;
#else
                return __builtin_sqrt(v);
#endif
            };
            double d=(w-1.0)*(w-1.0)+(h-1.0)*(h-1.0);
            double r=dx*dx+dy*dy;
            t=d==0?0:r>=d?256:(unsigned)(root(r/d)*256+0.5);
        } else {
            // atan approximation with <0.3 degree error, no libm dependency.
            double u=dx<0?-dx:dx, v=dy<0?-dy:dy;
            double ratio=u>v?v/u:v?u/v:0;
            double theta=ratio*(32.0+11.12*(1-ratio));
            if(u>v) theta=64-theta;
            if(dy>0) theta=128-theta;
            if(dx<0) theta=256-theta;
            t=(unsigned)(theta+0.5);
        }
    } else if(gradient==Right || gradient==Left) {
        t=fraction(x,w);
        if(gradient==Left) t=256-t;
    } else if(gradient==Down || gradient==Up) {
        t=fraction(y,h);
        if(gradient==Up) t=256-t;
    } else {
        unsigned u=fraction(x,w), v=fraction(y,h);
        if(gradient==DownLeft || gradient==UpLeft) u=256-u;
        if(gradient==UpLeft || gradient==UpRight) v=256-v;
        t=w==1?v:h==1?u:(u+v)/2;
    }
    if(stop>0 && stop<100) {
        t=t*100/stop;
        if(t>256) t=256;
    }
    uint32_t a=from, b=to;
    if(hasVia) {
        if(t<128) { b=via; t*=2; }
        else { a=via; t=(t-128)*2; }
    }
    if(t==0) return a;
    if(t==256) return b;
    unsigned wa=(a>>24)*(256-t), wb=(b>>24)*t, sum=wa+wb;
    if(!sum) return 0;
    if((a>>24)==(b>>24)) {wa=256-t; wb=t; sum=256;}
    uint32_t value=((((a>>24)*(256-t)+(b>>24)*t)+128)>>8)<<24;
    for(int shift=0;shift<=16;shift+=8) {
        unsigned mix=((a>>shift)&255)*wa+((b>>shift)&255)*wb;
        value|=((mix+sum/2)/sum)<<shift;
    }
    return value;
}

void Style::clearCache() {
    if(__atomic_test_and_set(&busy,__ATOMIC_ACQUIRE)) return;
    for(auto& s:slots) s.text[0]=0;
    __atomic_clear(&busy,__ATOMIC_RELEASE);
}

void Style::setHidpiScale(float scale) {
    if(!(scale >= 1.0f))
        scale = 1.0f;
    if(scale > 4.0f)
        scale = 4.0f;
    if(scale == styleHidpiScale)
        return;
    styleHidpiScale = scale;
    clearCache();
}

float Style::hidpiScale() {
    return styleHidpiScale;
}

static int clampChannel(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

static float filterSine(float deg) {
    float d=deg;
    while(d<0) d+=360;
    while(d>=360) d-=360;
    bool neg=d>180;
    if(neg) d-=180;
    float t=d*(180-d);
    float v=4*t/(40500-t);
    return neg?-v:v;
}

static uint32_t filterMatrix(uint32_t c, const float m[9]) {
    float r=(c>>16)&0xff, g=(c>>8)&0xff, b=c&0xff;
    int nr=clampChannel((int)(m[0]*r+m[1]*g+m[2]*b+.5f));
    int ng=clampChannel((int)(m[3]*r+m[4]*g+m[5]*b+.5f));
    int nb=clampChannel((int)(m[6]*r+m[7]*g+m[8]*b+.5f));
    return (c&0xff000000u)|((uint32_t)nr<<16)|((uint32_t)ng<<8)|(uint32_t)nb;
}

uint32_t Style::applyFilterColor(uint32_t c, bool backdrop) const {
    if((c>>24)==0) return c;
    if(backdrop ? !hasBackdropFilter() : !hasFilter()) return c;
    int gray=backdrop?backdropGrayscale:filterGrayscale;
    int sepia=backdrop?backdropSepia:filterSepia;
    int hue=backdrop?backdropHueRotate:filterHueRotate;
    int inv=backdrop?backdropInvert:filterInvert;
    int sat=backdrop?backdropSaturate:filterSaturate;
    int con=backdrop?backdropContrast:filterContrast;
    int bri=backdrop?backdropBrightness:filterBrightness;
    if(gray>0) {
        float a=gray/100.0f;
        float m[9]={
            0.2126f+0.7874f*(1-a),0.7152f-0.7152f*(1-a),0.0722f-0.0722f*(1-a),
            0.2126f-0.2126f*(1-a),0.7152f+0.2848f*(1-a),0.0722f-0.0722f*(1-a),
            0.2126f-0.2126f*(1-a),0.7152f-0.7152f*(1-a),0.0722f+0.9278f*(1-a)};
        c=filterMatrix(c,m);
    }
    if(sepia>0) {
        float a=sepia/100.0f;
        float m[9]={
            0.393f+0.607f*(1-a),0.769f-0.769f*(1-a),0.189f-0.189f*(1-a),
            0.349f-0.349f*(1-a),0.686f+0.314f*(1-a),0.168f-0.168f*(1-a),
            0.272f-0.272f*(1-a),0.534f-0.534f*(1-a),0.131f+0.869f*(1-a)};
        c=filterMatrix(c,m);
    }
    if(hue!=0) {
        float co=filterSine(90+hue);
        float si=filterSine(hue);
        float m[9]={
            0.213f+co*0.787f-si*0.213f,0.715f-co*0.715f-si*0.715f,0.072f-co*0.072f+si*0.928f,
            0.213f-co*0.213f+si*0.143f,0.715f+co*0.285f+si*0.140f,0.072f-co*0.072f-si*0.283f,
            0.213f-co*0.213f-si*0.787f,0.715f-co*0.715f+si*0.715f,0.072f+co*0.928f+si*0.072f};
        c=filterMatrix(c,m);
    }
    if(inv>0) {
        float a=inv/100.0f;
        int r=(c>>16)&0xff,g=(c>>8)&0xff,b=c&0xff;
        r=clampChannel((int)(r+(255-2*r)*a+.5f));
        g=clampChannel((int)(g+(255-2*g)*a+.5f));
        b=clampChannel((int)(b+(255-2*b)*a+.5f));
        c=(c&0xff000000u)|((uint32_t)r<<16)|((uint32_t)g<<8)|(uint32_t)b;
    }
    if(sat!=100) {
        float s=sat/100.0f;
        float m[9]={
            0.213f+0.787f*s,0.715f-0.715f*s,0.072f-0.072f*s,
            0.213f-0.213f*s,0.715f+0.285f*s,0.072f-0.072f*s,
            0.213f-0.213f*s,0.715f-0.715f*s,0.072f+0.928f*s};
        c=filterMatrix(c,m);
    }
    if(con!=100) {
        float a=con/100.0f;
        int r=(c>>16)&0xff,g=(c>>8)&0xff,b=c&0xff;
        r=clampChannel((int)((r-127.5f)*a+127.5f+.5f));
        g=clampChannel((int)((g-127.5f)*a+127.5f+.5f));
        b=clampChannel((int)((b-127.5f)*a+127.5f+.5f));
        c=(c&0xff000000u)|((uint32_t)r<<16)|((uint32_t)g<<8)|(uint32_t)b;
    }
    if(bri!=100) {
        float a=bri/100.0f;
        int r=(c>>16)&0xff,g=(c>>8)&0xff,b=c&0xff;
        r=clampChannel((int)(r*a+.5f));
        g=clampChannel((int)(g*a+.5f));
        b=clampChannel((int)(b*a+.5f));
        c=(c&0xff000000u)|((uint32_t)r<<16)|((uint32_t)g<<8)|(uint32_t)b;
    }
    return c;
}

bool Style::hasFilter() const {
    return filterBlur>0||filterBrightness!=100||filterContrast!=100||filterGrayscale>0||
        filterHueRotate!=0||filterInvert>0||filterSaturate!=100||filterSepia>0||filterDropEnabled>0;
}
bool Style::hasBackdropFilter() const {
    return backdropBlur>0||backdropBrightness!=100||backdropContrast!=100||backdropGrayscale>0||
        backdropHueRotate!=0||backdropInvert>0||backdropSaturate!=100||backdropSepia>0;
}

static int blendSeparable(int d,int s,int mode) {
    switch(mode) {
    case Style::BlendMultiply: return d*s/255;
    case Style::BlendScreen: return 255-(255-d)*(255-s)/255;
    case Style::BlendOverlay: return d<128?2*d*s/255:255-2*(255-d)*(255-s)/255;
    case Style::BlendDarken: return d<s?d:s;
    case Style::BlendLighten: return d>s?d:s;
    case Style::BlendColorDodge: return s>=255?255:clampChannel(d*255/(255-s));
    case Style::BlendColorBurn: return s<=0?0:255-clampChannel((255-d)*255/s);
    case Style::BlendHardLight: return s<128?2*d*s/255:255-2*(255-d)*(255-s)/255;
    case Style::BlendSoftLight: {
        float db=d/255.0f, sb=s/255.0f;
        float r=sb<=.5f?db-(1-2*sb)*db*(1-db):db+(2*sb-1)*db*(1-db);
        return clampChannel((int)(r*255+.5f));
    }
    case Style::BlendDifference: return d>s?d-s:s-d;
    case Style::BlendExclusion: return d+s-2*d*s/255;
    default: return s;
    }
}

static void rgbToHsl(int r,int g,int b,float& h,float& s,float& l) {
    float rf=r/255.0f,gf=g/255.0f,bf=b/255.0f;
    float mx=rf>gf?rf:gf; if(bf>mx) mx=bf;
    float mn=rf<gf?rf:gf; if(bf<mn) mn=bf;
    l=(mx+mn)*.5f;
    if(mx==mn) { h=0; s=0; return; }
    float d=mx-mn;
    s=l>.5f?d/(2-mx-mn):d/(mx+mn);
    if(mx==rf) h=(gf-bf)/d+(gf<bf?6:0);
    else if(mx==gf) h=(bf-rf)/d+2;
    else h=(rf-gf)/d+4;
    h/=6.0f;
}
static float hue2rgb(float p,float q,float t) {
    if(t<0) t+=1;
    if(t>1) t-=1;
    if(t<1.0f/6) return p+(q-p)*6*t;
    if(t<.5f) return q;
    if(t<2.0f/3) return p+(q-p)*(2.0f/3-t)*6;
    return p;
}
static void hslToRgb(float h,float s,float l,int& r,int& g,int& b) {
    if(s==0) { r=g=b=clampChannel((int)(l*255+.5f)); return; }
    float q=l<.5f?l*(1+s):l+s-l*s;
    float p=2*l-q;
    r=clampChannel((int)(hue2rgb(p,q,h+1.0f/3)*255+.5f));
    g=clampChannel((int)(hue2rgb(p,q,h)*255+.5f));
    b=clampChannel((int)(hue2rgb(p,q,h-1.0f/3)*255+.5f));
}

uint32_t Style::blendPixels(uint32_t dst,uint32_t src,int mode) {
    unsigned sa=(src>>24)&0xff, da=(dst>>24)&0xff;
    if(sa==0) return dst;
    if(mode<0||mode>Style::BlendLuminosity) mode=Style::BlendNormal;
    if(mode==Style::BlendNormal) {
        unsigned oa=sa+da*(255-sa)/255;
        if(oa==0) return 0;
        unsigned r=(((src>>16)&0xff)*sa+((dst>>16)&0xff)*da*(255-sa)/255)/oa;
        unsigned g=(((src>>8)&0xff)*sa+((dst>>8)&0xff)*da*(255-sa)/255)/oa;
        unsigned b=((src&0xff)*sa+(dst&0xff)*da*(255-sa)/255)/oa;
        return (oa<<24)|(r<<16)|(g<<8)|b;
    }
    int sr=(src>>16)&0xff,sg=(src>>8)&0xff,sb=src&0xff;
    int dr=(dst>>16)&0xff,dg=(dst>>8)&0xff,db=dst&0xff;
    int br,bb,bg;
    if(mode<=Style::BlendExclusion) {
        br=blendSeparable(dr,sr,mode);
        bg=blendSeparable(dg,sg,mode);
        bb=blendSeparable(db,sb,mode);
    } else {
        float dh,ds,dl,sh,ss,sl;
        rgbToHsl(dr,dg,db,dh,ds,dl);
        rgbToHsl(sr,sg,sb,sh,ss,sl);
        float h=dh,s=ds,l=dl;
        if(mode==Style::BlendHue) { h=sh; s=ds; l=dl; }
        else if(mode==Style::BlendSaturation) { h=dh; s=ss; l=dl; }
        else if(mode==Style::BlendColor) { h=sh; s=ss; l=dl; }
        else { h=dh; s=ds; l=sl; }
        hslToRgb(h,s,l,br,bg,bb);
    }
    float as=sa/255.0f, ab=da/255.0f;
    float oa=as+ab*(1-as);
    if(oa<=0) return 0;
    int cr=(int)(((1-ab)*sr+ab*br)*as+(1-as)*ab*dr); if(oa>0) cr=(int)(cr/oa+.5f);
    int cg=(int)(((1-ab)*sg+ab*bg)*as+(1-as)*ab*dg); if(oa>0) cg=(int)(cg/oa+.5f);
    int cb=(int)(((1-ab)*sb+ab*bb)*as+(1-as)*ab*db); if(oa>0) cb=(int)(cb/oa+.5f);
    return ((uint32_t)(oa*255+.5f)<<24)|((uint32_t)clampChannel(cr)<<16)|
        ((uint32_t)clampChannel(cg)<<8)|(uint32_t)clampChannel(cb);
}

Style Style::resolve(const char* classes,uint64_t state,int viewport,const StyleTheme* theme,int containerWidth) {
    unsigned screen=bucket(viewport);
    StyleTheme t=theme?*theme:StyleTheme::defaults(state&Dark);
    if(!classes || !*classes) {
        Style result=Builder(state,viewport,t,containerWidth).result;
        scaleStyleLengths(result);
        return result;
    }
    unsigned hash=2166136261u, len=0;
    while(len<sizeof slots[0].text && classes[len])
        hash=(hash^(unsigned char)classes[len++])*16777619u;
    hash=(hash^(unsigned)containerWidth*2654435761u);
    Slot& slot=slots[(hash+(unsigned)(state*13)+screen+(unsigned)containerWidth)%64];
    bool cache=len<sizeof slot.text;
    if(cache && !__atomic_test_and_set(&busy,__ATOMIC_ACQUIRE)) {
        if(slot.state==state && slot.screen==screen && slot.containerWidth==containerWidth &&
           !memcmp(&slot.theme,&t,sizeof t) && eq(slot.text,classes)) {
            Style value=slot.style;
            __atomic_clear(&busy,__ATOMIC_RELEASE);
            return value;
        }
        __atomic_clear(&busy,__ATOMIC_RELEASE);
    }
    Builder b(state,viewport,t,containerWidth);
    parse(classes,b);
    finalizeStyle(b.result,t);
    if(cache && !__atomic_test_and_set(&busy,__ATOMIC_ACQUIRE)) {
        memcpy(slot.text,classes,len+1);
        slot.state=state;
        slot.screen=screen;
        slot.containerWidth=containerWidth;
        slot.theme=t;
        slot.style=b.result;
        __atomic_clear(&busy,__ATOMIC_RELEASE);
    }
    return b.result;
}

Style Style::resolve(const StyleProgram& program,uint64_t state,int viewport,const StyleTheme* theme,int containerWidth) {
    StyleTheme t=theme?*theme:StyleTheme::defaults(state&Dark);
    Builder b(state,viewport,t,containerWidth);
    if(program.ops) for(unsigned i=0;i<program.count;i++) b(program.ops[i]);
    finalizeStyle(b.result,t);
    return b.result;
}

#ifdef EWOK_STYLE_COMPILER
bool compileStyle(const char* classes,void (*emit)(StyleOp)) {
    return parse(classes,emit);
}
#endif
}
