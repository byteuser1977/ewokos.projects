#ifndef WIN98WM_H
#define WIN98WM_H

#include <stdio.h>
#include <x++/XWM.h>
#include <font/font.h>

using namespace Ewok;

/*Win98WM replicates the Microsoft Windows 98 window decoration: a raised
  silver (#c0c0c0) 3D bevel frame with square corners, a horizontal-gradient
  caption bar (navy #000080 -> #1084d0 when focused, gray #808080 -> #b5b5b5
  when not) carrying a left-aligned title and a small application glyph, and
  three caption buttons at the top-right (minimize, maximize/restore, close)
  drawn as silver beveled squares with black glyphs.

  The frame ring and the caption buttons derive their highlight/shadow from
  graph_get_3d_color() on the SAME silver face the x server theme uses for
  its widget background, and the buttons are stroked with graph_box_3d()
  exactly like Widget/Button.cc. The window chrome and the client widgets
  therefore share one identical bevel rendering - the whole desktop reads as
  a single coherent Win98 surface. No rounded corners, no drop shadow. Frame
  width and title height follow the theme so setup's sliders can retune
  them.*/
class Win98WM : public XWM {
protected:
	void getColor(uint32_t *fg, uint32_t* bg, bool top);
	void getClose(xinfo_t* info, grect_t* r);
	void getMin(xinfo_t* info, grect_t* r);
	void getMax(xinfo_t* info, grect_t* r);
	void getResize(xinfo_t* info, grect_t* r);
	void updateTheme(bool loadFromX);
	graph_t* genDesktopPattern(void);

	void drawDragFrame(graph_t* g, grect_t* r);
	void drawResize(graph_t* g, xinfo_t* info, grect_t* r, bool top);
	void drawMax(graph_t* g, xinfo_t* info, grect_t* r, bool top);
	void drawMin(graph_t* g, xinfo_t* info, grect_t* r, bool top);
	void drawClose(graph_t* g, xinfo_t* info, grect_t* r, bool top);
	void drawFrame(graph_t* desktop_g, graph_t* frame_g, graph_t* ws_g, xinfo_t* info, grect_t* r, bool top);
	void drawTitle(graph_t* desktop_g, graph_t* g, xinfo_t* info, grect_t* r, bool top);
public:
	Win98WM(void);
	~Win98WM(void);
};

#endif