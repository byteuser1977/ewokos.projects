/*
 * tetris - EWUI Kit demo (Neon Edition).
 *
 * The game field and piece previews are custom EWUI canvases painted with
 * libgraph and libewuikit's FontDraw helpers; the surrounding HUD is built
 * with EWUI element builders and Tailwind CSS utility classes.
 *
 * Controls:
 *   Left / Right  move
 *   Down          soft drop (+1 point per cell)
 *   Up / X        rotate clockwise
 *   Z             rotate counter-clockwise
 *   Space         hard drop (+2 points per cell)
 *   C             hold / swap
 *   P             pause / resume
 *   R             restart
 */

#include <ewui/Ewui.h>
#include <ewui/Kit.h>
#include <ewui/WidgetWin.h>
#include <ewui/WidgetX.h>
#include <x++/X.h>
#include <ewoksys/keydef.h>
#include <ewoksys/kernel_tic.h>
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <algorithm>
#include "../gameCommon.h"

using namespace Ewok;

namespace {

const int kCols = 10;
const int kRows = 20;
const int kTypes = 7;
const int kNext = 3;

const uint64_t kLockDelayMs = 500;
const int kMaxLockResets = 15;

/* ARGB colors: I, O, T, S, Z, J, L (Tailwind cyan/yellow/purple/emerald/rose/blue/orange) */
const uint32_t kColors[kTypes] = {
	0xff22d3ee, /* I cyan-400    */
	0xfffacc15, /* O yellow-400  */
	0xffa855f7, /* T purple-500  */
	0xff34d399, /* S emerald-400 */
	0xfffb7185, /* Z rose-400    */
	0xff60a5fa, /* J blue-400    */
	0xfffb923c  /* L orange-400  */
};

/* 4x4 spawn masks, bit (y*4+x) set means the cell is filled. */
const uint16_t kBaseMasks[kTypes] = {
	0x00f0, /* I */
	0x0066, /* O */
	0x0072, /* T */
	0x0036, /* S */
	0x0063, /* Z */
	0x0071, /* J */
	0x0074  /* L */
};

/* wall-kick candidates, tried in order */
const int kKicks[6][2] = {
	{0, 0}, {-1, 0}, {1, 0}, {-2, 0}, {2, 0}, {0, -1}
};

uint16_t rotateMask(uint16_t m) {
	uint16_t r = 0;
	for(int y = 0; y < 4; y++) {
		for(int x = 0; x < 4; x++) {
			if(m & (1u << (y * 4 + x)))
				r |= (1u << (x * 4 + (3 - y)));
		}
	}
	return r;
}

/* Glossy rounded neon block used on the board and in the previews. */
void drawBlock(graph_t* g, int x, int y, int s, uint32_t color, bool active = false, int scale = 1) {
	if(s < 4)
		return;
	int gap = s >= 16 ? 1 : 0;
	int bx = x + gap;
	int by = y + gap;
	int bs = s - gap * 2;
	int r = std::max(2, bs / 5);
	/* soft drop shadow */
	gameui::fillRound(g, bx + 1, by + 2, bs - 1, bs - 1, r, 0xff020617);
	/* glossy vertical gradient */
	uint32_t top = gameui::lerpColor(color, 0xffffffff, active ? 0.44 : 0.30);
	uint32_t bottom = gameui::lerpColor(color, 0xff000000, active ? 0.16 : 0.30);
	gameui::gradientRoundV(g, bx, by, bs, bs, r, top, bottom);
	/* top highlight strip */
	int margin = std::max(2, bs / 8);
	int stripH = std::max(2, bs / 5);
	if(bs > margin * 2 + 2)
		gameui::fillRound(g, bx + margin, by + std::max(2, bs / 10),
				bs - margin * 2, stripH, std::max(1, stripH / 2),
				gameui::lerpColor(color, 0xffffffff, 0.62));
	/* bright glint */
	if(bs >= 16) {
		int dot = std::max(2, bs / 7);
		gameui::fillRound(g, bx + std::max(3, bs / 5), by + stripH + bs / 6,
				dot, dot, std::max(1, dot / 2), 0xffffffff);
	}
	/* crisp outline */
	gameui::strokeRound(g, bx, by, bs, bs, r, 1,
			gameui::lerpColor(color, 0xff000000, 0.38));
	if(active)
		gameui::strokeRound(g, bx - 1, by - 1, bs + 2, bs + 2, r + 1, 1,
				gameui::lerpColor(color, 0xff020617, 0.32));
	(void)scale;
}

void drawGhostBlock(graph_t* g, int x, int y, int s, uint32_t color) {
	if(s < 4)
		return;
	int gap = s >= 16 ? 1 : 0;
	int bx = x + gap;
	int by = y + gap;
	int bs = s - gap * 2;
	int r = std::max(2, bs / 5);
	gameui::fillRound(g, bx, by, bs, bs, r,
			gameui::lerpColor(color, 0xff020617, 0.82));
	gameui::strokeRound(g, bx, by, bs, bs, r, 1,
			gameui::lerpColor(color, 0xff020617, 0.46));
}

/* Miniature piece renderer used by the HOLD / NEXT cards. */
class PiecePreview: public Widget {
	int type_;
protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) override {
		if(hasStyle())
			paintStyle(g, theme, r, false);
		else
			gameui::fillRound(g, r.x, r.y, r.w, r.h, 8, 0xff0f172a);
		if(type_ < 0 || type_ >= kTypes)
			return;
		uint16_t m = kBaseMasks[type_];
		int minx = 4, maxx = -1, miny = 4, maxy = -1;
		for(int cy = 0; cy < 4; cy++) {
			for(int cx = 0; cx < 4; cx++) {
				if(!(m & (1u << (cy * 4 + cx))))
					continue;
				if(cx < minx) minx = cx;
				if(cx > maxx) maxx = cx;
				if(cy < miny) miny = cy;
				if(cy > maxy) maxy = cy;
			}
		}
		if(maxx < minx || maxy < miny)
			return;
		int cellsW = maxx - minx + 1;
		int cellsH = maxy - miny + 1;
		int pad = 7;
		int availW = r.w - pad * 2;
		int availH = r.h - pad * 2;
		if(availW < 8 || availH < 8)
			return;
		int s = std::min(availW / cellsW, availH / cellsH);
		if(s > 16) s = 16;
		if(s < 4) return;
		int ox = r.x + (r.w - cellsW * s) / 2;
		int oy = r.y + (r.h - cellsH * s) / 2;
		for(int cy = 0; cy < 4; cy++) {
			for(int cx = 0; cx < 4; cx++) {
				if(!(m & (1u << (cy * 4 + cx))))
					continue;
				drawBlock(g, ox + (cx - minx) * s, oy + (cy - miny) * s,
						s, kColors[type_], false);
			}
		}
	}
public:
	PiecePreview(): type_(-1) { }
	void setType(int t) {
		if(type_ == t)
			return;
		type_ = t;
		update();
	}
	int type() const { return type_; }
};

class TetrisGameWidget: public Widget {
	uint8_t board_[kRows][kCols];
	uint16_t masks_[kTypes][4];

	int curType_;
	int curRot_;
	int px_;
	int py_;

	int nextQ_[kNext];
	int holdType_;
	bool holdUsed_;

	int score_;
	int lines_;
	int level_;

	bool paused_;
	bool gameOver_;
	bool grounded_;

	uint64_t lastGravity_;
	uint64_t lockStart_;
	int lockResets_;

	int bag_[kTypes];
	int bagIdx_;

public:
	std::function<void()> onSync;

private:
	void notify() {
		if(onSync)
			onSync();
		update();
	}

	/* ---------------- randomizer ---------------- */

	void refillBag() {
		for(int i = 0; i < kTypes; i++)
			bag_[i] = i;
		for(int i = kTypes - 1; i > 0; i--) {
			int j = rand() % (i + 1);
			int t = bag_[i];
			bag_[i] = bag_[j];
			bag_[j] = t;
		}
		bagIdx_ = 0;
	}

	int bagNext() {
		if(bagIdx_ >= kTypes)
			refillBag();
		return bag_[bagIdx_++];
	}

	int takeNext() {
		int t = nextQ_[0];
		for(int i = 1; i < kNext; i++)
			nextQ_[i - 1] = nextQ_[i];
		nextQ_[kNext - 1] = bagNext();
		return t;
	}

	/* ---------------- board / piece ---------------- */

	bool collides(int type, int rot, int x, int y) const {
		uint16_t m = masks_[type][rot];
		for(int cy = 0; cy < 4; cy++) {
			for(int cx = 0; cx < 4; cx++) {
				if(!(m & (1u << (cy * 4 + cx))))
					continue;
				int bx = x + cx;
				int by = y + cy;
				if(bx < 0 || bx >= kCols || by >= kRows)
					return true;
				if(by >= 0 && board_[by][bx])
					return true;
			}
		}
		return false;
	}

	void refreshGround(bool moved) {
		bool onGround = collides(curType_, curRot_, px_, py_ + 1);
		if(!onGround) {
			grounded_ = false;
			return;
		}

		if(!grounded_) {
			grounded_ = true;
			lockStart_ = kernel_tic_ms(0);
			lockResets_ = 0;
		}
		else if(moved && lockResets_ < kMaxLockResets) {
			lockStart_ = kernel_tic_ms(0);
			lockResets_++;
		}
	}

	void spawn(int type) {
		curType_ = type;
		curRot_ = 0;
		px_ = 3;
		py_ = 0;
		grounded_ = false;
		lockResets_ = 0;
		lastGravity_ = kernel_tic_ms(0);

		if(collides(curType_, curRot_, px_, py_))
			gameOver_ = true;
	}

	bool tryMove(int dx, int dy, bool award) {
		if(gameOver_ || paused_)
			return false;
		if(collides(curType_, curRot_, px_ + dx, py_ + dy))
			return false;

		px_ += dx;
		py_ += dy;
		if(award && dy > 0)
			score_++;

		refreshGround(true);
		notify();
		return true;
	}

	bool tryRotate(int dir) {
		if(gameOver_ || paused_)
			return false;

		int nr = (curRot_ + dir + 4) % 4;
		for(int i = 0; i < 6; i++) {
			int nx = px_ + kKicks[i][0];
			int ny = py_ + kKicks[i][1];
			if(!collides(curType_, nr, nx, ny)) {
				curRot_ = nr;
				px_ = nx;
				py_ = ny;
				refreshGround(true);
				notify();
				return true;
			}
		}
		return false;
	}

	int clearLines() {
		int cleared = 0;
		int y = kRows - 1;
		while(y >= 0) {
			bool full = true;
			for(int x = 0; x < kCols; x++) {
				if(board_[y][x] == 0) {
					full = false;
					break;
				}
			}

			if(!full) {
				y--;
				continue;
			}

			for(int yy = y; yy > 0; yy--)
				memcpy(board_[yy], board_[yy - 1], kCols);
			memset(board_[0], 0, kCols);
			cleared++;
		}
		return cleared;
	}

	void lockPiece() {
		uint16_t m = masks_[curType_][curRot_];
		bool topOut = false;

		for(int cy = 0; cy < 4; cy++) {
			for(int cx = 0; cx < 4; cx++) {
				if(!(m & (1u << (cy * 4 + cx))))
					continue;
				int bx = px_ + cx;
				int by = py_ + cy;
				if(by < 0) {
					topOut = true;
					continue;
				}
				if(bx >= 0 && bx < kCols && by < kRows)
					board_[by][bx] = (uint8_t)(curType_ + 1);
			}
		}

		int cleared = clearLines();
		if(cleared > 0) {
			static const int scoreTable[5] = {0, 100, 300, 500, 800};
			score_ += scoreTable[cleared] * level_;
			lines_ += cleared;
			level_ = lines_ / 10 + 1;
		}

		if(topOut) {
			gameOver_ = true;
			return;
		}

		holdUsed_ = false;
		spawn(takeNext());
		if(!gameOver_)
			refreshGround(false);
	}

	void softDrop() {
		if(tryMove(0, 1, true))
			return;
		refreshGround(false);
	}

	void hardDrop() {
		if(gameOver_ || paused_)
			return;

		int dropped = 0;
		while(!collides(curType_, curRot_, px_, py_ + 1)) {
			py_++;
			dropped++;
		}
		score_ += dropped * 2;
		lockPiece();
		notify();
	}

	void doHold() {
		if(gameOver_ || paused_ || holdUsed_)
			return;

		int t = holdType_;
		holdType_ = curType_;
		holdUsed_ = true;

		if(t < 0)
			spawn(takeNext());
		else
			spawn(t);
		notify();
	}

	int gravityMs() const {
		static const int table[] = {
			800, 720, 630, 550, 470, 380, 300, 220,
			160, 120, 100, 85, 70, 60, 50
		};
		int n = (int)(sizeof(table) / sizeof(table[0]));
		int lv = level_ < 1 ? 1 : level_;
		return lv <= n ? table[lv - 1] : 50;
	}

	/* ---------------- drawing ---------------- */

	void drawOverlay(graph_t* g, int x, int y, int w, int h) {
		/* cover the playfield */
		gameui::fillRound(g, x, y, w, h, 10, 0xff020617);

		int cw = std::min(w - 20, 236);
		if(cw < 130)
			cw = w - 4;
		int ch = 152;
		int cx = x + (w - cw) / 2;
		int cy = y + (h - ch) / 2;
		uint32_t accent = gameOver_ ? 0xfffb7185 : 0xff22d3ee;

		gameui::shadowRound(g, cx, cy, cw, ch, 18, 0xff000000, 5);
		gameui::gradientRoundV(g, cx, cy, cw, ch, 18,
				0xff1e293b, 0xff0f172a);
		gameui::strokeRound(g, cx, cy, cw, ch, 18, 2, accent);
		gameui::fillRound(g, cx + 22, cy + 18, cw - 44, 4, 2, accent);

		grect_t titleR = {cx, cy + 32, cw, 40};
		gameui::textIn(g, gameOver_ ? "GAME OVER" : "PAUSED", titleR, 1,
				25, accent, true);

		char buf[48];
		if(gameOver_) {
			snprintf(buf, sizeof(buf), "Score  %d", score_);
			grect_t scoreR = {cx, cy + 82, cw, 24};
			gameui::textIn(g, buf, scoreR, 1, 16, 0xffe2e8f0, true);
			grect_t hintR = {cx, cy + 112, cw, 18};
			gameui::textIn(g, "Press R or Enter to restart", hintR, 1,
					12, 0xff94a3b8);
		}
		else {
			grect_t lvlR = {cx, cy + 82, cw, 24};
			snprintf(buf, sizeof(buf), "Level %d", level_);
			gameui::textIn(g, buf, lvlR, 1, 15, 0xffcbd5e1, true);
			grect_t hintR = {cx, cy + 112, cw, 18};
			gameui::textIn(g, "Press P to resume", hintR, 1, 12, 0xff94a3b8);
		}
	}

	void drawBoard(graph_t* g, int x, int y, int cell) {
		int bw = cell * kCols;
		int bh = cell * kRows;

		/* outer neon frame */
		gameui::gradientRoundV(g, x - 7, y - 7, bw + 14, bh + 14, 18,
				0xff1e293b, 0xff0f172a);
		gameui::strokeRound(g, x - 7, y - 7, bw + 14, bh + 14, 18, 1,
				0xff334155);

		/* playfield well */
		gameui::gradientRoundV(g, x, y, bw, bh, 10,
				0xff0b1220, 0xff020617);
		gameui::strokeRound(g, x, y, bw, bh, 10, 1, 0xff1e293b);

		/* subtle grid */
		for(int i = 1; i < kCols; i++)
			graph_fill_rect(g, x + i * cell, y + 4, 1, bh - 8, 0xff162033);
		for(int i = 1; i < kRows; i++)
			graph_fill_rect(g, x + 4, y + i * cell, bw - 8, 1, 0xff162033);

		/* locked blocks */
		for(int cy = 0; cy < kRows; cy++) {
			for(int cx = 0; cx < kCols; cx++) {
				if(board_[cy][cx])
					drawBlock(g, x + cx * cell, y + cy * cell, cell,
							kColors[board_[cy][cx] - 1]);
			}
		}

		/* ghost piece */
		if(!gameOver_ && !paused_) {
			int gy = py_;
			while(!collides(curType_, curRot_, px_, gy + 1))
				gy++;
			if(gy != py_) {
				uint16_t m = masks_[curType_][curRot_];
				for(int cy = 0; cy < 4; cy++) {
					for(int cx = 0; cx < 4; cx++) {
						if(!(m & (1u << (cy * 4 + cx))))
							continue;
						int bx = px_ + cx;
						int by = gy + cy;
						if(by >= 0 && by < kRows)
							drawGhostBlock(g, x + bx * cell, y + by * cell,
									cell, kColors[curType_]);
					}
				}
			}
		}

		/* active piece */
		if(!gameOver_) {
			uint16_t m = masks_[curType_][curRot_];
			for(int cy = 0; cy < 4; cy++) {
				for(int cx = 0; cx < 4; cx++) {
					if(!(m & (1u << (cy * 4 + cx))))
						continue;
					int bx = px_ + cx;
					int by = py_ + cy;
					if(by >= 0 && by < kRows)
						drawBlock(g, x + bx * cell, y + by * cell, cell,
								kColors[curType_], true);
				}
			}
		}
	}

protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) override {
		if(hasStyle())
			paintStyle(g, theme, r, false);
		else
			graph_fill_rect(g, r.x, r.y, r.w, r.h, 0xff020617);

		int pad = 14;
		int availW = r.w - pad * 2;
		int availH = r.h - pad * 2;
		if(availW < kCols * 4 || availH < kRows * 4)
			return;
		int cell = std::min(availW / kCols, availH / kRows);
		if(cell < 4)
			return;
		int bw = cell * kCols;
		int bh = cell * kRows;
		int bx = r.x + (r.w - bw) / 2;
		int by = r.y + (r.h - bh) / 2;

		drawBoard(g, bx, by, cell);
		if(paused_ || gameOver_)
			drawOverlay(g, bx, by, bw, bh);
	}

	bool onMouse(xevent_t* ev) override {
		if(ev->state == MOUSE_STATE_DOWN) {
			RootWidget* root = getRoot();
			if(root != NULL)
				root->focus(this);
			if(getWin() != NULL)
				getWin()->callXIM(true);
			return true;
		}
		return Widget::onMouse(ev);
	}

	bool onIM(xevent_t* ev) override {
		if(ev->state != XIM_STATE_PRESS)
			return true;

		int k = ev->value.im.value;
		if(k == KEY_LSHIFT || k == KEY_RSHIFT || k == KEY_CTRL)
			return true;

		if(gameOver_) {
			if(k == 'r' || k == 'R' || k == KEY_ENTER || k == KEY_SPACE)
				restart();
			return true;
		}

		if(k == 'r' || k == 'R') {
			restart();
			return true;
		}

		if(k == 'p' || k == 'P') {
			togglePause();
			return true;
		}

		if(paused_)
			return true;

		switch(k) {
		case KEY_LEFT:
			tryMove(-1, 0, false);
			break;
		case KEY_RIGHT:
			tryMove(1, 0, false);
			break;
		case KEY_DOWN:
			softDrop();
			break;
		case KEY_UP:
		case 'x':
		case 'X':
			tryRotate(1);
			break;
		case 'z':
		case 'Z':
			tryRotate(-1);
			break;
		case KEY_SPACE:
			hardDrop();
			break;
		case 'c':
		case 'C':
			doHold();
			break;
		default:
			break;
		}
		return true;
	}

	void onTimer(uint32_t timerFPS, uint32_t timerSteps) override {
		(void)timerFPS;
		if(timerSteps == 15) {
			WidgetWin* w = getWin();
			if(w != NULL) {
				w->top();
				w->callXIM(true);
			}
		}

		if(gameOver_ || paused_)
			return;

		uint64_t now = kernel_tic_ms(0);

		if(grounded_) {
			if(now - lockStart_ >= kLockDelayMs) {
				lockPiece();
				notify();
			}
			return;
		}

		if(now - lastGravity_ >= (uint64_t)gravityMs()) {
			lastGravity_ = now;
			if(!collides(curType_, curRot_, px_, py_ + 1))
				py_++;
			refreshGround(false);
			notify();
		}
	}

public:
	TetrisGameWidget() {
		for(int t = 0; t < kTypes; t++) {
			masks_[t][0] = kBaseMasks[t];
			for(int r = 1; r < 4; r++)
				masks_[t][r] = rotateMask(masks_[t][r - 1]);
		}
		/* the O piece does not change when rotated */
		for(int r = 1; r < 4; r++)
			masks_[1][r] = masks_[1][0];

		srand((unsigned)(kernel_tic_ms(0) ^ ((uint64_t)getpid() << 16)));
		resetGame();
	}

	int score() const { return score_; }
	int lines() const { return lines_; }
	int level() const { return level_; }
	bool paused() const { return paused_; }
	bool isGameOver() const { return gameOver_; }
	int holdType() const { return holdType_; }
	int nextType(int i) const { return (i >= 0 && i < kNext) ? nextQ_[i] : -1; }

	void togglePause() {
		if(gameOver_)
			return;
		paused_ = !paused_;
		lastGravity_ = kernel_tic_ms(0);
		lockStart_ = lastGravity_;
		notify();
	}

	void restart() {
		resetGame();
		notify();
	}

	void resetGame() {
		memset(board_, 0, sizeof(board_));
		score_ = 0;
		lines_ = 0;
		level_ = 1;
		holdType_ = -1;
		holdUsed_ = false;
		paused_ = false;
		gameOver_ = false;
		grounded_ = false;
		lockResets_ = 0;

		refillBag();
		for(int i = 0; i < kNext; i++)
			nextQ_[i] = bagNext();

		spawn(takeNext());
		refreshGround(false);
		lastGravity_ = kernel_tic_ms(0);
	}
};

} /* namespace */

int main(int argc, char** argv) {
	(void)argc;
	(void)argv;

	X x;
	WidgetWin win;

	Element view = root().flex().flex_row().size_full().p_3().gap_3()
		.bg("slate-950");
	RootWidget* rootWidget = static_cast<RootWidget*>(view.widget());

	/* Main playfield card */
	Element gameEl(new TetrisGameWidget());
	TetrisGameWidget* game = static_cast<TetrisGameWidget*>(gameEl.widget());
	gameEl.flex_1().h_full().rounded_3xl()
		.bg_gradient_to_b().from("slate-900").to("slate-950")
		.border().border_color("slate-800").raw_class("shadow-2xl");

	/* ---------------- HUD ---------------- */
	Element side = div().raw_class("w-[270px]").h_full().flex().flex_col().gap_3();

	Element header = div().flex().flex_col().justify_center().gap_1().px_5()
		.raw_class("h-[96px]").rounded_2xl().bg_gradient_to_r()
		.from("indigo-600").via("violet-600").to("fuchsia-600").shadow_lg();
	header.children(
		label("TETRIS").h_9().text_left().text_3xl().font_bold().text_color("white"),
		label("NEON EDITION").h_5().text_left().text_sm().font_semibold().text_color("indigo-100")
	);

	Element scoreValEl = label("0").flex_1().text_right().text_2xl().font_bold().text_color("indigo-300");
	Label* scoreVal = scoreValEl.widgetAs<Label>();
	Element linesValEl = label("0").flex_1().text_right().text_2xl().font_bold().text_color("emerald-300");
	Label* linesVal = linesValEl.widgetAs<Label>();
	Element levelValEl = label("1").flex_1().text_right().text_2xl().font_bold().text_color("amber-300");
	Label* levelVal = levelValEl.widgetAs<Label>();

	Element statRow1 = div().flex().flex_row().items_center().gap_2().h_9();
	statRow1.children(
		label("SCORE").flex_1().text_left().text_sm().font_semibold().text_color("slate-400"),
		scoreValEl);
	Element statRow2 = div().flex().flex_row().items_center().gap_2().h_9();
	statRow2.children(
		label("LINES").flex_1().text_left().text_sm().font_semibold().text_color("slate-400"),
		linesValEl);
	Element statRow3 = div().flex().flex_row().items_center().gap_2().h_9();
	statRow3.children(
		label("LEVEL").flex_1().text_left().text_sm().font_semibold().text_color("slate-400"),
		levelValEl);
	Element statsCard = div().flex().flex_col().justify_center().gap_2().p_4()
		.raw_class("h-[156px]").rounded_2xl().bg("slate-900")
		.border().border_color("slate-800");
	statsCard.children(statRow1, statRow2, statRow3);

	Element holdPrevEl(new PiecePreview());
	PiecePreview* holdPrev = static_cast<PiecePreview*>(holdPrevEl.widget());
	holdPrevEl.w_full().flex_1().rounded_xl().bg("slate-950")
		.border().border_color("slate-800");
	Element holdCard = div().flex().flex_col().gap_2().p_4()
		.raw_class("h-[140px]").rounded_2xl().bg("slate-900")
		.border().border_color("slate-800");
	holdCard.children(
		label("HOLD").h_5().text_left().text_sm().font_semibold().text_color("slate-400"),
		holdPrevEl);

	Element nextRow = div().flex().flex_row().gap_2().flex_1().w_full();
	PiecePreview* nextPrev[kNext];
	for(int i = 0; i < kNext; i++) {
		Element pe(new PiecePreview());
		nextPrev[i] = static_cast<PiecePreview*>(pe.widget());
		pe.flex_1().h_full().rounded_xl().bg("slate-950")
			.border().border_color("slate-800");
		nextRow.child(pe);
	}
	Element nextCard = div().flex().flex_col().gap_2().p_4()
		.raw_class("h-[140px]").rounded_2xl().bg("slate-900")
		.border().border_color("slate-800");
	nextCard.children(
		label("NEXT").h_5().text_left().text_sm().font_semibold().text_color("slate-400"),
		nextRow);

	Element pauseBtnEl = button("Pause").flex_1().h_full().rounded_xl()
		.bg("indigo-500")
		.hover([](Tw& s) { s.bg("indigo-400"); })
		.active([](Tw& s) { s.bg("indigo-600"); })
		.text_color("white").font_bold().text_base()
		.on_click([game, rootWidget]() {
			game->togglePause();
			if(rootWidget != NULL)
				rootWidget->focus(game);
		});
	LabelButton* pauseBtn = pauseBtnEl.widgetAs<LabelButton>();
	Element restartBtn = button("Restart").flex_1().h_full().rounded_xl()
		.bg("slate-800").border().border_color("slate-700")
		.hover([](Tw& s) { s.bg("slate-700"); })
		.active([](Tw& s) { s.bg("slate-600"); })
		.text_color("slate-100").font_bold().text_base()
		.on_click([game, rootWidget]() {
			game->restart();
			if(rootWidget != NULL)
				rootWidget->focus(game);
		});
	Element buttonsRow = div().flex().flex_row().gap_2().h_12();
	buttonsRow.children(pauseBtnEl, restartBtn);

	auto keyRow = [](const char* keys, const char* desc) {
		Element kbdEl(new Kbd(keys));
		kbdEl.raw_class("w-[78px] h-5").rounded_md().bg("slate-800")
			.border().border_color("slate-600").text_color("slate-200")
			.raw_class("text-xs");
		Element row = div().flex().flex_row().items_center().gap_3().h_7();
		row.children(kbdEl,
			label(desc).flex_1().h_5().text_left().text_sm().text_color("slate-400"));
		return row;
	};
	Element controlsCard = div().flex().flex_col().justify_center().gap_2().p_4()
		.flex_1().rounded_2xl().bg("slate-900")
		.border().border_color("slate-800");
	controlsCard.children(
		label("CONTROLS").h_6().text_left().text_sm().font_bold().text_color("slate-300"),
		keyRow("Left/Right", "Move piece"),
		keyRow("Up / X / Z", "Rotate piece"),
		keyRow("Down", "Soft drop"),
		keyRow("Space", "Hard drop"),
		keyRow("C", "Hold piece"),
		keyRow("P / R", "Pause / restart")
	);

	side.children(header, statsCard, holdCard, nextCard, buttonsRow, controlsCard);
	view.children(gameEl, side);

	auto setText = [](Label* l, const std::string& s) {
		if(l != NULL && l->getLabel() != s)
			l->setLabel(s);
	};
	auto syncHud = [=]() {
		char buf[32];
		snprintf(buf, sizeof(buf), "%d", game->score());
		setText(scoreVal, buf);
		snprintf(buf, sizeof(buf), "%d", game->lines());
		setText(linesVal, buf);
		snprintf(buf, sizeof(buf), "%d", game->level());
		setText(levelVal, buf);
		holdPrev->setType(game->holdType());
		for(int i = 0; i < kNext; i++)
			nextPrev[i]->setType(game->nextType(i));
		const char* pLabel = game->paused() ? "Resume" : "Pause";
		if(pauseBtn->getLabel() != pLabel)
			pauseBtn->setLabel(pLabel);
	};
	game->onSync = syncHud;

	win.setRoot(static_cast<RootWidget*>(view.release()));
	if(!win.open(&x, -1, -1, -1, X::hidpiSize(500), X::hidpiSize(480),
				"Tetris — EWUI Kit", XWIN_STYLE_NORMAL | XWIN_STYLE_NO_BG_EFFECT)) {
		return 1;
	}
	rootWidget->focus(game);
	win.callXIM(true);
	win.setTimer(30);
	syncHud();
	widgetXRun(&x, &win);
	return 0;
}
