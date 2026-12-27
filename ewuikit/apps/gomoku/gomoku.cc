/*
 * gomoku - EWUI Kit demo (Jade & Wood Edition).
 *
 * A native Gomoku (five-in-a-row) game rebuilt on the EWUI toolkit. The
 * wooden board is a custom EWUI canvas; the surrounding panel uses EWUI
 * element builders, Tailwind CSS utility classes and an EWUI Kit Badge.
 *
 * Controls: click an empty intersection to place a stone. Play against the
 * built-in AI at three difficulty levels, choose black or white, undo, ask
 * for a hint or start a new game.
 */

#include <ewui/Ewui.h>
#include <ewui/Kit.h>
#include <ewui/WidgetWin.h>
#include <ewui/WidgetX.h>
#include <x++/X.h>
#include <ewoksys/kernel_tic.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string>
#include <functional>
#include "../gameCommon.h"
#include "Game.h"

using namespace Ewok;

namespace {

int rounded(double v) { return (int)(v + 0.5); }

void disk(graph_t* g, double x, double y, double radius, uint32_t color) {
	int r = rounded(radius);
	if(r < 1)
		r = 1;
	graph_fill_circle(g, rounded(x), rounded(y), r, color);
}

/* Glossy 3D stone, black (1) or white (2). */
void stone(graph_t* g, double x, double y, double r, int side) {
	bool black = side == 1;
	/* soft contact shadow */
	disk(g, x + r * 0.10, y + r * 0.16, r * 0.98, black ? 0xffcbb48f : 0xffd7c09c);
	disk(g, x, y, r, black ? 0xff101714 : 0xffbda989);
	disk(g, x, y - r * 0.07, r * 0.91, black ? 0xff1d2423 : 0xffe1dcd1);
	disk(g, x - r * 0.08, y - r * 0.17, r * 0.76, black ? 0xff2b3332 : 0xfff7f5eb);
	disk(g, x - r * 0.2, y - r * 0.33, r * 0.48, black ? 0xff3b4343 : 0xffffffff);
	if(black)
		disk(g, x - r * 0.27, y - r * 0.46, r * 0.16, 0xff626967);
}

class LogoBadge: public Widget {
protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) override {
		(void)theme;
		int s = std::min(r.w, r.h);
		if(s < 8)
			return;
		int rad = s / 4;
		gameui::gradientRoundV(g, r.x, r.y, s, s, rad,
				0xff225e50, 0xff123a31);
		gameui::strokeRound(g, r.x, r.y, s, s, rad, 1, 0xff347e6b);
		stone(g, r.x + s * 0.62, r.y + s * 0.38, s * 0.23, 2);
		stone(g, r.x + s * 0.38, r.y + s * 0.62, s * 0.24, 1);
	}
};

class StoneView: public Widget {
	int side_;
protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) override {
		(void)theme;
		int s = std::min(r.w, r.h);
		if(s < 4)
			return;
		if(side_ == 1 || side_ == 2) {
			stone(g, r.x + r.w / 2.0, r.y + r.h / 2.0, s * 0.42, side_);
		}
		else {
			gameui::strokeRound(g, r.x + 3, r.y + 3, r.w - 6, r.h - 6, (r.w - 6) / 2 + 2,
					1, 0xffeee8db);
		}
	}
public:
	StoneView(): side_(0) { }
	void setSide(int s) {
		if(side_ == s)
			return;
		side_ = s;
		update();
	}
};

class BoardView: public Widget {
	const Game* game;
	std::function<void(int)> onPlay;
	int originX_;
	int originY_;
	int side_;

	void paintBoard(graph_t* g, int x, int y, int w) {
		double p = w / 16.0;
		int rad = std::max(10, w / 45);
		int lw = std::max(1, w / 420);

		/* drop shadow + outer rim */
		gameui::fillRound(g, x + 3, y + 8, w, w, rad, 0xffd9c7a7);
		gameui::fillRound(g, x + 1, y + 4, w, w, rad, 0xffe2d2b4);
		gameui::gradientRoundV(g, x - 3, y - 3, w + 6, w + 6, rad + 2,
				0xffa36f3f, 0xff7c4f2a);
		gameui::strokeRound(g, x - 3, y - 3, w + 6, w + 6, rad + 2, 1, 0xff6b4223);

		/* varnished wood face */
		gameui::gradientRoundV(g, x, y, w, w, rad, 0xfff7dca8, 0xffe7b97a);
		/* subtle grain streaks */
		for(int i = 1; i < 85; i++) {
			int sx = rounded(w * (0.05 + (i * 19 % 39) / 80.0));
			int sy = (w * i) / 86;
			int sw = rounded(w * (0.08 + (i * 37 % 43) / 123.0));
			if(sw < 1)
				sw = 1;
			if(sx + sw > w - rad)
				sw = w - rad - sx;
			if(sw <= 0)
				continue;
			graph_fill_rect(g, x + sx, y + sy, sw, 1,
					i % 2 ? 0xffefc789 : 0xffeabf80);
		}

		auto at = [p](int n) { return rounded((n + 1) * p); };
		int edge = at(0);
		int span = at(14) - edge + 1;
		/* grid lines */
		for(int i = 0; i < 15; i++) {
			uint32_t color = (i == 0 || i == 14) ? 0xff754b2b : 0xff946a40;
			int off = at(i) - lw / 2;
			graph_fill_rect(g, x + edge, y + off, span, lw, color);
			graph_fill_rect(g, x + off, y + edge, lw, span, color);
			if(!(i % 2)) {
				int tick = std::max(2, lw * 2);
				graph_fill_rect(g, x + off - 1, y + rounded(p * 0.42),
						tick, std::max(2, lw + 1), 0xffb68652);
				graph_fill_rect(g, x + off - 1, y + w - rounded(p * 0.42),
						tick, std::max(2, lw + 1), 0xffb68652);
			}
		}

		/* star points */
		const int stars[] = {48, 56, 112, 168, 176};
		for(unsigned int k = 0; k < sizeof(stars) / sizeof(stars[0]); k++) {
			int idx = stars[k];
			disk(g, x + at(idx % 15), y + at(idx / 15), p * 0.105, 0xff694228);
		}

		double r = 0.42 * p;
		for(int i = 0; i < 225; i++) {
			int side = game->board[i];
			int sx = x + at(i % 15);
			int sy = y + at(i / 15);
			if(i == game->hint) {
				disk(g, sx, sy, r, 0xff157864);
				disk(g, sx, sy, r * 0.75, 0xfff9e5ba);
				disk(g, sx, sy, r * 0.32, 0xff157864);
			}
			else if(side) {
				if(game->winning[i])
					disk(g, sx, sy, p * 0.52, 0xfffb923c);
				stone(g, sx, sy, r, side);
				if(i == game->last || game->winning[i]) {
					disk(g, sx, sy, r * 0.24,
							side == 1 ? 0xffff8b60 : 0xffdb4420);
					disk(g, sx, sy, r * 0.10, 0xfffff7ed);
				}
			}
		}
	}

protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) override {
		(void)theme;
		int side = std::min(r.w, r.h) - 10;
		if(side < 32)
			return;
		side_ = side;
		originX_ = r.x + (r.w - side) / 2;
		originY_ = r.y + (r.h - side) / 2;
		paintBoard(g, originX_, originY_, side);
	}

	bool onMouse(xevent_t* ev) override {
		if(ev->state == MOUSE_STATE_CLICK) {
			if(ev->value.mouse.button == MOUSE_BUTTON_LEFT && side_ >= 32) {
				gpos_t p = getInsidePos(ev->value.mouse.x, ev->value.mouse.y);
				double pcell = side_ / 16.0;
				int col = (int)floor((p.x - originX_) / pcell + 0.5) - 1;
				int row = (int)floor((p.y - originY_) / pcell + 0.5) - 1;
				if(col >= 0 && col < 15 && row >= 0 && row < 15) {
					if(onPlay)
						onPlay(row * 15 + col);
					return true;
				}
			}
			return true;
		}
		return Widget::onMouse(ev);
	}

public:
	explicit BoardView(const Game* gm): game(gm), originX_(0), originY_(0), side_(0) { }
	void setOnPlay(const std::function<void(int)>& fn) { onPlay = fn; }
};

/* Root widget owns the game state and schedules the AI reply on its timer. */
class GomokuRoot: public RootWidget {
public:
	Game game;
	uint64_t aiDue;
	std::function<void()> syncUi;

	GomokuRoot(): aiDue(0) { }

protected:
	void onTimer(uint32_t fps, uint32_t steps) override {
		(void)fps;
		if(steps == 8) {
			WidgetWin* w = getWin();
			if(w != NULL) {
				w->top();
				w->callXIM(true);
			}
		}
		if(aiDue == 0)
			return;
		if(kernel_tic_ms(0) < aiDue)
			return;
		aiDue = 0;
		if(game.thinking()) {
			game.reply();
			if(syncUi)
				syncUi();
		}
	}
};

std::string choiceClass(bool selected) {
	return std::string("flex-1 h-full rounded-xl text-sm font-semibold ") +
		(selected
			? "bg-[#16755d] text-[#faf8ef] hover:bg-[#1b8168] active:bg-[#124f40]"
			: "bg-[#e3e9df] text-[#5b7066] hover:bg-[#d2e1d7] active:bg-[#bdd7c7]");
}

std::string softActionClass(bool enabled) {
	return std::string("flex-1 h-full rounded-xl text-sm font-semibold ") +
		(enabled
			? "bg-[#dceae1] text-[#193f36] hover:bg-[#cce4d6] active:bg-[#b2d8c3]"
			: "bg-[#e7e8df] text-[#98a299]");
}

std::string primaryClass(bool pending) {
	return std::string("flex-1 h-full rounded-xl text-sm font-bold ") +
		(pending
			? "bg-[#b45309] text-white hover:bg-[#d97706] active:bg-[#92400e]"
			: "bg-[#193f36] text-[#faf8ef] hover:bg-[#205b4f] active:bg-[#16755d]");
}

} /* namespace */

int main(int argc, char** argv) {
	(void)argc;
	(void)argv;

	srand((unsigned)kernel_tic_ms(0) ^ ((uint64_t)getpid() << 16));

	X x;
	WidgetWin win;

	Element rootEl(new GomokuRoot());
	GomokuRoot* root = static_cast<GomokuRoot*>(rootEl.widget());
	rootEl.flex().flex_row().size_full().p_4().gap_4()
		.bg(rgb(0xf8f4ec));

	Element boardEl(new BoardView(&root->game));
	BoardView* board = static_cast<BoardView*>(boardEl.widget());
	boardEl.flex_1().h_full();

	/* ---------------- Side panel ---------------- */
	Element side = div().raw_class("w-[260px]").h_full().flex().flex_col().gap_3();

	Element logoEl(new LogoBadge());
	logoEl.raw_class("w-[46px] h-[46px]");
	Element titleCol = div().flex().flex_col().justify_center().gap_1().flex_1();
	titleCol.children(
		label("GOMOKU").h_7().text_left().text_2xl().font_bold().text_color("emerald-900"),
		label("Five in a row · AI").h_4().text_left().text_xs().text_color("slate-500")
	);
	Element brandRow = div().flex().flex_row().items_center().gap_3().raw_class("h-[56px]");
	brandRow.children(logoEl, titleCol);

	/* Status banner */
	Element stoneEl(new StoneView());
	stoneEl.raw_class("w-[24px] h-[24px]");
	StoneView* stoneView = static_cast<StoneView*>(stoneEl.widget());
	Element statusEl = label("Your turn").flex_1().h_full()
		.text_left().text_base().font_bold().text_color("white");
	Label* statusLabel = statusEl.widgetAs<Label>();
	Element movesEl = label("Move 0").raw_class("w-[64px]").h_full()
		.text_right().text_xs().text_color("emerald-100");
	Label* movesLabel = movesEl.widgetAs<Label>();
	Element statusLeft = div().flex().flex_row().items_center().gap_2().flex_1().h_full();
	statusLeft.children(stoneEl, statusEl);
	Element bannerEl = div().flex().flex_row().items_center().justify_between()
		.gap_2().px_4().raw_class("h-[58px] rounded-2xl shadow bg-[#193f36]");
	Container* banner = bannerEl.widgetAs<Container>();
	bannerEl.children(statusLeft, movesEl);

	/* AI difficulty card */
	Element easyBtnEl = button("Easy").on_click([root]() {
		root->game.setLevel(0);
		if(root->syncUi)
			root->syncUi();
	});
	Element mediumBtnEl = button("Medium").on_click([root]() {
		root->game.setLevel(1);
		if(root->syncUi)
			root->syncUi();
	});
	Element hardBtnEl = button("Hard").on_click([root]() {
		root->game.setLevel(2);
		if(root->syncUi)
			root->syncUi();
	});
	LabelButton* easyBtn = easyBtnEl.widgetAs<LabelButton>();
	LabelButton* mediumBtn = mediumBtnEl.widgetAs<LabelButton>();
	LabelButton* hardBtn = hardBtnEl.widgetAs<LabelButton>();
	Element diffRow = div().flex().flex_row().gap_2().h_10();
	diffRow.children(easyBtnEl, mediumBtnEl, hardBtnEl);
	Element diffCard = div().flex().flex_col().gap_1().p_3()
		.raw_class("h-[88px] rounded-2xl bg-white border border-slate-200 shadow-sm");
	diffCard.children(
		label("AI DIFFICULTY").h_4().text_left().text_xs().font_semibold().text_color("slate-500"),
		diffRow);

	/* Stone colour card */
	Element blackBtnEl = button("Black").on_click([root]() {
		Game& gm = root->game;
		if(gm.human == 1)
			gm.cancel();
		else
			gm.request(1);
		if(!gm.pending && gm.thinking() && !gm.over())
			root->aiDue = kernel_tic_ms(0) + 360;
		else
			root->aiDue = 0;
		if(root->syncUi)
			root->syncUi();
	});
	Element whiteBtnEl = button("White").on_click([root]() {
		Game& gm = root->game;
		if(gm.human == 2)
			gm.cancel();
		else
			gm.request(2);
		if(!gm.pending && gm.thinking() && !gm.over())
			root->aiDue = kernel_tic_ms(0) + 360;
		else
			root->aiDue = 0;
		if(root->syncUi)
			root->syncUi();
	});
	LabelButton* blackBtn = blackBtnEl.widgetAs<LabelButton>();
	LabelButton* whiteBtn = whiteBtnEl.widgetAs<LabelButton>();
	Element colorRow = div().flex().flex_row().gap_2().h_10();
	colorRow.children(blackBtnEl, whiteBtnEl);
	Element colorCard = div().flex().flex_col().gap_1().p_3()
		.raw_class("h-[88px] rounded-2xl bg-white border border-slate-200 shadow-sm");
	colorCard.children(
		label("PLAY AS").h_4().text_left().text_xs().font_semibold().text_color("slate-500"),
		colorRow);

	/* Undo / Hint row */
	Element undoBtnEl = button("Undo").on_click([root]() {
		Game& gm = root->game;
		gm.undo();
		if(!gm.pending && gm.thinking() && !gm.over())
			root->aiDue = kernel_tic_ms(0) + 360;
		else
			root->aiDue = 0;
		if(root->syncUi)
			root->syncUi();
	});
	Element hintBtnEl = button("Hint").on_click([root]() {
		root->game.toggleHint();
		if(root->syncUi)
			root->syncUi();
	});
	LabelButton* undoBtn = undoBtnEl.widgetAs<LabelButton>();
	LabelButton* hintBtn = hintBtnEl.widgetAs<LabelButton>();
	Element actionRow = div().flex().flex_row().gap_2().h_10();
	actionRow.children(undoBtnEl, hintBtnEl);

	/* New game / Cancel row */
	Element newBtnEl = button("New game").on_click([root]() {
		Game& gm = root->game;
		if(gm.pending)
			gm.confirm();
		else
			gm.request(gm.human);
		if(!gm.pending && gm.thinking() && !gm.over())
			root->aiDue = kernel_tic_ms(0) + 360;
		else
			root->aiDue = 0;
		if(root->syncUi)
			root->syncUi();
	});
	Element cancelBtnEl = button("Cancel").on_click([root]() {
		root->game.cancel();
		root->aiDue = 0;
		if(root->syncUi)
			root->syncUi();
	});
	LabelButton* newBtn = newBtnEl.widgetAs<LabelButton>();
	LabelButton* cancelBtn = cancelBtnEl.widgetAs<LabelButton>();
	Element primaryRow = div().flex().flex_row().gap_2().h_10();
	primaryRow.children(newBtnEl, cancelBtnEl);

	/* Info card fills the remaining height */
	Element badgeEl(new Badge("5 IN A ROW", false));
	badgeEl.w_full().h_6().rounded_full().bg("emerald-700").text_color("white")
		.raw_class("text-xs");
	Element infoCard = div().flex().flex_col().justify_center().gap_2().p_4()
		.flex_1().rounded_2xl().bg("white").border().border_color("slate-200")
		.raw_class("shadow-sm");
	infoCard.children(
		label("HOW TO PLAY").h_5().text_left().text_xs().font_bold().text_color("emerald-700"),
		label("Click an empty point").h_5().text_left().text_xs().text_color("slate-500"),
		label("to place a stone.").h_5().text_left().text_xs().text_color("slate-500"),
		label("Five in a row wins.").h_5().text_left().text_xs().text_color("slate-500"),
		label("Undo / Hint help you").h_5().text_left().text_xs().text_color("slate-500"),
		label("during your turn.").h_5().text_left().text_xs().text_color("slate-500"),
		badgeEl
	);

	side.children(brandRow, bannerEl, diffCard, colorCard, actionRow, primaryRow, infoCard);
	rootEl.children(boardEl, side);

	/* ---------------- State -> UI sync ---------------- */
	auto syncUi = [=]() {
		Game& gm = root->game;
		char buf[64];

		bool pending = gm.pending != 0;
		const char* status = "Your turn";
		const char* bgClass = "bg-[#193f36]";
		if(pending) {
			status = "Restart game?";
			bgClass = "bg-[#b45309]";
		}
		else if(gm.winner) {
			if(gm.winner == gm.human) {
				status = "You win!";
				bgClass = "bg-[#047857]";
			}
			else {
				status = "AI wins";
				bgClass = "bg-[#be123c]";
			}
		}
		else if(gm.over()) {
			status = "Draw";
			bgClass = "bg-slate-600";
		}
		else if(gm.thinking()) {
			status = "AI thinking...";
			bgClass = "bg-[#0f766e]";
		}
		else if(gm.hint >= 0) {
			status = "Hint shown";
			bgClass = "bg-[#0f766e]";
		}

		std::string bannerCls = std::string("flex-row items-center justify-between gap-2 px-4 h-[58px] rounded-2xl shadow ") + bgClass;
		banner->setClass(bannerCls.c_str());
		if(statusLabel->getLabel() != status)
			statusLabel->setLabel(status);

		snprintf(buf, sizeof(buf), "Move %d", gm.count);
		if(movesLabel->getLabel() != buf)
			movesLabel->setLabel(buf);

		if(gm.over() && gm.winner)
			stoneView->setSide(gm.winner);
		else if(gm.over())
			stoneView->setSide(0);
		else
			stoneView->setSide(gm.count % 2 + 1);

		std::string easyCls = choiceClass(gm.level == 0);
		std::string mediumCls = choiceClass(gm.level == 1);
		std::string hardCls = choiceClass(gm.level == 2);
		easyBtn->setClass(easyCls.c_str());
		mediumBtn->setClass(mediumCls.c_str());
		hardBtn->setClass(hardCls.c_str());

		int shownSide = pending ? gm.pending : gm.human;
		std::string blackCls = choiceClass(shownSide == 1);
		std::string whiteCls = choiceClass(shownSide == 2);
		blackBtn->setClass(blackCls.c_str());
		whiteBtn->setClass(whiteCls.c_str());

		bool canUndo = gm.canUndo();
		undoBtn->setClass(softActionClass(canUndo).c_str());
		if(canUndo) undoBtn->enable(); else undoBtn->disable();

		bool hintOk = !gm.over() && !gm.thinking() && !gm.pending;
		hintBtn->setClass(softActionClass(hintOk).c_str());
		const char* hintText = gm.hint < 0 ? "Hint" : "Hide hint";
		if(hintBtn->getLabel() != hintText)
			hintBtn->setLabel(hintText);
		if(hintOk) hintBtn->enable(); else hintBtn->disable();

		const char* newText = pending ? "Confirm restart" : (gm.over() ? "Play again" : "New game");
		if(newBtn->getLabel() != newText)
			newBtn->setLabel(newText);
		std::string newCls = primaryClass(pending);
		newBtn->setClass(newCls.c_str());

		cancelBtn->setClass(softActionClass(pending).c_str());
		if(pending) cancelBtn->enable(); else cancelBtn->disable();
	};

	auto kickAi = [root]() {
		Game& gm = root->game;
		if(!gm.pending && gm.thinking() && !gm.over())
			root->aiDue = kernel_tic_ms(0) + 360;
		else
			root->aiDue = 0;
	};

	board->setOnPlay([root, kickAi](int idx) {
		Game& gm = root->game;
		if(gm.over() || gm.thinking() || gm.pending)
			return;
		gm.play(idx);
		kickAi();
		if(root->syncUi)
			root->syncUi();
	});

	root->syncUi = syncUi;
	syncUi();

	win.setRoot(static_cast<RootWidget*>(rootEl.release()));
	if(!win.open(&x, -1, -1, -1, X::hidpiSize(600), X::hidpiSize(380),
				"Gomoku — EWUI Kit", XWIN_STYLE_NORMAL | XWIN_STYLE_NO_BG_EFFECT)) {
		return 1;
	}
	win.setTimer(15);
	widgetXRun(&x, &win);
	return 0;
}
