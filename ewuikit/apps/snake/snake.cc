/*
 * snake - EWUI Kit demo (Neon Garden Edition).
 *
 * A modern remake of the original txiki.js Snake demo as a native EWUI
 * application. The game field is a custom painted canvas; the HUD uses EWUI
 * Tailwind builders, a Progress widget for the speed meter and EWUI Kit
 * Badges for quick hints.
 *
 * Controls:
 *   Arrow keys / WASD   steer (any arrow starts a new game)
 *   P                   pause / resume
 *   R                   new game
 *   Enter / Space       restart after game over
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
#include <stdint.h>
#include <vector>
#include <algorithm>
#include <math.h>
#include "../gameCommon.h"

using namespace Ewok;

namespace {

const int kCols = 20;
const int kRows = 22;

const int kStartTickMs = 140;
const int kMinTickMs = 70;

enum class State {
	Ready,
	Running,
	Paused,
	Over
};

struct Point {
	int x;
	int y;
};

/* Board palette (deep emerald / teal dark theme) */
const uint32_t kBoardTop = 0xff061a15;
const uint32_t kBoardBottom = 0xff020d0a;
const uint32_t kGridLine = 0xff0e2e26;
const uint32_t kGridDot = 0xff17453a;
const uint32_t kSnakeHead = 0xff6ee7b7; /* emerald-300 */
const uint32_t kSnakeTail = 0xff0d9488; /* teal-600    */

void drawSegment(graph_t* g, int x, int y, int s, uint32_t color, bool head) {
	if(s < 4)
		return;
	int gap = s >= 14 ? (head ? 1 : 2) : (head ? 0 : 1);
	int bx = x + gap;
	int by = y + gap;
	int bs = s - gap * 2;
	if(bs < 3) {
		graph_fill_rect(g, x, y, s, s, color);
		return;
	}
	int r = std::max(2, (int)(bs * (head ? 0.34 : 0.28)));
	/* soft shadow */
	gameui::fillRound(g, bx + 1, by + 2, bs - 1, bs - 1, r, 0xff010604);
	/* glossy gradient */
	uint32_t top = gameui::lerpColor(color, 0xffffffff, head ? 0.50 : 0.36);
	uint32_t bottom = gameui::lerpColor(color, 0xff000000, head ? 0.10 : 0.22);
	gameui::gradientRoundV(g, bx, by, bs, bs, r, top, bottom);
	/* top highlight */
	int m = std::max(2, bs / 7);
	int sh = std::max(2, bs / 5);
	if(bs > m * 2 + 2)
		gameui::fillRound(g, bx + m, by + std::max(2, bs / 9), bs - m * 2, sh,
				std::max(1, sh / 2), gameui::lerpColor(color, 0xffffffff, 0.66));
	/* border */
	gameui::strokeRound(g, bx, by, bs, bs, r, 1,
			gameui::lerpColor(color, 0xff000000, 0.40));
}

void drawEyes(graph_t* g, int cx, int cy, int s, const Point& dir) {
	int fwd = (int)(s * 0.15);
	int side = (int)(s * 0.20);
	int eyeR = std::max(2, s / 7);
	if(eyeR > 4)
		eyeR = 4;
	int px = cx + dir.x * fwd;
	int py = cy + dir.y * fwd;
	int ox = -dir.y * side;
	int oy = dir.x * side;
	gameui::circle(g, px + ox, py + oy, eyeR, 0xfff0fdf4);
	gameui::circle(g, px - ox, py - oy, eyeR, 0xfff0fdf4);
	int pr = std::max(1, eyeR * 2 / 3);
	int pd = std::max(1, eyeR / 2);
	gameui::circle(g, px + ox + dir.x * pd, py + oy + dir.y * pd, pr, 0xff064e3b);
	gameui::circle(g, px - ox + dir.x * pd, py - oy + dir.y * pd, pr, 0xff064e3b);
}

/* Glowing apple / berry */
void drawFood(graph_t* g, int cx, int cy, int s, double pulsePhase) {
	double pulse = 0.5 + 0.5 * sin(pulsePhase);
	/* outer glow: blend rose into the board background */
	int glowR = (int)(s * (0.64 + 0.08 * pulse));
	for(int i = 4; i >= 1; i--) {
		int rr = glowR * i / 4;
		if(rr <= 0)
			continue;
		double t = 0.54 + 0.10 * (4 - i);
		gameui::circle(g, cx, cy, rr,
				gameui::lerpColor(0xfffb7185, 0xff04140f, t));
	}
	int br = (int)(s * (0.31 + 0.025 * pulse));
	if(br < 3)
		br = 3;
	/* shadow */
	gameui::circle(g, cx + 1, cy + 2, br, 0xff010604);
	/* body */
	gameui::circle(g, cx, cy, br, 0xffbe123c);
	gameui::circle(g, cx - 1, cy - 1, (br * 4) / 5, 0xfffb7185);
	gameui::circle(g, cx - (br * 2) / 5, cy - (br * 2) / 5, std::max(1, br / 3),
			0xffffe4e6);
	/* stem and leaf */
	int sx = cx + br / 4;
	int sy = cy - br;
	graph_wline(g, sx, sy, sx + std::max(1, s / 20), sy - std::max(2, s / 8),
			std::max(1, s / 24), 0xff78350f);
	gameui::fillRound(g, sx + 1, sy - std::max(2, s / 8), std::max(3, s / 5),
			std::max(2, s / 11), std::max(1, s / 20), 0xff34d399);
}

class SnakeGameWidget: public Widget {
	std::vector<Point> snake;
	Point dir;
	Point nextDir;
	Point food;
	bool hasFood;
	int score_;
	int best_;
	int baseScore_;
	State state;
	int tickMs_;
	uint64_t acc_;
	uint64_t lastTick_;
	uint64_t lastPulse_;
	double pulsePhase_;

public:
	std::function<void()> onSync;

private:
	void notify() {
		if(onSync)
			onSync();
		update();
	}

	bool cellFree(int x, int y) const {
		for(size_t i = 0; i < snake.size(); i++) {
			if(snake[i].x == x && snake[i].y == y)
				return false;
		}
		return true;
	}

	void placeFood() {
		hasFood = false;
		for(int tries = 0; tries < 2000; tries++) {
			int x = rand() % kCols;
			int y = rand() % kRows;
			if(cellFree(x, y)) {
				food = {x, y};
				hasFood = true;
				return;
			}
		}
		for(int y = 0; y < kRows; y++) {
			for(int x = 0; x < kCols; x++) {
				if(cellFree(x, y)) {
					food = {x, y};
					hasFood = true;
					return;
				}
			}
		}
	}

	void endGame() {
		state = State::Over;
		if(score_ > best_)
			best_ = score_;
		baseScore_ = score_;
	}

	void step() {
		dir = nextDir;
		Point head = {snake[0].x + dir.x, snake[0].y + dir.y};
		if(head.x < 0 || head.y < 0 || head.x >= kCols || head.y >= kRows) {
			endGame();
			return;
		}
		bool eating = hasFood && head.x == food.x && head.y == food.y;
		size_t checkCount = eating ? snake.size() : (snake.size() > 0 ? snake.size() - 1 : 0);
		for(size_t i = 0; i < checkCount; i++) {
			if(snake[i].x == head.x && snake[i].y == head.y) {
				endGame();
				return;
			}
		}
		snake.insert(snake.begin(), head);
		if(eating) {
			score_ += 10;
			baseScore_ = score_;
			if(score_ > best_)
				best_ = score_;
			tickMs_ = kStartTickMs - (score_ / 50) * 10;
			if(tickMs_ < kMinTickMs)
				tickMs_ = kMinTickMs;
			placeFood();
			if(!hasFood)
				endGame();
		}
		else {
			snake.pop_back();
		}
	}

	void resetGame() {
		int cx = kCols / 2;
		int cy = kRows / 2;
		snake.clear();
		snake.push_back({cx, cy});
		snake.push_back({cx - 1, cy});
		snake.push_back({cx - 2, cy});
		snake.push_back({cx - 3, cy});
		dir = {1, 0};
		nextDir = dir;
		score_ = 0;
		baseScore_ = 0;
		tickMs_ = kStartTickMs;
		acc_ = 0;
		state = State::Ready;
		pulsePhase_ = 0;
		lastTick_ = kernel_tic_ms(0);
		lastPulse_ = lastTick_;
		placeFood();
	}

	void drawOverlay(graph_t* g, int x, int y, int w, int h) {
		gameui::fillRound(g, x, y, w, h, 12, 0xff03110d);

		int cw = std::min(w - 20, 260);
		if(cw < 140)
			cw = w - 4;
		int ch = 166;
		int cx = x + (w - cw) / 2;
		int cy = y + (h - ch) / 2;

		uint32_t accent = kSnakeHead;
		if(state == State::Paused)
			accent = 0xfffbbf24;
		else if(state == State::Over)
			accent = 0xfffb7185;

		gameui::shadowRound(g, cx, cy, cw, ch, 20, 0xff000000, 6);
		gameui::gradientRoundV(g, cx, cy, cw, ch, 20, 0xff0f2e27, 0xff041410);
		gameui::strokeRound(g, cx, cy, cw, ch, 20, 2, accent);
		gameui::fillRound(g, cx + 24, cy + 18, cw - 48, 4, 2, accent);

		char buf[64];
		grect_t titleR = {cx, cy + 30, cw, 44};
		const char* title = "SNAKE";
		if(state == State::Paused)
			title = "PAUSED";
		else if(state == State::Over)
			title = "GAME OVER";
		gameui::textIn(g, title, titleR, 1, 27, accent, true);

		if(state == State::Over) {
			snprintf(buf, sizeof(buf), "Score %d   ·   Best %d", score_, best_);
			grect_t scoreR = {cx, cy + 84, cw, 24};
			gameui::textIn(g, buf, scoreR, 1, 15, 0xffe2e8f0, true);
			grect_t hintR = {cx, cy + 118, cw, 20};
			gameui::textIn(g, "Press Enter or Space to restart", hintR, 1, 12, 0xff94a3b8);
		}
		else if(state == State::Paused) {
			grect_t hintR = {cx, cy + 92, cw, 22};
			gameui::textIn(g, "Press P to resume", hintR, 1, 14, 0xffcbd5e1);
			grect_t hint2 = {cx, cy + 120, cw, 20};
			gameui::textIn(g, "Press R to start a new game", hint2, 1, 12, 0xff94a3b8);
		}
		else {
			grect_t hintR = {cx, cy + 86, cw, 24};
			gameui::textIn(g, "Press an arrow key to start", hintR, 1, 14, 0xffcbd5e1);
			grect_t hint2 = {cx, cy + 118, cw, 20};
			gameui::textIn(g, "Eat the apples · avoid yourself", hint2, 1, 12, 0xff94a3b8);
		}
	}

	void drawBoard(graph_t* g, int x, int y, int cell) {
		int bw = cell * kCols;
		int bh = cell * kRows;

		/* outer neon frame */
		gameui::gradientRoundV(g, x - 8, y - 8, bw + 16, bh + 16, 22,
				0xff134e4a, 0xff042f2e);
		gameui::strokeRound(g, x - 8, y - 8, bw + 16, bh + 16, 22, 1, 0xff115e59);

		/* playfield */
		gameui::gradientRoundV(g, x, y, bw, bh, 14, kBoardTop, kBoardBottom);
		gameui::strokeRound(g, x, y, bw, bh, 14, 1, 0xff134e4a);

		/* subtle grid lines and crossing dots */
		for(int i = 1; i < kCols; i++)
			graph_fill_rect(g, x + i * cell, y + 4, 1, bh - 8, kGridLine);
		for(int i = 1; i < kRows; i++)
			graph_fill_rect(g, x + 4, y + i * cell, bw - 8, 1, kGridLine);
		for(int gy = 1; gy < kRows; gy++) {
			for(int gx = 1; gx < kCols; gx++) {
				graph_fill_rect(g, x + gx * cell - 1, y + gy * cell - 1,
						2, 2, kGridDot);
			}
		}

		/* food */
		if(hasFood) {
			int fx = x + food.x * cell + cell / 2;
			int fy = y + food.y * cell + cell / 2;
			drawFood(g, fx, fy, cell, pulsePhase_);
		}

		/* snake, tail first so the head sits on top */
		int n = (int)snake.size();
		for(int i = n - 1; i >= 0; i--) {
			double t = n > 1 ? (double)i / (double)(n - 1) : 0.0;
			/* head colour → mid → tail colour */
			uint32_t color = t < 0.5
				? gameui::lerpColor(0xff34d399, 0xff6ee7b7, t * 2.0) /* tail? */
				: gameui::lerpColor(0xff6ee7b7, 0xff34d399, (t - 0.5) * 2.0);
			/* simple smooth ramp: head (0) bright emerald-300 → tail (1) teal */
			if(i == 0)
				color = kSnakeHead;
			else if(n > 1) {
				color = gameui::lerpColor(kSnakeHead, kSnakeTail, t);
				if(t < 0.25)
					color = gameui::lerpColor(0xff34d399, kSnakeHead, t * 4.0);
			}
			int sx = x + snake[i].x * cell;
			int sy = y + snake[i].y * cell;
			drawSegment(g, sx, sy, cell, color, i == 0);
			if(i == 0)
				drawEyes(g, sx + cell / 2, sy + cell / 2, cell, dir);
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
		if(state != State::Running)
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

		if(k == 'r' || k == 'R') {
			restart();
			return true;
		}
		if(state == State::Over) {
			if(k == KEY_ENTER || k == KEY_SPACE) {
				restart();
				startGame();
			}
			return true;
		}
		if(k == 'p' || k == 'P') {
			togglePause();
			return true;
		}
		if(state == State::Paused)
			return true;

		Point d = {0, 0};
		if(k == KEY_LEFT || k == 'a' || k == 'A') d = {-1, 0};
		else if(k == KEY_RIGHT || k == 'd' || k == 'D') d = {1, 0};
		else if(k == KEY_UP || k == 'w' || k == 'W') d = {0, -1};
		else if(k == KEY_DOWN || k == 's' || k == 'S') d = {0, 1};
		else return true;

		if(state == State::Ready)
			startGame();
		if(d.x == -dir.x && d.y == -dir.y)
			return true;
		nextDir = d;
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
		if(state != State::Running)
			return;

		uint64_t now = kernel_tic_ms(0);
		uint64_t dt = now >= lastTick_ ? now - lastTick_ : 0;
		lastTick_ = now;
		if(dt > 500)
			dt = 500;
		acc_ += dt;

		bool moved = false;
		while(acc_ >= (uint64_t)tickMs_ && state == State::Running) {
			acc_ -= tickMs_;
			step();
			moved = true;
		}
		if(moved)
			notify();
		if(now - lastPulse_ >= 90) {
			lastPulse_ = now;
			pulsePhase_ += 0.55;
			if(!moved)
				update();
		}
	}

public:
	SnakeGameWidget(): score_(0), best_(0), baseScore_(0), state(State::Ready),
			tickMs_(kStartTickMs), acc_(0), lastTick_(0), lastPulse_(0),
			pulsePhase_(0), hasFood(false) {
		dir = {1, 0};
		nextDir = dir;
		food = {0, 0};
		srand((unsigned)(kernel_tic_ms(0) ^ ((uint64_t)getpid() << 16)));
		resetGame();
	}

	int score() const { return score_; }
	int best() const { return best_; }
	int length() const { return (int)snake.size(); }
	int level() const { return 1 + score_ / 50; }
	int speedPercent() const {
		int span = kStartTickMs - kMinTickMs;
		int used = kStartTickMs - tickMs_;
		if(span <= 0)
			return 100;
		int p = used * 100 / span;
		if(p < 0) p = 0;
		if(p > 100) p = 100;
		return p;
	}
	bool paused() const { return state == State::Paused; }

	void togglePause() {
		if(state == State::Running) {
			state = State::Paused;
			notify();
		}
		else if(state == State::Paused) {
			state = State::Running;
			lastTick_ = kernel_tic_ms(0);
			acc_ = 0;
			notify();
		}
	}

	void restart() {
		resetGame();
		notify();
	}

	void startGame() {
		if(state != State::Ready)
			return;
		state = State::Running;
		lastTick_ = kernel_tic_ms(0);
		acc_ = 0;
		notify();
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

	Element gameEl(new SnakeGameWidget());
	SnakeGameWidget* game = static_cast<SnakeGameWidget*>(gameEl.widget());
	gameEl.flex_1().h_full().rounded_3xl()
		.bg_gradient_to_b().from("slate-900").to("slate-950")
		.border().border_color("slate-800").raw_class("shadow-2xl");

	/* ---------------- HUD ---------------- */
	Element side = div().raw_class("w-[280px]").h_full().flex().flex_col().gap_3();

	Element header = div().flex().flex_col().justify_center().gap_1().px_5()
		.raw_class("h-[96px]").rounded_2xl().bg_gradient_to_r()
		.from("emerald-600").via("teal-600").to("cyan-600").shadow_lg();
	header.children(
		label("SNAKE").h_9().text_left().text_3xl().font_bold().text_color("white"),
		label("NEON GARDEN").h_5().text_left().text_sm().font_semibold().text_color("emerald-100")
	);

	Element scoreValEl = label("0").flex_1().text_right().text_2xl().font_bold().text_color("emerald-300");
	Label* scoreVal = scoreValEl.widgetAs<Label>();
	Element bestValEl = label("0").flex_1().text_right().text_2xl().font_bold().text_color("amber-300");
	Label* bestVal = bestValEl.widgetAs<Label>();
	Element lenValEl = label("4").flex_1().text_right().text_2xl().font_bold().text_color("cyan-300");
	Label* lenVal = lenValEl.widgetAs<Label>();

	Element statRow1 = div().flex().flex_row().items_center().gap_2().h_9();
	statRow1.children(
		label("SCORE").flex_1().text_left().text_sm().font_semibold().text_color("slate-400"),
		scoreValEl);
	Element statRow2 = div().flex().flex_row().items_center().gap_2().h_9();
	statRow2.children(
		label("BEST").flex_1().text_left().text_sm().font_semibold().text_color("slate-400"),
		bestValEl);
	Element statRow3 = div().flex().flex_row().items_center().gap_2().h_9();
	statRow3.children(
		label("LENGTH").flex_1().text_left().text_sm().font_semibold().text_color("slate-400"),
		lenValEl);
	Element statsCard = div().flex().flex_col().justify_center().gap_2().p_4()
		.raw_class("h-[156px]").rounded_2xl().bg("slate-900")
		.border().border_color("slate-800");
	statsCard.children(statRow1, statRow2, statRow3);

	Element speedValEl = label("Lv 1").flex_1().text_right().text_sm().font_bold().text_color("emerald-300");
	Label* speedVal = speedValEl.widgetAs<Label>();
	Element speedHead = div().flex().flex_row().items_center().gap_2().h_5();
	speedHead.children(
		label("SPEED").flex_1().text_left().text_sm().font_semibold().text_color("slate-400"),
		speedValEl);
	Element speedBarEl = progress(0).w_full().h_3().rounded_full().bg("slate-800");
	Progress* speedBar = speedBarEl.widgetAs<Progress>();
	speedBar->setIndicatorClass("bg-emerald-400 rounded-full");
	Element speedCard = div().flex().flex_col().justify_center().gap_2().p_4()
		.raw_class("h-[80px]").rounded_2xl().bg("slate-900")
		.border().border_color("slate-800");
	speedCard.children(speedHead, speedBarEl);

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
		kbdEl.raw_class("w-[72px] h-5").rounded_md().bg("slate-800")
			.border().border_color("slate-600").text_color("slate-200")
			.raw_class("text-xs");
		Element row = div().flex().flex_row().items_center().gap_2().h_7();
		row.children(kbdEl,
			label(desc).flex_1().h_5().text_left().text_sm().text_color("slate-400"));
		return row;
	};

	/* EWUI Kit badges as a decorative quick-rule strip */
	Element badgeRow = div().flex().flex_row().gap_2().h_6();
	Element badge1(new Badge("EAT", true));
	badge1.flex_1().h_full().rounded_full().bg("emerald-500").text_color("white").raw_class("text-xs");
	Element badge2(new Badge("GROW", true));
	badge2.flex_1().h_full().rounded_full().bg("teal-500").text_color("white").raw_class("text-xs");
	Element badge3(new Badge("WIN", true));
	badge3.flex_1().h_full().rounded_full().bg("rose-500").text_color("white").raw_class("text-xs");
	badgeRow.children(badge1, badge2, badge3);

	Element hintCard = div().flex().flex_col().justify_center().gap_2().p_4()
		.flex_1().rounded_2xl().bg("slate-900")
		.border().border_color("slate-800");
	hintCard.children(
		label("HOW TO PLAY").h_6().text_left().text_sm().font_bold().text_color("emerald-400"),
		label("Eat apples to grow longer.").h_5().text_left().text_sm().text_color("slate-400"),
		label("Avoid walls and yourself.").h_5().text_left().text_sm().text_color("slate-400"),
		keyRow("Arrows", "Steer"),
		keyRow("W A S D", "Steer (alt)"),
		keyRow("P", "Pause / resume"),
		keyRow("R", "New game"),
		keyRow("Enter", "Restart after over"),
		badgeRow
	);

	side.children(header, statsCard, speedCard, buttonsRow, hintCard);
	view.children(gameEl, side);

	auto setText = [](Label* l, const std::string& s) {
		if(l != NULL && l->getLabel() != s)
			l->setLabel(s);
	};
	auto syncHud = [=]() {
		char buf[32];
		snprintf(buf, sizeof(buf), "%d", game->score());
		setText(scoreVal, buf);
		snprintf(buf, sizeof(buf), "%d", game->best());
		setText(bestVal, buf);
		snprintf(buf, sizeof(buf), "%d", game->length());
		setText(lenVal, buf);
		snprintf(buf, sizeof(buf), "Lv %d", game->level());
		setText(speedVal, buf);
		speedBar->setValue((float)game->speedPercent());
		const char* pLabel = game->paused() ? "Resume" : "Pause";
		if(pauseBtn->getLabel() != pLabel)
			pauseBtn->setLabel(pLabel);
	};
	game->onSync = syncHud;

	win.setRoot(static_cast<RootWidget*>(view.release()));
	if(!win.open(&x, -1, -1, -1, X::hidpiSize(520), X::hidpiSize(400),
				"Snake — EWUI Kit", XWIN_STYLE_NORMAL | XWIN_STYLE_NO_BG_EFFECT)) {
		return 1;
	}
	rootWidget->focus(game);
	win.callXIM(true);
	win.setTimer(30);
	syncHud();
	widgetXRun(&x, &win);
	return 0;
}
