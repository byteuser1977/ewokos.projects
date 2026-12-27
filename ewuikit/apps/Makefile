# Demo applications:
#   ewuikit_demos  EWUI Kit demos grouped under /apps/ewuikit_demos:
#                  tailwindDemo, widgetGallery, widgetLab, markdownDemo, ewuiKitDemo
#   gomoku         Gomoku (five in a row) against the built-in AI
#   tetris         Tetris — Neon Edition
#   snake          Snake — Neon Garden Edition
DIRS = ewuikit_demos gomoku tetris snake

all: $(DIRS)

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done
