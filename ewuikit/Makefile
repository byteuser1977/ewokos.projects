# EWUI Kit: standalone Tailwind-styled component set for Widget++
#   libs/ - libewuikit.a (headers staged into the SDK include tree)
#   apps/ - EWUI Kit demos and native games (ewuikit_demos/, gomoku, tetris, snake)
#   docs/ - component reference and usage guide
DIRS = libs apps

# WebView links the shared ewebview engine from projects/browser. Build its
# archives/headers first when they are not staged yet (no-op when up to date).
EWEBVIEW_DIR = ../browser/libs/ewebview

all: $(DIRS)

ewebview:
	@$(MAKE) -C $(EWEBVIEW_DIR) OS_TYPE=ewokos

libs: ewebview
apps: libs

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean ewebview $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done
