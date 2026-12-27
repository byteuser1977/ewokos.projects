PROJS_ROOT_DIR=../..
include $(PROJS_ROOT_DIR)/make.inc

TARGET_DIR = $(SDK_DIR)/rootfs

CXXFLAGS += -I.

XWM_OBJS = $(ARCH)/xwm.o $(ARCH)/Win98WM.o

XWM_NAME = win98
XWM = $(TARGET_DIR)/sbin/x/xwm/$(XWM_NAME)
XWM_THEME_DIR = $(TARGET_DIR)/usr/x/xwm/$(XWM_NAME)

all: $(XWM) theme_install

#the WM's theme pack (theme.json + cursors) ships with the project and is
#installed under /usr/x/xwm/<name>, where xserverd and setup read it
theme_install:
	@mkdir -p $(XWM_THEME_DIR)
	@cp -Rp theme/. $(XWM_THEME_DIR)/

$(XWM): $(XWM_OBJS) \
		$(SDK_DIR)/lib/libewoksys.a  \
		$(SDK_DIR)/lib/libx++.a \
		$(SDK_DIR)/lib/libx.a \
		$(SDK_DIR)/lib/libfont.a \
		$(SDK_DIR)/lib/libgraph.a \
		$(SDK_DIR)/lib/libcxx.a \
		$(SDK_DIR)/lib/libewokstl.a \
		$(SDK_DIR)/lib/libwidget++.a
	mkdir -p $(TARGET_DIR)/sbin/x/xwm
	$(LD) -Ttext=100 $(XWM_OBJS) -o $(XWM) $(LDFLAGS) $(EWOK_LIB_X) $(EWOK_LIB_GRAPH) $(EWOK_LIBC) -lcxx

clean:
	rm -f $(XWM_OBJS)