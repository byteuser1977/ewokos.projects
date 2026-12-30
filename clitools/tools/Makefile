# One directory per utility: tools/<name>/Makefile.
# Add new tools to DIRS after creating tools/<name>/Makefile:
#
#   TASK = <name>
#   include ../../tool.mk
#
DIRS = tee comm uniq cut tr printf expr sort diff xargs less sed awk bc ln touch du dd which env tar gzip gunzip zip unzip free uptime df mount umount whoami uname date

.DEFAULT_GOAL := all

all: $(DIRS)

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done
