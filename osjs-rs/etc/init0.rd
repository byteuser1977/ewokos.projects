@export TZ=CST-8
@/bin/ipcserv /drivers/logd  /dev/log
@/bin/ipcserv /drivers/virt/ttyd /dev/tty0
@/bin/ipcserv /sbin/sessiond
@/bin/bgrun /bin/session -r -t /dev/tty0

@/bin/ipcserv /drivers/displaymand
@/bin/ipcserv /drivers/virt/fbdisplayd /dev/disp0
@/bin/ipcserv /drivers/fontd -l -h

@/bin/ipcserv /drivers/timerd
@/bin/ipcserv /drivers/timed /dev/time
@/bin/ipcserv /drivers/virt/powerd /dev/power0
@/bin/ipcserv /drivers/virt/keybd /dev/keyb0
@/bin/ipcserv /drivers/vkeybd /dev/vkeyb
@/bin/ipcserv /drivers/virt/moused /dev/mouse0
@/bin/ipcserv /drivers/nulld /dev/null
@/bin/ipcserv /drivers/piped /dev/pipe0
@/bin/ipcserv /drivers/ramfsd /tmp
@/bin/ipcserv /drivers/virt/g2dd /dev/g2d
@/bin/ipcserv /drivers/virt/snd /dev/sound0
@/bin/ipcserv /drivers/audiod /dev/audio
@/bin/ipcserv /drivers/virt/net /dev/eth0
@/bin/ipcserv /drivers/netd /dev/net0 /dev/eth0
@/bin/bgrun /sbin/sshd

# Desk Protocol compositor and legacy X compatibility bridge (from nshdesk).
@/bin/ipcserv /drivers/deskd /dev/desk
@/bin/ipcserv /drivers/xdeskd /dev/x
@/bin/bgrun /sbin/deskvncd

# OS.js Rust desktop session (owns desktop, panel, apps and WM policy).
@/bin/osjs-session
