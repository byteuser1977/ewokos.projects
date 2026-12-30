# clitools/tools

Each subdirectory is one CLI utility. Add a directory here, give it a
`Makefile` that sets `TASK` and includes `../../tool.mk`, then list it in
`DIRS` in this directory's `Makefile`.

Current utilities:

```text
awk  bc  comm  cut  date  dd  df  diff  du  env  expr
free  gunzip  gzip  less  ln  mount  printf  sed  sort
tar  tee  touch  tr  umount  uname  uniq  unzip  uptime
which  whoami  xargs  zip
```

Each source file contains a short header describing the supported options and
the intentional compatibility subset.
