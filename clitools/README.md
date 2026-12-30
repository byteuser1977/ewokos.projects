# clitools — Linux-Compatible CLI Utilities for EwokOS

`clitools` is a standalone collection of 33 Linux/POSIX-style command-line
utilities for EwokOS. It lives under `projects/` so the commands can be
reviewed, built, tested and extended incrementally without modifying
`system/basic/bin` or the kernel.

All tools are compact original C99 implementations for the EwokOS libc. The
only external library dependency is the EwokOS zlib (`libz`) used by the
archive/compression tools. Each tool is an independent subproject under
`tools/<name>/` with its own `Makefile`, and every tool installs a standalone
ELF binary into the staged root filesystem under `rootfs/bin/`.

## Tool categories

| Category | Tools |
| --- | --- |
| Text processing (14) | `tee` `comm` `uniq` `cut` `tr` `printf` `expr` `sort` `diff` `xargs` `less` `sed` `awk` `bc` |
| File operations (6) | `ln` `touch` `du` `dd` `which` `env` |
| Archive & compression (5) | `tar` `gzip` `gunzip` `zip` `unzip` |
| System management (8) | `free` `uptime` `df` `mount` `umount` `whoami` `uname` `date` |

## Layout

```text
clitools/
├── Makefile            # top-level build (tools/) and test target
├── tool.mk             # shared per-tool build rules
├── include/
│   ├── clitools.h      # shared helpers: xmalloc, ct_readline, CtBuf, ...
│   ├── ct_zlib.h       # in-memory / streaming deflate & inflate helpers
│   └── ct_gzip_impl.h  # shared gzip/gunzip implementation
├── tools/
│   ├── Makefile        # DIRS = list of tools
│   └── <name>/         # one utility per directory (Makefile + <name>.c)
└── tests/
    ├── run_tests.py    # host-side functional test suite
    └── shims/          # mock EwokOS sysinfo/VFS headers + stub implementation
```

## Building

### Prerequisites

1. Build the EwokOS system SDK (this stages headers, `libewoksys`, `libz` and
   the cross toolchain):

   ```sh
   make -C porting.qemu/system ARCH=aarch64 x -j8
   ```

2. Use the AArch64 cross compiler (`aarch64-none-elf-gcc`) from your PATH.

### Build and install

```sh
make -C projects/clitools ARCH=aarch64 HW=virt -j8
# or from projects/:
make -C projects clitools ARCH=aarch64 HW=virt
```

Each `tools/<name>/` directory links its object into:

```text
system/build_$(ARCH)/$(HW)/rootfs/bin/<name>
```

Current output (33 binaries):

```text
awk  bc  comm  cut  date  dd  df  diff  du  env  expr  free
gunzip  gzip  less  ln  mount  printf  sed  sort  tar  tee
touch  tr  umount  uname  uniq  unzip  uptime  which  whoami
xargs  zip
```

Clean:

```sh
make -C projects/clitools clean
```

### Running on EwokOS

After the rootfs image is rebuilt from the SDK, the tools are available in
`/bin/` inside EwokOS. They work from the EwokOS shell and inside the GUI
terminal (`xterm`):

```sh
/bin/sort -n numbers.txt | /bin/uniq -c
/bin/date -u '+%Y-%m-%d %H:%M:%S'
/bin/awk -F: '{print $1}' data.txt
/bin/tar -czf backup.tgz -C /data .
/bin/unzip -l archive.zip
```

The EwokOS shell supports pipes, `>`/`>>` redirection, command separators and
PATH lookup, so the tools compose naturally into pipelines.

## Adding a tool

1. Create `tools/<name>/` with the C source `<name>.c`.
2. Add `tools/<name>/Makefile`:

   ```make
   TASK = <name>
   include ../../tool.mk
   ```

   Optional variables (set before the include):

   | Variable | Default | Purpose |
   | --- | --- | --- |
   | `TASK` | directory name | output binary name |
   | `TOOL_SRCS` | `$(TASK).c` | C source list |
   | `TOOL_OBJS` | `$(ARCH)/%.o` | object list |
   | `TOOL_SUBDIR` | `bin` | install under `rootfs/bin` or `rootfs/sbin` |
   | `EXTRA_LIBS` | — | extra libraries linked before `EWOK_LIBC`, e.g. `-lz` |
   | `EXTRA_CFLAGS` | — | additional compiler flags |
   | `EXTRA_DEPS` | — | extra prerequisites |

3. Add `<name>` to `DIRS` in `tools/Makefile`.
4. Add tests to `tests/run_tests.py` (host build) and verify both `make test`
   and the AArch64 cross build.

`tool.mk` includes `../make.inc`, links against the staged SDK libraries and
uses the compile flags from `system/platform/aarch64/make.rule` (`-std=c99
-Wall -Wextra`) so every tool must build warning-free.

## Tool reference

Every tool supports `--help` and `--version`. Below is the complete command
reference; fuller per-tool tutorials (options, examples, limitations) are in
the wiki chapter [`docs/wiki/35-clitools.md`](../../docs/wiki/35-clitools.md)
([中文](../../docs/wiki/35-clitools.zh.md)).

### Text processing

#### `tee` — copy stdin to stdout and files

```text
tee [-a|--append] [-i|--ignore-interrupts] [FILE...]
```

`-a` appends instead of truncating, `-i` ignores `SIGINT`. It is binary-safe
and accepts multiple outputs.

```sh
build.log 2>&1 | tee -a full.log
printf 'x' | tee bin1 bin2 >/dev/null
```

#### `comm` — compare two sorted files column by column

```text
comm [-1] [-2] [-3] [--output-delimiter=STR] FILE1 FILE2
```

Column 1 is lines only in FILE1, column 2 only in FILE2, column 3 common
lines (default tab separators). Both inputs must be sorted; a missing file
exits non-zero.

```sh
comm -12 sorted_a sorted_b      # only common lines
comm -3 sorted_a sorted_b       # differences side by side
comm --output-delimiter='|' a b
```

#### `uniq` — filter adjacent duplicate lines

```text
uniq [-c] [-d] [-D] [-u] [-i] [-f N] [-s N] [-w N] [INPUT [OUTPUT]]
```

`-c` prefixes counts, `-d` repeated groups once, `-D` all repeated lines, `-u`
unique lines only, `-i` ignores case; `-f N` skips N fields, `-s N` skips N
chars, `-w N` compares at most N chars. When `OUTPUT` is given, output goes to
that file instead of stdout.

```sh
sort access.log | uniq -c | sort -nr
uniq -i -f 1 users.txt
```

#### `cut` — select bytes, characters or fields

```text
cut -b LIST | -c LIST | -f LIST [-d DELIM] [-s] [--complement]
    [--output-delimiter=STR] [FILE...]
```

`LIST` supports `N`, `N-M`, `N-`, `-M` and comma-separated combinations.
`-f` defaults to TAB delimiter; `-s` suppresses lines without a delimiter;
`--complement` inverts the selection.

```sh
cut -d: -f1,3 /etc/passwd
cut -c1-8 file.txt
cut -d: -f1 --complement --output-delimiter=, data
```

#### `tr` — translate, delete and squeeze characters

```text
tr [-c|-C] [-d] [-s] [-t] SET1 [SET2]
```

Supports ranges (`a-z`), POSIX classes (`[:digit:]`, `[:alpha:]`,
`[:lower:]`, `[:upper:]`, `[:space:]`, ...), C escapes (`\n`, `\t`, `\101`)
and repeated characters (`[x*3]`). `-d` deletes SET1, `-s` squeezes repeats,
`-c` complements SET1, `-t` truncates SET1 to SET2's length.

```sh
tr a-z A-Z < input.txt
tr -d '[:digit:]' < mixed.txt
tr -s ' ' < spaced.txt
```

#### `printf` — format and print data

```text
printf FORMAT [ARGUMENT...]
```

Reuses FORMAT if more arguments remain. Supports escapes (`\n \t \\ \xHH
\NNN`), conversions `%s %b %c %d %i %o %u %x %X %f %F %e %E %g %G %%`, flags
`- + space # 0`, field width, precision and `*`. `%c` prints the first
character of a string argument; `%b` interprets backslash escapes in the
argument. Arguments begin with `-` are treated as operands after `--`.

```sh
printf '%05d %.2f [%s]\n' 7 3.14159 hi
printf '%s=%d\n' name 42
printf '%b\n' 'line1\nline2'
```

#### `expr` — evaluate expressions

```text
expr EXPRESSION
```

Operators: `+ - * / %` (integer), parentheses, unary `-`, comparisons
`< <= = == != >= >`, logical `|` and `&`, and string functions `length`,
`index`, `substr`, `match STRING REGEXP` as well as infix `STRING : REGEXP`
(POSIX basic regular expressions; returns matched length, or the length of
the first `\(...\)` group if present). Arithmetic operands must be integers
with optional leading `-`.

Exit status: `0` if the result is non-zero/non-empty, `1` if zero/empty, `2`
on invalid expression or division by zero.

```sh
expr 2 + 3 '*' 4
expr length "$text"
expr abc123 : '[0-9][0-9]*'
if expr "$n" '>' 10 >/dev/null; then ...
```

#### `sort` — sort lines of text files

```text
sort [-b] [-d] [-f] [-i] [-n] [-r] [-u] [-s] [-z] [-c|-C]
     [-k KEYDEF] [-t CHAR] [-m] [-o FILE] [FILE...]
```

`-n` numeric, `-r` reverse, `-u` unique, `-f` ignore case, `-b` ignore
leading blanks, `-d` dictionary order, `-i` ignore non-printing, `-s` stable
(disable last-resort whole-line comparison), `-z` NUL-terminated lines,
`-c`/`-C` check only, `-m` merge sorted files, `-o` output file, `-t`
field delimiter, `-k F[.C][,F2[.C2]][flags]` key selection (e.g. `-k2,2n`,
`-k1,1r`).

```sh
sort -n sizes.txt
sort -t: -k2,2n data.txt
sort -u names.txt -o sorted.txt
sort -c sorted.txt && echo sorted
```

#### `diff` — compare files line by line

```text
diff [-i] [-w] [-b] [-B] [-q] [-s] [-u|-U NUM] [-c|-C NUM]
     [--label=LABEL] FILE1 FILE2
```

Formats: normal (default), unified (`-u`/`-U N`), context (`-c`/`-C N`).
`-i` ignores case, `-w` ignores all spaces, `-b` collapses whitespace runs,
`-B` ignores blank-line-only changes, `-q` reports differ only, `-s` reports
identical files, `--label` overrides headers. Exit status: `0` same, `1`
different, `2` trouble.

```sh
diff -u old.conf new.conf
diff -q a b
diff -i -w file1 file2
```

#### `xargs` — build command lines from standard input

```text
xargs [-0] [-d DELIM] [-n MAX] [-L MAX] [-I REPL] [-i[REPL]]
      [-r] [-t] [-s MAXCHARS] [COMMAND [INITIAL-ARGS]...]
```

Default command is `echo`. Input is tokenized with quote/backslash handling;
`-0` uses NUL separators, `-d` a custom delimiter, `-n` limits arguments per
command, `-L` limits nonblank input lines per command, `-I/-i` replaces the
placeholder in initial arguments (each line is one item; `-i` defaults to
`{}`), `-r` does not run on empty input, `-t` prints commands to stderr, `-s`
limits command-line length.

```sh
printf 'a b c\n' | xargs -n 1 echo
printf 'one two\nthree four\n' | xargs -I{} echo 'item={}'
printf 'a\0b c\0' | xargs -0 /bin/echo
```

Exit status `127` if the command is not found; commands returning non-zero
cause `123`.

#### `less` — view files page by page

```text
less [-N] [-S] [-R] [-X] [-F] [-i] [+/PATTERN] [+N|+G] [FILE...]
```

In a terminal (`isatty`), uses raw mode and paginates; otherwise passes the
content through unchanged (pipes/scripts). `-N` line numbers, `-S` chop long
lines, `-F` quit if the content fits one screen, `-i` case-insensitive search,
`+/PATTERN` start at first match, `+N` start at line N, `+G` start at end.
Interactive keys: space/`f` page forward, `b` back, `d`/`u` half page, `j`/`k`
or arrows line, `g`/`G` start/end, `q` quit, `/pattern` search, `n` next
match. `LINES` and `COLUMNS` environment variables set the page size.

```sh
less README.md
less -N +/needle big.log
less +G -i log.txt
```

#### `sed` — stream editor

```text
sed [-n] [-e SCRIPT]... [-f FILE]... [-E|-r] [-i[SUFFIX]]
    [SCRIPT] [FILE...]
```

Addresses: line number, `$`, `/regex/`, `first,second` ranges and `!`
negation. Commands: `s/re/rep/flags` (`g`, `p`, `I`/`i`, numeric Nth, `&`,
`\1`-`\9`, `\n`/`\t`/`\r` in replacement), `p d q Q n N h H g G x =`, `a`
(append), `i` (insert), `c` (change), `y/src/dst/`, `r file`, `w file`.
`-n` suppresses automatic output; `-E`/`-r` use extended regular expressions;
`-i[SUFFIX]` edits files in place, copying the original to `FILE+SUFFIX`
when a suffix is given. `:`, `b`, `t` labels/branches are parsed but not
executed as loops.

```sh
sed 's/foo/bar/g' file.txt
sed -n '2,4p' file.txt
sed -E 's/([a-z]+) ([a-z]+)/\2 \1/' names.txt
sed -i.bak 's/old/new/' config.txt
```

#### `awk` — pattern scanning and processing language

```text
awk [-F FS] [-v var=value]... [-f progfile | 'program'] [file ...]
```

Supported language subset:

- Record/field variables `$0`, `$1`..`$NF`, `NF`, `NR`, `FNR`, `FILENAME`,
  `FS`, `OFS`, `ORS`, `SUBSEP`, `RSTART`, `RLENGTH`; assignment to fields or
  `NF` updates `$0`.
- `BEGIN`, `END`, normal `pattern { action }` rules, regex and range
  patterns (`/start/,/end/`).
- Expressions: arithmetic, comparisons, `&& || !`, `~ !~`, concatenation,
  assignment/compound assignment, `++`/`--`, ternary, array subscripts and
  `in`.
- Control flow: `if/else`, `while`, `do/while`, `for(;;)`, `for(k in a)`,
  `break`, `continue`, `next`, `exit`, `return`; user functions with
  recursion.
- `print`/`printf` (with `>`/`>>` redirection), arrays and `delete`.
- Built-ins: `length`, `substr`, `index`, `split`, `sub`, `gsub`, `match`,
  `sprintf`, `toupper`, `tolower`, `int`, `sqrt`, `exp`, `log`, `sin`, `cos`,
  `atan2`, `rand`, `srand`.

Not included: `getline`, pipe redirection, `nextfile`, printf `*` width is
supported but format reuse semantics differ; arithmetic uses doubles. A
program with only `BEGIN`/`END` rules does not read stdin. Missing input files
return exit status 2.

```sh
awk '{print $2, $1}' file.txt
awk -F: -v limit=10 '$3 > limit {print $1}' data.txt
awk '{sum += $1} END {print sum}' numbers.txt
awk 'function fib(n){return n<2?n:fib(n-1)+fib(n-2)} BEGIN{print fib(10)}'
```

#### `bc` — calculator language

```text
bc [-l] [--help] [--version] [file ...]
```

Supports expressions with `+ - * / % ^`, comparisons, logical `&& || !`,
assignment and compound assignment, `++`/`--`, parentheses, variables,
arrays (`a[i]`), `scale`, `ibase`, `obase`, `last`, `if`/`else`, `while`,
`for`, `break`, `continue`, `quit`, `return`, `define` functions with
recursion, `print`, strings, and built-ins `sqrt`, `length`, `scale`,
`read`. `-l` is accepted (math library functions are always available).
Assignments do not print; other expression statements print their value;
`x++` prints the old value, `++x` the new one. Output omits the leading zero
before a decimal point (`.50`), follows the usual `scale` truncation rules,
and converts `obase`/`ibase` for bases 2–16. Arithmetic is double-based (not
arbitrary precision).

```sh
printf 'scale=2\n1/2\n' | bc
printf 'define fact(n){if(n<=1)return 1;return n*fact(n-1)}\nfact(5)\n' | bc
printf 'obase=16\n255\n' | bc
```

### File operations

#### `ln` — make links between files

```text
ln [-s] [-f] [-v] [-n] [-T] [-r] [-t DIR] TARGET... [LINK_NAME|DIRECTORY]
```

`-s` symbolic (otherwise hard), `-f` force overwrite, `-v` verbose, `-t DIR`
target directory, `-T` treat destination as a normal file, `-n` accepted (no
symlink dereference), `-r` make symbolic target relative to link location.
On EwokOS the VFS has no hard or symbolic link support (`link()`/`symlink()`
return `ENOSYS`); in that case `ln` falls back to copying regular files (for
`ln -s`, the target is resolved relative to the link's directory). On POSIX
hosts the real `link()`/`symlink()` calls are used.

```sh
ln source.txt copy.txt
ln -s ../data.txt current
ln -t /bin tools/a tools/b
ln -sfr /opt/app/config config_link
```

#### `touch` — change timestamps / create files

```text
touch [-a] [-m] [-c] [-d DATE] [-t STAMP] [-r FILE] [--time=WORD] FILE...
```

Creates an empty file if missing (unless `-c`). `-a`/`-m` select atime/mtime,
`-c` no-create, `-d DATE` sets the time (`YYYY-MM-DD [HH:MM[:SS]]`,
`YYYY-MM-DDTHH:MM:SS`, `MM/DD/YYYY`, or `@epoch`), `-t STAMP` accepts
`[[CC]YY]MMDDhhmm[.ss]`, `-r FILE` copies reference times (atime and mtime
independently when `-a`/`-m` are not given), `--time=atime|access|use|mtime|modify`
selects one timestamp. On EwokOS the VFS has no timestamp update protocol, so
`utime()` accepts the call as a no-op; the tool still creates files and is
fully functional for timestamp updates on systems whose `utime()` persists
them.

```sh
touch newfile.txt
touch -d '2020-01-02 03:04:05' file
touch -t 202203041122.33 file
touch -r reference.txt target.txt
```

#### `du` — estimate file space usage

```text
du [-a] [-h] [-b] [-k] [-m] [-s] [-c] [-d N] [-B SIZE]
   [-x] [--apparent-size] [--exclude=PATTERN] [FILE...]
```

Recursively sums `st_size` (EwokOS VFS exposes no allocation-block counts).
`-a` includes files, `-s` prints only totals for arguments, `-c` adds grand
total, `-d N` limits depth, `-b` bytes, `-k` KiB blocks
(`ceil(bytes/1024)`), `-m` MiB blocks, `-B SIZE` custom block size
(`K/M/G/KB/MB/...`), `-h` human-readable (`B/K/M/G`, one decimal for
K+), `--exclude=PATTERN` supports `*` and `?`, `-x` avoids crossing
filesystems when stat reports different devices.

```sh
du -sh directory
du -b -s file.bin
du -a --exclude='*.tmp' project
du -c -b a b
```

#### `dd` — convert and copy a file

```text
dd if=FILE of=FILE bs=N ibs=N obs=N count=N skip=N seek=N
   conv=LIST iflag=LIST oflag=LIST status=LEVEL
```

Numbers accept suffixes `c`, `w`, `b` (512), `k/K/KiB`, `KB`, `M/MiB`, `MB`,
`G/GB`, `T/TB`. `conv=`: `notrunc`, `noerror`, `sync`, `ucase`, `lcase`,
`swab`, `excl`, `fsync`, `fdatasync`, `append`. `iflag=`: `count_bytes`,
`skip_bytes`, `fullblock`; `oflag=`: `seek_bytes`, `append`, `direct`.
`status=none` suppresses statistics, `status=noxfer` suppresses the
"bytes copied" line. Stats on stderr show `N+M records in/out`.

```sh
dd if=image.bin of=out.bin bs=4k
dd if=in of=out bs=1 skip=6 count=5
dd if=in of=out bs=16 conv=ucase
printf 'abc' | dd of=sync.bin bs=5 conv=sync
```

`oflag=append` / `conv=append` implies not truncating the existing output.

#### `which` — locate a command in PATH

```text
which [-a] [-s] [--] COMMAND...
```

Searches `$PATH` (defaults to `/bin:/sbin` when unset), checks the candidate
is not a directory and is executable (`access(X_OK)` with a mode-bit fallback
when `access` reports `ENOSYS`). `-a` prints all matches, `-s` prints
nothing and only sets exit status. Arguments containing `/` are tested
directly.

```sh
which awk less
which -a sh
which /bin/ls
```

#### `env` — run in a modified environment

```text
env [-i|--ignore-environment] [-] [-u NAME]... [-C DIR]
    [NAME=VALUE]... [COMMAND [ARG]...]
```

No command prints the environment. `-i`/`-` starts from an empty
environment, `-u NAME`/`--unset=NAME` removes variables, `-C DIR`/`--chdir=DIR`
changes directory, leading `NAME=VALUE` arguments are applied before
executing `COMMAND` with `execvp` (inheriting the modified environment).
Exit status: command exit status, `127` if not found, `126` if it cannot be
executed, `125` for `env` usage/chdir errors.

```sh
env FOO=bar /bin/sh -c 'echo $FOO'
env -i PATH=/bin A=1 /usr/bin/env
env -u HOME /bin/sh
env -C /tmp /bin/pwd
```

### Archive and compression

Compression/archive tools link `-lz` (EwokOS `libz`) through
`include/ct_zlib.h` and shared `include/ct_gzip_impl.h`.

#### `tar` — archive utility

```text
tar -c|-x|-t [-z] [-v] -f ARCHIVE [-C DIR]
    [--strip-components=N] [--exclude=PATTERN] [FILE...]
```

GNU-style option clusters also work (`tar czvf archive.tgz dir`). Writes
POSIX ustar headers with GNU LongLink (`L`/`K`) for names/link targets longer
than 100 bytes. `-z` creates/reads gzip-compressed archives; reading also
auto-detects a gzip magic header even without `-z`. Supports directories,
regular files, symlinks, hardlinks, modes, `-C` directory changes,
`--strip-components`, `--exclude`, member selection on extract/list, and
`-f -` for stdin/stdout. Unsafe extraction paths (absolute or containing
`..`) are rejected with a nonzero status. On EwokOS, symlink extraction
falls back to copying the target file when symlinks are unsupported.

```sh
tar -czvf backup.tgz -C work .
tar -tzvf backup.tgz
tar -xzf backup.tgz -C restore --strip-components=1
tar -cf - src | tar -tf -
```

#### `gzip` — compress or expand files

```text
gzip [-c] [-d] [-f] [-k] [-l] [-n|-N] [-q] [-r] [-S SUF] [-t] [-v] [-1..-9]
     [FILE...]
```

Without files (or with `-`) reads stdin and writes stdout. Compresses FILE
to FILE+`.gz` (or `-S SUF`) and removes the original unless `-k` or `-c`;
`-d` decompresses, `.tgz`/`.taz` become `.tar`; `-f` overwrites existing
output and allows recompressing `.gz` names; `-t` validates integrity;
`-l` prints compressed/uncompressed sizes and ratio; `-n` omits original
name/mtime from the gzip header; `-r` recurses directories (for `-d`, only
files matching the compressed suffix are processed). Decompression handles
concatenated (multi-member) gzip streams. Exit status 1 on any failure.

```sh
gzip -k data.log
gzip -9 -c data.log > data.log.gz
gzip -t archive.tar.gz
gunzip -r backup_dir
gzip -l data.log.gz
```

#### `gunzip` — decompress gzip files

`gunzip` is `gzip` with decompression selected by default; it accepts the
same options (`-c -d -f -k -l -n -N -q -r -S -t -v -1..-9`).

```sh
gunzip file.gz
gunzip -c file.gz | less
gunzip -t broken.gz
```

#### `zip` — package and compress files into a ZIP archive

```text
zip [-r] [-q] [-v] [-0] [-1..-9] [-j] [-x PATTERN] ARCHIVE.zip FILE...
```

Creates a standard ZIP archive (local headers, central directory, EOCD) with
deflate (method 8) or stored (method 0, `-0` or when deflate does not shrink
the data), CRC32 checksums and Unix mode attributes. `-r` recurses into
directories (adding directory entries), `-j` records basenames only, `-x
PATTERN` excludes files (`*`, `?`), `-q` suppresses progress output, `-v`
prints method/sizes. Each invocation writes a new archive, replacing an
existing path; ZIP64 and encryption are not supported.

```sh
zip -r archive.zip src/
zip -0 plain.zip file.txt
zip -q -j flat.zip dir/sub/file.txt
zip -r -x '*.tmp' clean.zip src
```

#### `unzip` — list, test and extract ZIP archives

```text
unzip [-l] [-t] [-v] [-p] [-d DIR] [-j] [-o] [-n] [-q] [-x PATTERN]
      ARCHIVE.zip [FILE...]
```

Supports stored and deflate entries, CRC verification, archives with trailing
comments, and standard `zipfile`/Info-ZIP archives. `-l`/`-v` list contents,
`-t` tests integrity, `-p` writes selected file data to stdout, `-d DIR`
extracts into DIR, `-j` basenames only, `-o` overwrite existing files, `-n`
never overwrite, `-x PATTERN` excludes, remaining operands select entries
(exact name, directory prefix, or `*`/`?` wildcard). Absolute paths and `..`
components are rejected with exit status 1; unsafe entries are not created.
Encrypted entries return an error; unsupported compression methods fail the
entry. Restores Unix mode bits from the external attributes.

```sh
unzip -l archive.zip
unzip -t archive.zip
unzip -d out archive.zip
unzip -p archive.zip src/a.txt
unzip -q -o archive.zip 'src/*' -x '*.log'
```

### System management

The `free`/`uptime`/`df`/`mount`/`umount` tools read EwokOS-specific
interfaces (`sys_info_t`, `SYS_GET_SYS_STATE`, `SYS_PROC_GET_CMD`, VFS mount
table and `DEV_CMD_UMOUNT`). They are tested on the host against
`tests/shims` and cross-built for AArch64.

#### `free` — display memory usage

```text
free [-b|-k|-m|-g] [-h] [-t] [-s N] [-c N] [--kilo|--mega|--giga|--tera]
```

Reads `sys_info_t` and `sys_state_t` (`SYS_GET_SYS_STATE`) using the managed
RAM model: total = kernel core + managed heap; free = `mem.free + free_1k +
mem.kfree`; used = total - free; shared = `mem.shared`. Shows `Mem:` and
`Swap:` rows (swap is always zero; buff/cache is always zero; available
equals free). `-c N` repeats the table N times (with `-s N` sleeps N seconds
between iterations; without `-s` iterations are immediate), `-t` adds a
`Total:` row, `-h` prints binary human units (`Ki/Mi/Gi/B`), `--kilo`/etc.
select decimal units.

```sh
free
free -m
free -h -t
free -s 1 -c 3
```

#### `uptime` — show how long the system has been running

```text
uptime [-p|--pretty] [-s|--since]
```

Default output: local wall time, `up D days, H:MM` (or `H:MM` / `N min`),
user count (`1 user`), and load average computed from `sys_info_t.core_idles`
(sum of per-core busy fractions). `-p` prints a pretty duration (`up 2 days, 3
hours, 4 minutes`), `-s` prints the boot timestamp (`YYYY-MM-DD HH:MM:SS`).
Kernel uptime comes from `sys_state_t.kernel_usec`.

```sh
uptime
uptime -p
uptime -s
```

#### `df` — report file system usage

```text
df [-a] [-h] [-k|-m|-b] [-i] [-T] [-t TYPE] [--total] [FILE...]
```

Walks the EwokOS VFS mount table (`vfs_get_mount_by_id`), identifies each
mount's owning daemon (`SYS_PROC_GET_CMD`), and recursively sums `st_size` and
node counts through `vfs_kids` while skipping nodes owned by nested mounts.
The VFS has no capacity/free-space query, so the columns are `Filesystem
Used iused Mounted on` (similar to the system's existing `df`); `-h` formats
sizes as `K/M/G`, `-k`/`-m`/`-b` print block counts, `-i` shows inode counts,
`-T` adds a `Type` column (mount `desc`), `-t TYPE` filters by daemon name or
desc, `--total` adds a grand total, and FILE operands select the mount
containing an existing path (nonexistent path exits 1).

```sh
df
df -h
df -b --total
df -T -t tmpfs
df /data/file.txt
```

#### `mount` — list mounted file systems

```text
mount [-t TYPE]
```

Prints the EwokOS VFS mount table: mount point, owning pid, daemon command
(from `SYS_PROC_GET_CMD`, first word), and mount descriptor. `-t TYPE`
filters by daemon name or descriptor. Mounting filesystems from this tool is
not supported: EwokOS filesystems are mounted by their device daemons; an
operand is rejected with an explanatory message and status 2.

```sh
mount
mount -t tmpfs
```

#### `umount` — unmount file systems

```text
umount [-l] [-f] MOUNTPOINT...
```

Looks up the mount point in the VFS mount table and sends `DEV_CMD_UMOUNT`
to the owning daemon via `dev_cntl_by_pid`. Prints `<path>: unmounted` on
success; reports `busy or daemon not responding` or `not mounted` on failure
(exit status 1). `-l`/`-f` are accepted (detach is immediate). Trailing
slashes are normalized.

```sh
umount /mnt/usb
umount -l /mnt/usb
```

#### `whoami` — print effective user name

```text
whoami [--help] [--version]
```

Uses `geteuid()`: first looks up `/etc/passwd` via `getpwuid`, then asks the
EwokOS session daemon (`session_get_by_uid`), then falls back to `$USER` or
`$LOGNAME`. Exits 1 if no name is available; extra operands are rejected.

```sh
whoami
```

#### `uname` — print system information

```text
uname [-a] [-s] [-n] [-r] [-v] [-m] [-p] [-i] [-o]
```

Uses `uname(2)`: `-s` kernel name (`Ewok`), `-n` node name (machine), `-r`
release (`0.01`), `-v` kernel version (`arch`), `-m` machine (arch), `-p`
processor (machine), `-i` hardware platform (`unknown`), `-o` operating
system (`EwokOS`). Multiple flags combine in that order separated by spaces;
`-a` selects all fields; default is `-s`.

```sh
uname
uname -r
uname -m
uname -a
```

#### `date` — print or set the system date and time

```text
date [-u] [-d STRING] [-r FILE] [-s STRING] [-R]
     [-I[FMT]|--iso-8601[=FMT]] [--rfc-3339=FMT] [+FORMAT]
```

Displays the current time, a parsed date (`-d`), a file's mtime (`-r`), or
sets the time (`-s`, which fails on EwokOS because the kernel exposes no
clock-setting interface; `clock_settime` returns `ENOSYS`). `-u` uses UTC.
`-R`/`--rfc-email` prints `%a, %d %b %Y %H:%M:%S %z`. ISO 8601 formats via
`-I[date|hours|minutes|seconds|ns]` / `--iso-8601=FMT`; RFC 3339 via
`--rfc-3339=date|seconds|ns`.

Date string parsing (`-d`) accepts `@epoch[.frac]`, `now`, `today`,
`yesterday`, `tomorrow`, relative values (`2 days ago`, `+1 hour`, `3
minutes`; units seconds/minutes/hours/days/weeks/months/years), `HH:MM[:SS]`
today, and ISO-like dates `YYYY-MM-DD[ T]HH:MM[:SS]`, `MM/DD/YYYY`, with
optional `Z`/`UTC`/`GMT` or `±HH[:MM]` timezone suffix.

Custom format directives: `%a %A %b %B %h %d %e %H %k %I %l %M %S %p %P %j %u
%w %m %y %Y %C %s %N %z %:z %Z %F %T %R %D %X %x %c %n %t %%` (unknown
directives are printed unchanged). Local timezone handling follows the
EwokOS libc's `TZ` support and `localtime`/`mktime`.

```sh
date
date -u '+%Y-%m-%d %H:%M:%S'
date -d @1000000000 '+%F %T'
date -d '2020-01-02 03:04:05' '+%s'
date -R
date -Iseconds
date -r somefile '+%s'
```

## Testing

The host-side functional test suite compiles all 33 tools natively (the
EwokOS-only `free`, `uptime`, `df`, `mount`, `umount` tools are built against
`tests/shims/`, a small mock of the EwokOS sysinfo/VFS interfaces) and checks
option handling, formats, error paths, binary safety, `less` PTY interaction,
archive/ZIP/gzip interoperability (Python `zipfile`, `tarfile`, `gzip`) and
security checks (unsafe archive paths, CRC errors, unsupported methods):

```sh
make -C projects/clitools test
# or:
python3 projects/clitools/tests/run_tests.py
```

The suite contains 153 tests and also fails if any tool produces compiler
warnings. The EwokOS AArch64 cross-build is a separate check:

```sh
make -C projects/clitools ARCH=aarch64 HW=virt -j8
```

## Compatibility notes and limits

| Area | Behaviour |
| --- | --- |
| Links (`ln`) | EwokOS VFS has no hard/symbolic links; `ln` reports errors or copies regular files as a fallback. Archive extraction follows the same VFS rule: `tar` attempts `symlink()` and copies the target file when links are unsupported; `unzip` does not recreate symlinks (a symlink entry is extracted as a regular file containing its target path). |
| File timestamps (`touch`) | EwokOS libc `utime()` accepts updates without persisting them in the VFS; timestamp changes work on systems whose VFS implements them. |
| Disk capacity (`df`) | No total/free capacity API in EwokOS VFS; `df` reports Used bytes and inode counts. |
| Mount | `mount` lists the VFS table; mounting is done by device daemons. `umount` sends `DEV_CMD_UMOUNT`. |
| Clock setting (`date -s`) | Kernel has no clock-setting interface; `-s` fails with an explicit error. `TZ` follows EwokOS libc's simple POSIX `TZ` support. |
| `awk` / `bc` | Compact interpreters covering common scripting; see their source header comments and wiki for exact subsets. |
| Archive formats | `tar` writes ustar + GNU LongLink, `zip` supports deflate/stored entries (no ZIP64/encryption); `gzip` handles standard concatenated members. `zlib` (`-lz`) is required. |
| System-dependent tools | `free`, `uptime`, `df`, `mount`, `umount` use EwokOS-specific headers/syscalls; host tests use `tests/shims/`. |

## Notes for contributors

- Keep stdout/stderr diagnostics and exit status compatible with GNU/POSIX
  behaviour where practical; document EwokOS VFS/kernel limitations in the
  tool source header and README/wiki.
- Do not modify `system/basic/bin` or kernel sources; tools live only in this
  project.
- Add tests for new options and error paths; run both the host suite and the
  AArch64 cross build before committing.
