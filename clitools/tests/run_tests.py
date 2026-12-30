#!/usr/bin/env python3
"""Comprehensive host test-suite for projects/clitools.

Compiles every tool natively (EwokOS-only sysinfo/VFS tools are built against
tests/shims) and runs functional tests covering options, edge cases, error
handling and interoperability with standard formats.
"""
import atexit
import calendar
import errno
import fcntl
import gzip as pygzip
import io
import os
import pty
import re
import select
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import termios
import time
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHIMS = ROOT / "tests" / "shims"
CC = os.environ.get("CC", "cc")
BUILD = Path(tempfile.mkdtemp(prefix="clitools-tests-"))
SHIM_TOOLS = {"free", "uptime", "df", "mount", "umount"}
COMPILE_WARNINGS = []
atexit.register(shutil.rmtree, BUILD, ignore_errors=True)


def compile_all():
    tools = sorted(d.name for d in (ROOT / "tools").iterdir()
                   if d.is_dir() and (d / (d.name + ".c")).exists())
    for name in tools:
        src = ROOT / "tools" / name / (name + ".c")
        cmd = [CC, "-std=c99", "-Wall", "-Wextra", "-I", str(ROOT / "include")]
        if name in SHIM_TOOLS:
            cmd += ["-I", str(SHIMS), str(src), str(SHIMS / "shims.c")]
        else:
            cmd += [str(src)]
        cmd += ["-lz", "-o", str(BUILD / name)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError("compile failed for %s:\n%s" % (name, p.stderr))
        if p.stderr.strip():
            COMPILE_WARNINGS.append((name, p.stderr.strip()))
    return tools


def exe(name):
    return str(BUILD / name)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ct-%s-" % self._testMethodName[:20]))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def write(self, name, data, mode=None):
        p = self.tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            p.write_bytes(data)
        else:
            p.write_text(data)
        if mode is not None:
            p.chmod(mode)
        return p

    def read(self, name, binary=False):
        return (self.tmp / name).read_bytes() if binary else (self.tmp / name).read_text()

    def run_tool(self, tool, *args, input=None, cwd=None, env=None, binary=False, timeout=15):
        cmd = [exe(tool)] + [str(a) for a in args]
        e = os.environ.copy() if env is None else env
        kwargs = dict(capture_output=True, cwd=str(cwd or self.tmp), env=e, timeout=timeout)
        if input is not None:
            if binary:
                if isinstance(input, str):
                    input = input.encode()
            else:
                if isinstance(input, bytes):
                    input = input.decode()
            kwargs["input"] = input
        if not binary:
            kwargs["text"] = True
        return subprocess.run(cmd, **kwargs)


class CompileTest(unittest.TestCase):
    def test_all_tools_compile_warning_free(self):
        tools = compile_all()
        self.assertEqual(len(tools), 33)
        self.assertEqual(COMPILE_WARNINGS, [], "compiler warnings: %r" % (COMPILE_WARNINGS,))


class GenericOptionTest(Base):
    def test_version_all_tools(self):
        for name in sorted(p.name for p in BUILD.iterdir() if p.is_file()):
            p = self.run_tool(name, "--version")
            self.assertEqual(p.returncode, 0, "%s --version rc=%d stderr=%s" % (name, p.returncode, p.stderr))
            self.assertTrue(p.stdout.strip(), "%s --version no output" % name)

    def test_help_all_tools(self):
        for name in sorted(p.name for p in BUILD.iterdir() if p.is_file()):
            p = self.run_tool(name, "--help")
            self.assertEqual(p.returncode, 0, "%s --help rc=%d" % (name, p.returncode))
            self.assertTrue(p.stdout.strip(), "%s --help no output" % name)


class TeeTest(Base):
    def test_basic_and_multiple_files(self):
        p = self.run_tool("tee", "f1", "f2", input="hello\nworld\n")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "hello\nworld\n")
        self.assertEqual(self.read("f1"), "hello\nworld\n")
        self.assertEqual(self.read("f2"), "hello\nworld\n")

    def test_append(self):
        self.write("f", "old\n")
        p = self.run_tool("tee", "-a", "f", input="new\n")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.read("f"), "old\nnew\n")

    def test_append_long(self):
        self.write("f", "x\n")
        p = self.run_tool("tee", "--append", "f", input="y\n")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.read("f"), "x\ny\n")

    def test_binary_safe(self):
        data = bytes(range(256)) + b"\x00\xff\n"
        p = self.run_tool("tee", "bin", input=data, binary=True)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, data)
        self.assertEqual((self.tmp / "bin").read_bytes(), data)

    def test_no_files_passthrough(self):
        p = self.run_tool("tee", input="abc\n")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "abc\n")


class CommTest(Base):
    def setUp(self):
        super().setUp()
        self.write("a", "apple\nbanana\ncherry\n")
        self.write("b", "banana\ncherry\ndate\n")

    def test_default(self):
        p = self.run_tool("comm", "a", "b")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "apple\n\t\tbanana\n\t\tcherry\n\tdate\n")

    def test_suppress_columns(self):
        self.assertEqual(self.run_tool("comm", "-12", "a", "b").stdout, "banana\ncherry\n")
        self.assertEqual(self.run_tool("comm", "-13", "a", "b").stdout, "date\n")
        self.assertEqual(self.run_tool("comm", "-23", "a", "b").stdout, "apple\n")
        self.assertEqual(self.run_tool("comm", "-3", "a", "b").stdout, "apple\n\tdate\n")

    def test_output_delimiter(self):
        p = self.run_tool("comm", "--output-delimiter=|", "a", "b")
        self.assertEqual(p.stdout, "apple\n||banana\n||cherry\n|date\n")
        p2 = self.run_tool("comm", "--output-delimiter", ":", "a", "b")
        self.assertEqual(p2.stdout, "apple\n::banana\n::cherry\n:date\n")

    def test_empty_file(self):
        self.write("e", "")
        p = self.run_tool("comm", "a", "e")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "apple\nbanana\ncherry\n")

    def test_missing_file(self):
        p = self.run_tool("comm", "no_such", "b")
        self.assertNotEqual(p.returncode, 0)


class UniqTest(Base):
    def test_basic(self):
        p = self.run_tool("uniq", input="a\na\nb\nc\nc\nc\nd\n")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "a\nb\nc\nd\n")

    def test_count(self):
        p = self.run_tool("uniq", "-c", input="a\na\nb\nc\nc\nc\nd\n")
        self.assertEqual(p.stdout, "      2 a\n      1 b\n      3 c\n      1 d\n")

    def test_repeated_unique_all(self):
        data = "a\na\nb\nc\nc\nc\nd\n"
        self.assertEqual(self.run_tool("uniq", "-d", input=data).stdout, "a\nc\n")
        self.assertEqual(self.run_tool("uniq", "-u", input=data).stdout, "b\nd\n")
        self.assertEqual(self.run_tool("uniq", "-D", input=data).stdout, "a\na\nc\nc\nc\n")

    def test_ignore_case(self):
        p = self.run_tool("uniq", "-i", input="A\na\nB\n")
        self.assertEqual(p.stdout, "A\nB\n")

    def test_skip_fields_chars_width(self):
        data = "x a 1\ny a 1\nz b 2\n"
        self.assertEqual(self.run_tool("uniq", "-f", "1", input=data).stdout, "x a 1\nz b 2\n")
        data2 = "1 same\n2 same\n3 diff\n"
        self.assertEqual(self.run_tool("uniq", "-s", "1", input=data2).stdout, "1 same\n3 diff\n")
        self.assertEqual(self.run_tool("uniq", "-w", "1", input="aa\nab\n").stdout, "aa\n")
        self.assertEqual(self.run_tool("uniq", "--skip-fields=1", input=data).stdout, "x a 1\nz b 2\n")
        self.assertEqual(self.run_tool("uniq", "-s1", input=data2).stdout, "1 same\n3 diff\n")

    def test_files(self):
        self.write("in.txt", "a\na\nb\n")
        p = self.run_tool("uniq", "in.txt", "out.txt")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "")
        self.assertEqual(self.read("out.txt"), "a\nb\n")

    def test_missing_file(self):
        self.assertNotEqual(self.run_tool("uniq", "missing").returncode, 0)


class CutTest(Base):
    def test_char_and_byte(self):
        p = self.run_tool("cut", "-c1-3", input="abcdef\n123456\n")
        self.assertEqual(p.stdout, "abc\n123\n")
        p = self.run_tool("cut", "-b2,4", input="abcdef\n123456\n")
        self.assertEqual(p.stdout, "bd\n24\n")
        p = self.run_tool("cut", "-c2-", input="abcd\n")
        self.assertEqual(p.stdout, "bcd\n")
        p = self.run_tool("cut", "-c-2", input="abcd\n")
        self.assertEqual(p.stdout, "ab\n")
        p = self.run_tool("cut", "-c2", input="abcd\n")
        self.assertEqual(p.stdout, "b\n")

    def test_fields_delimiter(self):
        data = "a:b:c:d\n1:2:3:4\n"
        self.assertEqual(self.run_tool("cut", "-d:", "-f1,3", input=data).stdout, "a:c\n1:3\n")
        self.assertEqual(self.run_tool("cut", "-d:", "-f2-", input=data).stdout, "b:c:d\n2:3:4\n")
        self.assertEqual(self.run_tool("cut", "-d:", "-f-2", input=data).stdout, "a:b\n1:2\n")
        self.assertEqual(self.run_tool("cut", "-d", ":", "-f2", input=data).stdout, "b\n2\n")
        self.assertEqual(self.run_tool("cut", "-d:", "-f1,3", "--output-delimiter=,", input=data).stdout, "a,c\n1,3\n")
        self.assertEqual(self.run_tool("cut", "-d:", "-s", "-f2", input="a:b\nnodelim\n").stdout, "b\n")
        self.assertEqual(self.run_tool("cut", "-d:", "-f2", input="nodelim\n").stdout, "nodelim\n")

    def test_complement(self):
        self.assertEqual(self.run_tool("cut", "-c1,3", "--complement", input="abcd\n").stdout, "bd\n")
        self.assertEqual(self.run_tool("cut", "-d:", "-f1", "--complement", input="a:b:c\n").stdout, "b:c\n")

    def test_invalid(self):
        self.assertNotEqual(self.run_tool("cut").returncode, 0)
        self.assertNotEqual(self.run_tool("cut", "-f0", input="a\n").returncode, 0)


class TrTest(Base):
    def test_translate(self):
        p = self.run_tool("tr", "a-z", "A-Z", input="Hello, World!\n")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "HELLO, WORLD!\n")
        self.assertEqual(self.run_tool("tr", "0-9", "a-j", input="123").stdout, "bcd")
        self.assertEqual(self.run_tool("tr", "abc", "x", input="abc").stdout, "xxx")
        self.assertEqual(self.run_tool("tr", "-t", "abc", "x", input="abc").stdout, "xbc")

    def test_delete(self):
        self.assertEqual(self.run_tool("tr", "-d", "0-9", input="a1b2c3\n").stdout, "abc\n")
        self.assertEqual(self.run_tool("tr", "-d", "[:digit:]", input="x1y2\n").stdout, "xy\n")

    def test_squeeze(self):
        self.assertEqual(self.run_tool("tr", "-s", " ", input="a   b    c\n").stdout, "a b c\n")
        self.assertEqual(self.run_tool("tr", "-s", "a", input="baaaac\n").stdout, "bac\n")

    def test_complement(self):
        self.assertEqual(self.run_tool("tr", "-c", "a-z", "*", input="ab12").stdout, "ab**")
        self.assertEqual(self.run_tool("tr", "-Cd", "a-z", input="ab12").stdout, "ab")

    def test_classes(self):
        self.assertEqual(self.run_tool("tr", "[:lower:]", "[:upper:]", input="abcXYZ\n").stdout, "ABCXYZ\n")

    def test_escapes(self):
        self.assertEqual(self.run_tool("tr", "\\n", " ", input="a\nb\n").stdout, "a b ")
        self.assertEqual(self.run_tool("tr", "\\101\\102", "xy", input="AB").stdout, "xy")


class PrintfTest(Base):
    def test_basic(self):
        p = self.run_tool("printf", "%s\n", "hello")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "hello\n")
        p = self.run_tool("printf", "%05d %.2f [%s] %x %o %%\n", 7, 3.14159, "hi", 255, 8)
        self.assertEqual(p.stdout, "00007 3.14 [hi] ff 10 %\n")

    def test_reuse_and_missing(self):
        self.assertEqual(self.run_tool("printf", "%s-%s\n", "a", "b", "c", "d").stdout, "a-b\nc-d\n")
        self.assertEqual(self.run_tool("printf", "%s:%d\n", "x").stdout, "x:0\n")

    def test_width_precision_star(self):
        self.assertEqual(self.run_tool("printf", "%*d|%-5s|\n", 4, 9, "hi").stdout, "   9|hi   |\n")
        self.assertEqual(self.run_tool("printf", "%.3s\n", "abcdef").stdout, "abc\n")

    def test_escapes_and_b(self):
        self.assertEqual(self.run_tool("printf", "a\\tb\\n").stdout, "a\tb\n")
        self.assertEqual(self.run_tool("printf", "%b\n", "a\\tb").stdout, "a\tb\n")
        self.assertEqual(self.run_tool("printf", "%b", "x\\101y\\n").stdout, "xAy\n")
        self.assertEqual(self.run_tool("printf", "\\x41\\101").stdout, "AA")

    def test_c_and_types(self):
        self.assertEqual(self.run_tool("printf", "%c", 65).stdout, "6")
        self.assertEqual(self.run_tool("printf", "%c", "hello").stdout, "h")
        self.assertEqual(self.run_tool("printf", "%d %i %u %X %e %g\n", -5, 5, 7, 255, 1.5, 2.5).stdout,
                         "-5 5 7 FF 1.500000e+00 2.5\n")
        self.assertEqual(self.run_tool("printf", "%+d %#x\n", 5, 255).stdout, "+5 0xff\n")

    def test_no_args(self):
        self.assertEqual(self.run_tool("printf", "plain\n").stdout, "plain\n")


class ExprTest(Base):
    def test_arithmetic(self):
        self.assertEqual(self.run_tool("expr", "1", "+", "2").stdout, "3\n")
        self.assertEqual(self.run_tool("expr", "2", "+", "3", "*", "4").stdout, "14\n")
        self.assertEqual(self.run_tool("expr", "(", "2", "+", "3", ")", "*", "4").stdout, "20\n")
        self.assertEqual(self.run_tool("expr", "7", "/", "2").stdout, "3\n")
        self.assertEqual(self.run_tool("expr", "7", "%", "3").stdout, "1\n")
        self.assertEqual(self.run_tool("expr", "10", "-", "3", "-", "2").stdout, "5\n")

    def test_compare_logic(self):
        self.assertEqual(self.run_tool("expr", "3", ">", "2").stdout, "1\n")
        self.assertEqual(self.run_tool("expr", "abc", "=", "abc").stdout, "1\n")
        self.assertEqual(self.run_tool("expr", "abc", "!=", "def").stdout, "1\n")
        self.assertEqual(self.run_tool("expr", "0", "|", "5").stdout, "5\n")
        self.assertEqual(self.run_tool("expr", "3", "&", "2").stdout, "3\n")
        self.assertEqual(self.run_tool("expr", "0", "&", "2").stdout, "0\n")
        self.assertEqual(self.run_tool("expr", "0", "|", "0").returncode, 1)

    def test_string_functions(self):
        self.assertEqual(self.run_tool("expr", "length", "abcdef").stdout, "6\n")
        self.assertEqual(self.run_tool("expr", "substr", "abcdef", "2", "3").stdout, "bcd\n")
        self.assertEqual(self.run_tool("expr", "index", "abcdef", "cd").stdout, "3\n")
        self.assertEqual(self.run_tool("expr", "index", "abcdef", "xy").stdout, "0\n")
        self.assertEqual(self.run_tool("expr", "match", "abc123", "[0-9][0-9]*").stdout, "3\n")
        self.assertEqual(self.run_tool("expr", "abc123", ":", "[0-9][0-9]*").stdout, "3\n")
        self.assertEqual(self.run_tool("expr", "abc123", ":", "xyz").stdout, "0\n")
        self.assertEqual(self.run_tool("expr", "abc123", ":", "a\\(b\\)c").stdout, "1\n")

    def test_exit_status(self):
        self.assertEqual(self.run_tool("expr", "0").returncode, 1)
        self.assertEqual(self.run_tool("expr", "abc").returncode, 0)
        self.assertEqual(self.run_tool("expr", "1", "+").returncode, 2)
        self.assertEqual(self.run_tool("expr", "1", "/", "0").returncode, 2)
        self.assertEqual(self.run_tool("expr").returncode, 2)


class SortTest(Base):
    def test_basic_reverse_unique(self):
        data = "pear\napple\nbanana\napple\n"
        self.assertEqual(self.run_tool("sort", input=data).stdout, "apple\napple\nbanana\npear\n")
        self.assertEqual(self.run_tool("sort", "-r", input=data).stdout, "pear\nbanana\napple\napple\n")
        self.assertEqual(self.run_tool("sort", "-u", input=data).stdout, "apple\nbanana\npear\n")

    def test_numeric(self):
        data = "10\n2\n1\n-3\n"
        self.assertEqual(self.run_tool("sort", "-n", input=data).stdout, "-3\n1\n2\n10\n")
        self.assertEqual(self.run_tool("sort", "-nr", input=data).stdout, "10\n2\n1\n-3\n")
        self.assertEqual(self.run_tool("sort", "-n", input="1.5\n1.10\n").stdout, "1.10\n1.5\n")

    def test_fold_blanks(self):
        self.assertEqual(self.run_tool("sort", "-f", input="b\nA\na\nB\n").stdout, "A\na\nB\nb\n")
        self.assertEqual(self.run_tool("sort", "-b", input="  b\na\n  a\n").stdout, "  a\na\n  b\n")

    def test_keys_and_delimiter(self):
        data = "b:2\na:3\nc:1\n"
        self.assertEqual(self.run_tool("sort", "-t:", "-k2,2n", input=data).stdout, "c:1\nb:2\na:3\n")
        self.assertEqual(self.run_tool("sort", "-t", ":", "-k1,1r", input=data).stdout, "c:1\nb:2\na:3\n")
        self.assertEqual(self.run_tool("sort", "-k2", input="x 2\ny 1\n").stdout, "y 1\nx 2\n")

    def test_output_check_merge(self):
        self.write("in", "b\na\n")
        p = self.run_tool("sort", "-o", "out", "in")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.read("out"), "a\nb\n")
        self.assertEqual(self.run_tool("sort", "-c", "out").returncode, 0)
        self.assertEqual(self.run_tool("sort", "-C", "in").returncode, 1)
        self.write("m1", "a\nc\n")
        self.write("m2", "b\nd\n")
        self.assertEqual(self.run_tool("sort", "-m", "m1", "m2").stdout, "a\nb\nc\nd\n")

    def test_nul_output(self):
        p = self.run_tool("sort", "-z", input=b"b\0a\0", binary=True)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, b"a\0b\0")

    def test_missing_file(self):
        self.assertNotEqual(self.run_tool("sort", "missing").returncode, 0)


class DiffTest(Base):
    def setUp(self):
        super().setUp()
        self.write("a", "a\nb\nc\n")
        self.write("b", "a\nx\nc\n")

    def test_identical_and_brief(self):
        self.write("same", "a\nb\nc\n")
        p = self.run_tool("diff", "a", "same")
        self.assertEqual((p.returncode, p.stdout), (0, ""))
        p = self.run_tool("diff", "-s", "a", "same")
        self.assertEqual(p.returncode, 0)
        self.assertIn("identical", p.stdout)
        p = self.run_tool("diff", "-q", "a", "b")
        self.assertEqual(p.returncode, 1)
        self.assertIn("differ", p.stdout)

    def test_normal(self):
        p = self.run_tool("diff", "a", "b")
        self.assertEqual(p.returncode, 1)
        self.assertIn("2c2", p.stdout)
        self.assertIn("< b", p.stdout)
        self.assertIn("> x", p.stdout)
        self.assertEqual(self.run_tool("diff", "b", "a").stdout.count("2c2"), 1)

    def test_unified(self):
        p = self.run_tool("diff", "-u", "a", "b")
        self.assertEqual(p.returncode, 1)
        self.assertIn("---", p.stdout)
        self.assertIn("+++", p.stdout)
        self.assertIn("@@ -1,3 +1,3 @@", p.stdout)
        self.assertIn("\n-b\n+x\n", p.stdout)
        p1 = self.run_tool("diff", "-U", "1", "a", "b")
        self.assertIn("@@ -1,3 +1,3 @@", p1.stdout)

    def test_context_and_label(self):
        p = self.run_tool("diff", "-c", "a", "b")
        self.assertEqual(p.returncode, 1)
        self.assertIn("***", p.stdout)
        self.assertIn("---", p.stdout)
        self.assertIn("! b", p.stdout)
        self.assertIn("! x", p.stdout)
        p2 = self.run_tool("diff", "-u", "--label", "LEFT", "--label", "RIGHT", "a", "b")
        self.assertIn("--- LEFT", p2.stdout)
        self.assertIn("+++ RIGHT", p2.stdout)

    def test_ignore_options(self):
        self.write("c", "A\nb\nc\n")
        self.assertEqual(self.run_tool("diff", "-i", "a", "c").returncode, 0)
        self.write("d", "a  b\nc\n")
        self.write("e", "a b\nc\n")
        self.assertEqual(self.run_tool("diff", "-w", "d", "e").returncode, 0)
        self.assertEqual(self.run_tool("diff", "-b", "d", "e").returncode, 0)
        self.write("f", "a\n\nb\n")
        self.write("g", "a\nb\n")
        self.assertEqual(self.run_tool("diff", "-B", "f", "g").returncode, 0)

    def test_added_removed_lines(self):
        self.write("x", "a\nb\n")
        self.write("y", "a\nb\nc\n")
        p = self.run_tool("diff", "-u", "x", "y")
        self.assertIn("+c", p.stdout)
        self.assertNotIn("-b", p.stdout)

    def test_missing_file(self):
        self.assertNotEqual(self.run_tool("diff", "a", "missing").returncode, 0)


class XargsTest(Base):
    def test_default_echo(self):
        p = self.run_tool("xargs", "/bin/echo", input="a b\nc\n")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "a b c\n")

    def test_max_args(self):
        p = self.run_tool("xargs", "-n", "2", "/bin/echo", input="a b c d\n")
        self.assertEqual(p.stdout, "a b\nc d\n")
        p = self.run_tool("xargs", "-n2", "/bin/echo", input="a b c\n")
        self.assertEqual(p.stdout, "a b\nc\n")

    def test_max_lines(self):
        p = self.run_tool("xargs", "-L", "2", "/bin/echo", input="a\nb\nc\nd\n")
        self.assertEqual(p.stdout, "a b\nc d\n")

    def test_replace(self):
        p = self.run_tool("xargs", "-I", "{}", "/bin/echo", "item:{}:{}", input="x\ny\n")
        self.assertEqual(p.stdout, "item:x:x\nitem:y:y\n")
        p = self.run_tool("xargs", "-i", "/bin/echo", "one:{}", input="a b\n")
        self.assertEqual(p.stdout, "one:a b\n")

    def test_null_and_delimiter(self):
        p = self.run_tool("xargs", "-0", "/bin/echo", input=b"a b\x00c\nd\x00", binary=True)
        self.assertEqual(p.stdout, b"a b c\nd\n")
        p = self.run_tool("xargs", "-d", ",", "/bin/echo", input="a,b,c")
        self.assertEqual(p.stdout, "a b c\n")
        p = self.run_tool("xargs", "-d,", "/bin/echo", input="x,y")
        self.assertEqual(p.stdout, "x y\n")

    def test_quotes(self):
        p = self.run_tool("xargs", "/bin/echo", input="\"a b\" c\n")
        self.assertEqual(p.stdout, "a b c\n")

    def test_no_run_if_empty(self):
        p = self.run_tool("xargs", "-r", "/bin/echo", input="")
        self.assertEqual((p.returncode, p.stdout), (0, ""))
        p = self.run_tool("xargs", "-r", "/bin/echo", input="   \n")
        self.assertEqual((p.returncode, p.stdout), (0, ""))

    def test_verbose_and_failure(self):
        p = self.run_tool("xargs", "-t", "/bin/echo", input="a\n")
        self.assertEqual(p.returncode, 0)
        self.assertIn("echo", p.stderr)
        p = self.run_tool("xargs", "no_such_cmd_xyz", input="a\n")
        self.assertNotEqual(p.returncode, 0)

class LessTest(Base):
    def test_non_tty_passthrough(self):
        self.write("f", "line1\nline2\nline3\n")
        p = self.run_tool("less", "f")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "line1\nline2\nline3\n")
        p = self.run_tool("less", input="a\nb\n")
        self.assertEqual(p.stdout, "a\nb\n")

    def test_line_numbers_non_tty(self):
        self.write("f", "a\nb\n")
        p = self.run_tool("less", "-N", "f")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "     1  a\n     2  b\n")

    def test_plus_command_passthrough(self):
        self.write("f", "a\nb\nc\n")
        p = self.run_tool("less", "+2", "f")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "a\nb\nc\n")

    def test_missing_file(self):
        p = self.run_tool("less", "no_such_file")
        self.assertNotEqual(p.returncode, 0)

    def _pty_run(self, args, sends, timeout=5):
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 10, 60, 0, 0))
        env = os.environ.copy()
        env["LINES"] = "10"
        env["COLUMNS"] = "60"
        env["TERM"] = "xterm"
        proc = subprocess.Popen([exe("less")] + [str(a) for a in args],
                                stdin=slave, stdout=slave, stderr=slave, cwd=str(self.tmp),
                                env=env, close_fds=True)
        os.close(slave)
        out = bytearray()
        def drain(sec):
            end = time.time() + sec
            while time.time() < end:
                r, _, _ = select.select([master], [], [], 0.05)
                if r:
                    try:
                        data = os.read(master, 4096)
                    except OSError:
                        return False
                    if not data:
                        return False
                    out.extend(data)
            return True
        try:
            drain(0.4)
            for keys, wait in sends:
                if keys:
                    os.write(master, keys)
                drain(wait)
            end = time.time() + timeout
            while proc.poll() is None and time.time() < end:
                drain(0.1)
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=2)
            drain(0.1)
            return bytes(out), proc.returncode
        finally:
            try:
                os.close(master)
            except OSError:
                pass
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def test_pty_paging_search_quit(self):
        lines = "".join("line%02d\n" % i for i in range(1, 41))
        self.write("f", lines)
        data, rc = self._pty_run(["f"], [(b" ", 0.3), (b"/", 0.1), (b"line35\n", 0.4), (b"q", 0.3)])
        self.assertEqual(rc, 0)
        text = data.decode("utf-8", "replace")
        self.assertIn("line01", text)
        self.assertIn("line35", text)

    def test_pty_initial_search(self):
        lines = "".join("row%02d\n" % i for i in range(1, 31))
        self.write("f", lines)
        data, rc = self._pty_run(["+20", "f"], [(b"q", 0.3)])
        self.assertEqual(rc, 0)
        text = data.decode("utf-8", "replace")
        self.assertIn("row20", text)

    def test_pty_quit_if_fits(self):
        self.write("f", "one\ntwo\n")
        data, rc = self._pty_run(["-F", "f"], [], timeout=2)
        self.assertEqual(rc, 0)
        self.assertIn("one", data.decode("utf-8", "replace"))


class SedTest(Base):
    def test_substitute_basic(self):
        p = self.run_tool("sed", "s/foo/FOO/", input="foo bar\nfoo baz\n")
        self.assertEqual(p.stdout, "FOO bar\nFOO baz\n")
        p = self.run_tool("sed", "s/o/0/g", input="foo bar\n")
        self.assertEqual(p.stdout, "f00 bar\n")
        p = self.run_tool("sed", "s|foo|bar|", input="foo\n")
        self.assertEqual(p.stdout, "bar\n")

    def test_sub_flags(self):
        p = self.run_tool("sed", "-n", "s/a/b/p", input="a\n")
        self.assertEqual(p.stdout, "b\n")
        p = self.run_tool("sed", "s/a/b/I", input="A a\n")
        self.assertEqual(p.stdout, "b a\n")
        p = self.run_tool("sed", "s/a/b/Ig", input="A a\n")
        self.assertEqual(p.stdout, "b b\n")
        p = self.run_tool("sed", "-E", "s/([a-z]+) ([a-z]+)/\\2 \\1/", input="hello world\n")
        self.assertEqual(p.stdout, "world hello\n")
        p = self.run_tool("sed", "s/[0-9]*/X/", input="abc\n")
        self.assertEqual(p.stdout, "Xabc\n")
        p = self.run_tool("sed", "s/b/[&]/", input="abc\n")
        self.assertEqual(p.stdout, "a[b]c\n")

    def test_addresses(self):
        data = "one\ntwo\nthree\nfour\n"
        self.assertEqual(self.run_tool("sed", "-n", "2p", input=data).stdout, "two\n")
        self.assertEqual(self.run_tool("sed", "-n", "$p", input=data).stdout, "four\n")
        self.assertEqual(self.run_tool("sed", "-n", "2,3p", input=data).stdout, "two\nthree\n")
        self.assertEqual(self.run_tool("sed", "-n", "/two/,/three/p", input=data).stdout, "two\nthree\n")
        self.assertEqual(self.run_tool("sed", "2d", input=data).stdout, "one\nthree\nfour\n")
        self.assertEqual(self.run_tool("sed", "-n", "2!p", input=data).stdout, "one\nthree\nfour\n")

    def test_commands(self):
        data = "a\nb\nc\n"
        self.assertEqual(self.run_tool("sed", "-n", "=", input=data).stdout, "1\n2\n3\n")
        self.assertEqual(self.run_tool("sed", "2q", input=data).stdout, "a\nb\n")
        self.assertEqual(self.run_tool("sed", "-n", "n;p", input=data).stdout, "b\n")
        self.assertEqual(self.run_tool("sed", "N;s/\\n/+/", input=data).stdout, "a+b\nc\n")
        self.assertEqual(self.run_tool("sed", "1h;2G", input=data).stdout, "a\nb\na\nc\n")
        self.assertEqual(self.run_tool("sed", "y/abc/xyz/", input=data).stdout, "x\ny\nz\n")
        self.assertEqual(self.run_tool("sed", "2i HEAD", input=data).stdout, "a\nHEAD\nb\nc\n")
        self.assertEqual(self.run_tool("sed", "2a TAIL", input=data).stdout, "a\nb\nTAIL\nc\n")
        self.assertEqual(self.run_tool("sed", "2c CHANGE", input=data).stdout, "a\nCHANGE\nc\n")

    def test_multiple_scripts_and_file(self):
        self.write("script.sed", "s/a/A/\ns/b/B/\n")
        p = self.run_tool("sed", "-f", "script.sed", input="ab\n")
        self.assertEqual(p.stdout, "AB\n")
        p = self.run_tool("sed", "-e", "s/a/A/", "-e", "s/b/B/", input="ab\n")
        self.assertEqual(p.stdout, "AB\n")

    def test_in_place(self):
        self.write("f", "foo\nbar\n")
        p = self.run_tool("sed", "-i", "s/o/0/g", "f")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.read("f"), "f00\nbar\n")
        self.write("f", "abc\n")
        p = self.run_tool("sed", "-i.bak", "s/a/x/", "f")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.read("f"), "xbc\n")
        self.assertEqual(self.read("f.bak"), "abc\n")

    def test_file_inputs_and_comments(self):
        self.write("f", "a\nb\n")
        p = self.run_tool("sed", "-n", "2p", "f")
        self.assertEqual(p.stdout, "b\n")
        p = self.run_tool("sed", "# comment\ns/a/A/", input="a\n")
        self.assertEqual(p.stdout, "A\n")


class AwkTest(Base):
    def test_fields_and_vars(self):
        p = self.run_tool("awk", "{print $2, $1}", input="a 1\nb 2\n")
        self.assertEqual(p.stdout, "1 a\n2 b\n")
        p = self.run_tool("awk", "{print NR \":\" $0}", input="a\nb\n")
        self.assertEqual(p.stdout, "1:a\n2:b\n")
        p = self.run_tool("awk", "-F:", "-v", "n=5", "BEGIN{print n} {print NF, $2}", input="a:b:c\n")
        self.assertEqual(p.stdout, "5\n3 b\n")

    def test_patterns_ranges_begin_end(self):
        data = "a 1\nb 2\nc 3\nd 4\n"
        self.assertEqual(self.run_tool("awk", "/b/", input=data).stdout, "b 2\n")
        self.assertEqual(self.run_tool("awk", "$2 > 2", input=data).stdout, "c 3\nd 4\n")
        self.assertEqual(self.run_tool("awk", "/b/,/c/", input=data).stdout, "b 2\nc 3\n")
        self.assertEqual(self.run_tool("awk", "NR==2", input=data).stdout, "b 2\n")
        self.assertEqual(self.run_tool("awk", "BEGIN{print \"start\"} {s=s $1} END{print s}", input=data).stdout,
                         "start\nabcd\n")

    def test_arithmetic_compare_logic(self):
        p = self.run_tool("awk", "BEGIN{print 1+2, 7/2, 7%3, 2^3, (2+3)*4}")
        self.assertEqual(p.stdout, "3 3.5 1 8 20\n")
        p = self.run_tool("awk", "BEGIN{print (3>2 && 2<1), (0 || 5), !0, (1?\"y\":\"n\")}")
        self.assertEqual(p.stdout, "0 1 1 y\n")

    def test_control_flow_and_functions(self):
        prog = "BEGIN{for(i=1;i<=3;i++) print i} BEGIN{x=0; while(x<2){print x; x++}}"
        self.assertEqual(self.run_tool("awk", prog).stdout, "1\n2\n3\n0\n1\n")
        prog = "BEGIN{for(i=0;i<5;i++){if(i==2)continue; if(i==4)break; print i}}"
        self.assertEqual(self.run_tool("awk", prog).stdout, "0\n1\n3\n")
        prog = "function fib(n){if(n<2)return n; return fib(n-1)+fib(n-2)} BEGIN{print fib(10)}"
        self.assertEqual(self.run_tool("awk", prog).stdout, "55\n")

    def test_arrays_and_builtins(self):
        p = self.run_tool("awk", "BEGIN{s=\"hello world\"; print length(s), substr(s,2,4), index(s,\"world\"); print toupper(s), tolower(\"ABC\")}")
        self.assertEqual(p.stdout, "11 ello 7\nHELLO WORLD abc\n")
        p = self.run_tool("awk", "BEGIN{n=split(\"a,b,c\",a,\",\"); print n,a[1],a[3]; for(k in a) c++; print c}")
        self.assertEqual(p.stdout, "3 a c\n3\n")
        p = self.run_tool("awk", "BEGIN{a[\"x\"]=1; if(\"x\" in a) print \"yes\"; delete a[\"x\"]; if(!(\"x\" in a)) print \"gone\"}")
        self.assertEqual(p.stdout, "yes\ngone\n")
        p = self.run_tool("awk", "BEGIN{s=\"foo bar foo\"; print gsub(/foo/,\"x\",s), s; t=\"ab\"; print sub(/a/,\"X\",t), t}")
        self.assertEqual(p.stdout, "2 x bar x\n1 Xb\n")
        p = self.run_tool("awk", "BEGIN{if(match(\"abc123\", /[0-9]+/)) print RSTART, RLENGTH}")
        self.assertEqual(p.stdout, "4 3\n")

    def test_printf_and_sprintf(self):
        p = self.run_tool("awk", "BEGIN{printf \"%05d %.2f [%s]\\n\", 7, 3.14159, \"hi\"}")
        self.assertEqual(p.stdout, "00007 3.14 [hi]\n")
        p = self.run_tool("awk", "BEGIN{s=sprintf(\"%s=%d\", \"x\", 5); print s}")
        self.assertEqual(p.stdout, "x=5\n")

    def test_fields_assignment_nf_redirection(self):
        p = self.run_tool("awk", "BEGIN{OFS=\"|\"} {$2=\"X\"; print}", input="a b c\n")
        self.assertEqual(p.stdout, "a|X|c\n")
        p = self.run_tool("awk", "{NF=2; print}", input="a b c d\n")
        self.assertEqual(p.stdout, "a b\n")
        self.write("out", "")
        p = self.run_tool("awk", "BEGIN{print \"hi\" > \"out\"; print \"there\" >> \"out\"}")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.read("out"), "hi\nthere\n")

    def test_script_file_and_next_exit(self):
        self.write("p.awk", "{ if ($1 == \"skip\") next; print $0 }")
        p = self.run_tool("awk", "-f", "p.awk", input="keep\nskip\nkeep2\n")
        self.assertEqual(p.stdout, "keep\nkeep2\n")
        p = self.run_tool("awk", "{print; if(NR==2) exit 3} END{print \"end\"}", input="a\nb\nc\n")
        self.assertEqual((p.returncode, p.stdout), (3, "a\nb\nend\n"))

    def test_multiple_files_fnr(self):
        self.write("f1", "a\n")
        self.write("f2", "b\n")
        p = self.run_tool("awk", "{print FILENAME, NR, FNR, $0}", "f1", "f2")
        self.assertIn("f1 1 1 a", p.stdout)
        self.assertIn("f2 2 1 b", p.stdout)

    def test_missing_file_and_syntax_error(self):
        p = self.run_tool("awk", "{print}", "no_such_file")
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("awk", "BEGIN{")
        self.assertNotEqual(p.returncode, 0)


class BcTest(Base):
    def test_arithmetic_and_scale(self):
        p = self.run_tool("bc", input="1+2\n3*4\n")
        self.assertEqual(p.stdout, "3\n12\n")
        p = self.run_tool("bc", input="scale=2\n1/2\n")
        self.assertEqual(p.stdout, ".50\n")
        p = self.run_tool("bc", input="scale=0\n1.5*1.5\nscale=2\n1.5*1.5\n")
        self.assertEqual(p.stdout, "2.2\n2.25\n")
        p = self.run_tool("bc", input="scale=0\n7%3\nscale=2\n7%3\nscale=0\n-7%3\n")
        self.assertEqual(p.stdout, "1\n.01\n-1\n")
        p = self.run_tool("bc", input="2^10\nscale=2\n2^3\nscale=0\n1.5^2\n")
        self.assertEqual(p.stdout, "1024\n8\n2.2\n")

    def test_variables_and_increment(self):
        p = self.run_tool("bc", input="x=5\n(x=5)\nx\nx+=3\nx\nx++\n++x\n")
        self.assertEqual(p.stdout, "5\n5\n8\n8\n10\n")
        p = self.run_tool("bc", input="a=1\nb=2\na<b\na+=2\na\n")
        self.assertEqual(p.stdout, "1\n3\n")

    def test_bases_and_builtins(self):
        self.assertEqual(self.run_tool("bc", input="obase=16\n255\n").stdout, "FF\n")
        self.assertEqual(self.run_tool("bc", input="ibase=16\nFF\n").stdout, "255\n")
        self.assertEqual(self.run_tool("bc", input="length(123.45)\n").stdout, "5\n")
        self.assertEqual(self.run_tool("bc", input="scale=4\nsqrt(2)\n").stdout, "1.4142\n")
        self.assertEqual(self.run_tool("bc", input="scale(1.23)\n").stdout, "2\n")
        self.assertEqual(self.run_tool("bc", input="scale=3\n1/2\nscale\nibase\nobase\n").stdout, ".500\n3\n10\n10\n")

    def test_control_flow_and_functions(self):
        p = self.run_tool("bc", input="i=0\nwhile (i<3) { print i; i+=1 }\nprint \"\\n\"\n")
        self.assertEqual(p.stdout, "012\n")
        p = self.run_tool("bc", input="for (i=0; i<3; i++) { print i }\nprint \"\\n\"\n")
        self.assertEqual(p.stdout, "012\n")
        p = self.run_tool("bc", input="define fact(n) { if (n<=1) return 1; return n*fact(n-1) }\nfact(5)\n")
        self.assertEqual(p.stdout, "120\n")
        p = self.run_tool("bc", input="for (i=0; i<5; i++) { if (i==2) continue; if (i==4) break; print i }\nprint \"\\n\"\n")
        self.assertEqual(p.stdout, "013\n")

    def test_arrays_strings_print(self):
        p = self.run_tool("bc", input="a[1]=10\na[2]=20\na[1]+a[2]\n")
        self.assertEqual(p.stdout, "30\n")
        p = self.run_tool("bc", input="x=\"hello\"\nx\nprint x, \"!\\n\"\n")
        self.assertEqual(p.stdout, "hello\nhello!\n")
        p = self.run_tool("bc", input="print 1+2, \" x\\n\"\n")
        self.assertEqual(p.stdout, "3 x\n")

    def test_files_comments_errors(self):
        self.write("prog.bc", "/* comment */\nscale=2\n10/4\n")
        p = self.run_tool("bc", "prog.bc")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "2.50\n")
        p = self.run_tool("bc", input="1+\n")
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("bc", input="quit\n1+1\n")
        self.assertEqual(p.stdout, "")


class LnTest(Base):
    def test_hard_link(self):
        a = self.write("a", "hello\n")
        p = self.run_tool("ln", "a", "b")
        self.assertEqual(p.returncode, 0)
        b = self.tmp / "b"
        self.assertEqual(b.read_text(), "hello\n")
        self.assertEqual(os.stat(a).st_ino, os.stat(b).st_ino)
        b.write_text("changed\n")
        self.assertEqual(a.read_text(), "changed\n")

    def test_symbolic_link(self):
        self.write("a", "data\n")
        p = self.run_tool("ln", "-s", "a", "c")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "c").is_symlink())
        self.assertEqual(os.readlink(self.tmp / "c"), "a")
        self.assertEqual((self.tmp / "c").read_text(), "data\n")

    def test_force_and_verbose(self):
        self.write("a", "A\n")
        self.write("b", "old\n")
        p = self.run_tool("ln", "-fv", "a", "b")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "b").read_text(), "A\n")
        self.assertEqual(os.stat(self.tmp / "a").st_ino, os.stat(self.tmp / "b").st_ino)
        self.assertIn("'b' -> 'a'", p.stdout)
        self.write("c", "old\n")
        p = self.run_tool("ln", "-sf", "a", "c")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "c").is_symlink())

    def test_directory_targets(self):
        self.write("a1", "1\n")
        self.write("a2", "2\n")
        (self.tmp / "d").mkdir()
        p = self.run_tool("ln", "a1", "a2", "d")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "d" / "a1").read_text(), "1\n")
        self.assertEqual((self.tmp / "d" / "a2").read_text(), "2\n")
        self.write("a3", "3\n")
        p = self.run_tool("ln", "-t", "d", "a3")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "d" / "a3").read_text(), "3\n")
        p = self.run_tool("ln", "-T", "a1", "out")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "out").read_text(), "1\n")

    def test_relative(self):
        self.write("a", "rel\n")
        (self.tmp / "sub").mkdir()
        p = self.run_tool("ln", "-sr", "a", "sub/link")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(os.readlink(self.tmp / "sub" / "link"), "../a")
        self.assertEqual((self.tmp / "sub" / "link").read_text(), "rel\n")

    def test_errors(self):
        self.write("a", "x\n")
        self.assertNotEqual(self.run_tool("ln", "a", "a").returncode, 0)
        self.assertNotEqual(self.run_tool("ln", "missing", "b").returncode, 0)
        self.assertNotEqual(self.run_tool("ln", "a", "b", "missingdir").returncode, 0)
        self.assertNotEqual(self.run_tool("ln").returncode, 0)


class TouchTest(Base):
    def _env(self):
        e = os.environ.copy()
        e["TZ"] = "UTC"
        return e

    def _mtime(self, p):
        return int(os.stat(p).st_mtime)

    def _atime(self, p):
        return int(os.stat(p).st_atime)

    def test_create_and_no_create(self):
        p = self.run_tool("touch", "f")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "f").exists())
        self.assertEqual((self.tmp / "f").stat().st_size, 0)
        p = self.run_tool("touch", "-c", "missing")
        self.assertEqual(p.returncode, 0)
        self.assertFalse((self.tmp / "missing").exists())
        p = self.run_tool("touch", "a1", "a2")
        self.assertTrue((self.tmp / "a1").exists() and (self.tmp / "a2").exists())

    def test_set_date_forms(self):
        f = self.write("f", "x")
        env = self._env()
        p = self.run_tool("touch", "-d", "2020-01-02 03:04:05", "f", env=env)
        self.assertEqual(p.returncode, 0)
        want = calendar.timegm((2020, 1, 2, 3, 4, 5, 0, 0, 0))
        self.assertEqual(self._mtime(f), want)
        self.assertEqual(self._atime(f), want)
        self.run_tool("touch", "-d2021-02-03", "f", env=env)
        self.assertEqual(self._mtime(f), calendar.timegm((2021, 2, 3, 0, 0, 0, 0, 0, 0)))
        self.run_tool("touch", "-d", "@1000000000", "f", env=env)
        self.assertEqual(self._mtime(f), 1000000000)
        self.run_tool("touch", "-t", "202203041122.33", "f", env=env)
        self.assertEqual(self._mtime(f), calendar.timegm((2022, 3, 4, 11, 22, 33, 0, 0, 0)))
        self.run_tool("touch", "-t", "2205061012", "f", env=env)
        self.assertEqual(self._mtime(f), calendar.timegm((2022, 5, 6, 10, 12, 0, 0, 0, 0)))

    def test_a_m_and_reference(self):
        env = self._env()
        f = self.write("f", "x")
        self.run_tool("touch", "-d", "2020-01-01 00:00:00", "f", env=env)
        self.run_tool("touch", "-a", "-d", "2021-05-06 07:08:09", "f", env=env)
        self.assertEqual(self._atime(f), calendar.timegm((2021, 5, 6, 7, 8, 9, 0, 0, 0)))
        self.assertEqual(self._mtime(f), calendar.timegm((2020, 1, 1, 0, 0, 0, 0, 0, 0)))
        self.run_tool("touch", "-m", "-d", "2022-06-07 08:09:10", "f", env=env)
        self.assertEqual(self._mtime(f), calendar.timegm((2022, 6, 7, 8, 9, 10, 0, 0, 0)))
        self.assertEqual(self._atime(f), calendar.timegm((2021, 5, 6, 7, 8, 9, 0, 0, 0)))
        ref = self.write("ref", "r")
        os.utime(ref, (calendar.timegm((2019, 2, 3, 4, 5, 6, 0, 0, 0)),
                       calendar.timegm((2019, 2, 4, 5, 6, 7, 0, 0, 0))))
        self.run_tool("touch", "-r", "ref", "target", env=env)
        self.assertEqual(self._mtime(self.tmp / "target"), self._mtime(ref))
        self.assertEqual(self._atime(self.tmp / "target"), self._atime(ref))
        self.assertEqual(self._atime(self.tmp / "target"), calendar.timegm((2019, 2, 3, 4, 5, 6, 0, 0, 0)))
        self.assertEqual(self._mtime(self.tmp / "target"), calendar.timegm((2019, 2, 4, 5, 6, 7, 0, 0, 0)))
        self.run_tool("touch", "--time=mtime", "-d", "2023-01-01", "f", env=env)
        self.assertEqual(self._mtime(f), calendar.timegm((2023, 1, 1, 0, 0, 0, 0, 0, 0)))

    def test_invalid_and_errors(self):
        self.write("f", "x")
        self.assertNotEqual(self.run_tool("touch", "-d", "not-a-date", "f").returncode, 0)
        self.assertNotEqual(self.run_tool("touch").returncode, 0)
        self.assertNotEqual(self.run_tool("touch", "-r", "missing", "f").returncode, 0)


class DuTest(Base):
    def _tree_bytes(self, root):
        total = 0
        for dirpath, dirnames, filenames in os.walk(root):
            total += os.lstat(dirpath).st_size
            for fn in filenames:
                total += os.lstat(os.path.join(dirpath, fn)).st_size
        return total

    def test_file_sizes(self):
        f = self.write("f", b"a" * 2048)
        self.assertEqual(self.run_tool("du", "-b", "-s", "f").stdout, "2048\tf\n")
        self.assertEqual(self.run_tool("du", "-h", "f").stdout, "2.0K\tf\n")
        self.assertEqual(self.run_tool("du", "-k", "f").stdout, "2\tf\n")
        self.assertEqual(self.run_tool("du", "-m", "f").stdout, "1\tf\n")
        self.assertEqual(self.run_tool("du", "-B", "1", "f").stdout, "2048\tf\n")
        self.assertEqual(self.run_tool("du", "-B512", "f").stdout, "4\tf\n")

    def test_directory_recursive(self):
        self.write("d/a", b"x" * 100)
        self.write("d/sub/b", b"y" * 300)
        self.write("d/sub/deep/c", b"z" * 50)
        expected = self._tree_bytes(self.tmp / "d")
        p = self.run_tool("du", "-b", "-s", "d")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "%d\td\n" % expected)
        pa = self.run_tool("du", "-b", "-a", "d")
        self.assertIn("100\td/a\n", pa.stdout)
        self.assertIn("300\td/sub/b\n", pa.stdout)
        self.assertIn("50\td/sub/deep/c\n", pa.stdout)
        pd = self.run_tool("du", "-b", "-d", "1", "d")
        self.assertIn("\td\n", pd.stdout)
        self.assertIn("\td/sub\n", pd.stdout)
        self.assertNotIn("deep", pd.stdout)
        p0 = self.run_tool("du", "-b", "-d", "0", "d")
        self.assertEqual(p0.stdout, "%d\td\n" % expected)

    def test_total_exclude_errors(self):
        self.write("a", b"a" * 10)
        self.write("b", b"b" * 20)
        p = self.run_tool("du", "-b", "-c", "-s", "a", "b")
        self.assertEqual(p.stdout, "10\ta\n20\tb\n30\ttotal\n")
        self.write("d/keep", b"k" * 5)
        self.write("d/skip.tmp", b"s" * 7)
        p = self.run_tool("du", "-b", "-a", "--exclude=*.tmp", "d")
        self.assertIn("\td/keep\n", p.stdout)
        self.assertNotIn("skip.tmp", p.stdout)
        self.assertNotEqual(self.run_tool("du", "missing").returncode, 0)


class DdTest(Base):
    def test_copy_basic_stats(self):
        self.write("in", "abcdefghij")
        p = self.run_tool("dd", "if=in", "of=out", "bs=4", "count=2")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.read("out"), "abcdefgh")
        self.assertIn("2+0 records in", p.stderr)
        self.assertIn("2+0 records out", p.stderr)
        self.assertIn("8 bytes copied", p.stderr)
        p = self.run_tool("dd", "if=in", "of=out", "bs=4", "status=none")
        self.assertEqual(p.stderr, "")
        self.assertEqual(self.read("out"), "abcdefghij")

    def test_skip_seek_notrunc(self):
        self.write("in", "abcdefghij")
        self.run_tool("dd", "if=in", "of=out", "bs=4", "skip=1", "count=1", "status=none")
        self.assertEqual(self.read("out"), "efgh")
        self.run_tool("dd", "if=in", "of=seek.out", "bs=4", "count=1", "seek=1", "status=none")
        self.assertEqual((self.tmp / "seek.out").read_bytes(), b"\0\0\0\0abcd")
        self.write("nt", "12345678")
        self.write("in2", "ABCD")
        self.run_tool("dd", "if=in2", "of=nt", "bs=2", "count=2", "conv=notrunc", "status=none")
        self.assertEqual(self.read("nt"), "ABCD5678")

    def test_conversions(self):
        self.write("in", "Hello World\n")
        self.run_tool("dd", "if=in", "of=up", "bs=16", "conv=ucase", "status=none")
        self.assertEqual(self.read("up"), "HELLO WORLD\n")
        self.run_tool("dd", "if=in", "of=lo", "bs=16", "conv=lcase", "status=none")
        self.assertEqual(self.read("lo"), "hello world\n")
        self.write("sw", "abcdef")
        self.run_tool("dd", "if=sw", "of=swout", "bs=16", "conv=swab", "status=none")
        self.assertEqual(self.read("swout"), "badcfe")
        p = self.run_tool("dd", "if=sw", "of=syncout", "bs=5", "conv=sync", "status=none", input=None)
        # sw is 6 bytes -> blocks: abcde full, f partial padded to 5
        self.assertEqual((self.tmp / "syncout").read_bytes(), b"abcdef\x00\x00\x00\x00")
        p = self.run_tool("dd", "if=in", "of=ex", "bs=1", "conv=excl", "status=none")
        self.assertEqual(p.returncode, 0)
        p = self.run_tool("dd", "if=in", "of=ex", "bs=1", "conv=excl", "status=none")
        self.assertNotEqual(p.returncode, 0)

    def test_byte_flags_and_append(self):
        self.write("in", "0123456789")
        self.run_tool("dd", "if=in", "of=o1", "bs=4", "count=5", "iflag=count_bytes", "status=none")
        self.assertEqual(self.read("o1"), "01234")
        self.run_tool("dd", "if=in", "of=o2", "bs=2", "skip=3", "iflag=skip_bytes", "status=none")
        self.assertEqual(self.read("o2"), "3456789")
        self.run_tool("dd", "if=in", "of=o3", "bs=4", "count=2", "seek=1", "oflag=seek_bytes", "status=none")
        self.assertEqual((self.tmp / "o3").read_bytes(), b"\x00" + b"01234567")
        self.write("ap", "HEAD")
        self.run_tool("dd", "if=in", "of=ap", "bs=2", "count=2", "oflag=append", "status=none")
        self.assertEqual(self.read("ap"), "HEAD0123")

    def test_suffix_stdin_stdout_and_errors(self):
        self.write("in", b"x" * 1024)
        p = self.run_tool("dd", "if=in", "of=o", "bs=1k")
        self.assertEqual(p.returncode, 0)
        self.assertIn("1+0 records in", p.stderr)
        p = self.run_tool("dd", "bs=3", "status=none", input=b"abcdefg", binary=True)
        self.assertEqual(p.stdout, b"abcdefg")
        self.assertIn(b"2+1 records in", self.run_tool("dd", "bs=3", input=b"abcdefg", binary=True).stderr)
        p = self.run_tool("dd", "if=missing", "of=o")
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("dd", "bogus=1")
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("dd", "if=in", "of=o", "bs=1", "conv=nope")
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("dd", "if=in", "of=o", "bs=1", "status=noxfer")
        self.assertNotIn("bytes copied", p.stderr)
        self.assertIn("records in", p.stderr)


class WhichTest(Base):
    def setUp(self):
        super().setUp()
        self.bin1 = self.tmp / "bin1"
        self.bin2 = self.tmp / "bin2"
        self.bin1.mkdir()
        self.bin2.mkdir()
        for d, name in ((self.bin1, "tool1"), (self.bin2, "tool1"), (self.bin1, "other")):
            p = d / name
            p.write_text("#!/bin/sh\n")
            p.chmod(0o755)
        self.write("bin1/noexec", "x", mode=0o644)
        (self.bin1 / "adir").mkdir()

    def test_lookup(self):
        e = os.environ.copy()
        e["PATH"] = str(self.bin1)
        p = self.run_tool("which", "tool1", env=e)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout.strip(), str(self.bin1 / "tool1"))
        p = self.run_tool("which", "noexec", env=e)
        self.assertEqual(p.returncode, 1)
        self.assertEqual(p.stdout, "")
        p = self.run_tool("which", "adir", env=e)
        self.assertEqual(p.returncode, 1)

    def test_all_and_silent(self):
        e = os.environ.copy()
        e["PATH"] = str(self.bin1) + ":" + str(self.bin2)
        p = self.run_tool("which", "-a", "tool1", env=e)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "%s\n%s\n" % (self.bin1 / "tool1", self.bin2 / "tool1"))
        p = self.run_tool("which", "tool1", env=e)
        self.assertEqual(p.stdout.strip(), str(self.bin1 / "tool1"))
        p = self.run_tool("which", "-s", "tool1", env=e)
        self.assertEqual((p.returncode, p.stdout), (0, ""))
        p = self.run_tool("which", "-s", "missing", env=e)
        self.assertEqual((p.returncode, p.stdout), (1, ""))

    def test_absolute_multiple_and_missing(self):
        e = os.environ.copy()
        e["PATH"] = str(self.bin1)
        absp = str(self.bin1 / "tool1")
        p = self.run_tool("which", absp, env=e)
        self.assertEqual((p.returncode, p.stdout.strip()), (0, absp))
        p = self.run_tool("which", "other", "tool1", env=e)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "%s\n%s\n" % (self.bin1 / "other", self.bin1 / "tool1"))
        p = self.run_tool("which", "other", "nope", env=e)
        self.assertEqual(p.returncode, 1)
        p = self.run_tool("which", "nope", env=e)
        self.assertEqual(p.returncode, 1)
        p = self.run_tool("which", env=e)
        self.assertNotEqual(p.returncode, 0)


class EnvTest(Base):
    def base_env(self, **kw):
        e = {"PATH": "/usr/bin:/bin", "FOO": "bar", "BAZ": "qux"}
        e.update(kw)
        return e

    def test_print_and_assign(self):
        p = self.run_tool("env", env=self.base_env())
        self.assertEqual(p.returncode, 0)
        lines = set(p.stdout.splitlines())
        self.assertEqual(lines, {"PATH=/usr/bin:/bin", "FOO=bar", "BAZ=qux"})
        p = self.run_tool("env", "FOO=new", "X=1", env=self.base_env())
        self.assertEqual(set(p.stdout.splitlines()),
                         {"PATH=/usr/bin:/bin", "FOO=new", "BAZ=qux", "X=1"})

    def test_ignore_and_unset(self):
        p = self.run_tool("env", "-i", env=self.base_env())
        self.assertEqual(p.stdout, "")
        p = self.run_tool("env", "-i", "A=1", "B=2", env=self.base_env())
        self.assertEqual(p.stdout, "A=1\nB=2\n")
        p = self.run_tool("env", "-", "A=1", env=self.base_env())
        self.assertEqual(p.stdout, "A=1\n")
        p = self.run_tool("env", "-u", "FOO", env=self.base_env())
        self.assertNotIn("FOO=", p.stdout)
        self.assertIn("BAZ=qux", p.stdout)
        p = self.run_tool("env", "--unset=FOO", "--unset", "BAZ", env=self.base_env())
        self.assertEqual(p.stdout, "PATH=/usr/bin:/bin\n")

    def test_command_and_chdir(self):
        p = self.run_tool("env", "FOO=hello", "/bin/sh", "-c", 'printf "%s" "$FOO"', env=self.base_env())
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "hello")
        p = self.run_tool("env", "-i", "A=1", "/usr/bin/env", env=self.base_env())
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "A=1\n")
        p = self.run_tool("env", "-u", "FOO", "/bin/sh", "-c", 'printf "%s" "${FOO-unset}"', env=self.base_env())
        self.assertEqual(p.stdout, "unset")
        p = self.run_tool("env", "-C", str(self.tmp), "/bin/pwd", env=self.base_env())
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout.strip(), os.path.realpath(str(self.tmp)))
        p = self.run_tool("env", "--chdir=" + str(self.tmp), "/bin/pwd", env=self.base_env())
        self.assertEqual(p.stdout.strip(), os.path.realpath(str(self.tmp)))
        p = self.run_tool("env", "--", "A=1", "/bin/echo", "hi", env=self.base_env())
        self.assertEqual(p.stdout, "hi\n")
        p = self.run_tool("env", "no_such_cmd_xyz", env=self.base_env())
        self.assertEqual(p.returncode, 127)
        p = self.run_tool("env", "-Z", env=self.base_env())
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("env", "-C", "missing_dir", "/bin/pwd", env=self.base_env())
        self.assertNotEqual(p.returncode, 0)


class TarTest(Base):
    def setUp(self):
        super().setUp()
        self.write("src/a.txt", "alpha\n")
        self.write("src/sub/b.txt", "beta\n")
        self.write("src/sub/deep/c.bin", bytes(range(256)) * 4)
        self.write("src/run.sh", "#!/bin/sh\necho hi\n", mode=0o755)
        (self.tmp / "dest").mkdir()

    def test_create_list_extract(self):
        p = self.run_tool("tar", "-cvf", "arch.tar", "src")
        self.assertEqual(p.returncode, 0)
        self.assertIn("src/a.txt", p.stdout)
        self.assertTrue((self.tmp / "arch.tar").exists())
        p = self.run_tool("tar", "-tf", "arch.tar")
        names = p.stdout.splitlines()
        for n in ["src/a.txt", "src/sub/b.txt", "src/sub/deep/c.bin", "src/run.sh"]:
            self.assertIn(n, names)
        p = self.run_tool("tar", "-xvf", "arch.tar", "-C", "dest")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "dest/src/a.txt").read_text(), "alpha\n")
        self.assertEqual((self.tmp / "dest/src/sub/b.txt").read_text(), "beta\n")
        self.assertEqual((self.tmp / "dest/src/sub/deep/c.bin").read_bytes(), bytes(range(256)) * 4)
        self.assertTrue(os.access(self.tmp / "dest/src/run.sh", os.X_OK))

    def test_verbose_list_and_long_names(self):
        self.run_tool("tar", "-cf", "arch.tar", "src")
        p = self.run_tool("tar", "-tvf", "arch.tar")
        self.assertEqual(p.returncode, 0)
        self.assertRegex(p.stdout, r"-rwxr-xr-x .* src/run\.sh")
        longdir = "src/" + ("d" * 60)
        longname = longdir + "/" + ("f" * 80) + ".txt"
        self.write(longname, "long-data\n")
        p = self.run_tool("tar", "-cf", "long.tar", "src")
        self.assertEqual(p.returncode, 0)
        p = self.run_tool("tar", "-tf", "long.tar")
        self.assertIn(longname, p.stdout.splitlines())
        (self.tmp / "ldest").mkdir()
        self.run_tool("tar", "-xf", "long.tar", "-C", "ldest")
        self.assertEqual((self.tmp / "ldest" / longname).read_text(), "long-data\n")

    def test_gzip_tar(self):
        self.run_tool("tar", "-cf", "plain.tar", "src")
        p = self.run_tool("tar", "-czf", "arch.tgz", "src")
        self.assertEqual(p.returncode, 0)
        with open(self.tmp / "arch.tgz", "rb") as f:
            self.assertEqual(f.read(2), b"\x1f\x8b")
        p = self.run_tool("tar", "-tzf", "arch.tgz")
        self.assertIn("src/a.txt", p.stdout.splitlines())
        # auto-detect gzip without -z
        p = self.run_tool("tar", "-tf", "arch.tgz")
        self.assertIn("src/a.txt", p.stdout.splitlines())
        p = self.run_tool("tar", "-xzf", "arch.tgz", "-C", "dest")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "dest/src/a.txt").read_text(), "alpha\n")
        # decompression via Python gzip
        raw = pygzip.decompress((self.tmp / "arch.tgz").read_bytes())
        self.assertEqual(len(raw) % 512, 0)

    def test_strip_components_and_member_select(self):
        self.run_tool("tar", "-cf", "arch.tar", "src")
        (self.tmp / "d1").mkdir()
        p = self.run_tool("tar", "-xf", "arch.tar", "--strip-components=1", "-C", "d1")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "d1/a.txt").exists())
        self.assertTrue((self.tmp / "d1/sub/b.txt").exists())
        (self.tmp / "d2").mkdir()
        p = self.run_tool("tar", "-xf", "arch.tar", "src/sub/b.txt", "-C", "d2")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "d2/src/sub/b.txt").exists())
        self.assertFalse((self.tmp / "d2/src/a.txt").exists())

    def test_exclude_and_directory_option(self):
        p = self.run_tool("tar", "-cf", "ex.tar", "--exclude=*.txt", "src")
        self.assertEqual(p.returncode, 0)
        names = self.run_tool("tar", "-tf", "ex.tar").stdout.splitlines()
        self.assertNotIn("src/a.txt", names)
        self.assertNotIn("src/sub/b.txt", names)
        self.assertIn("src/sub/deep/c.bin", names)
        p = self.run_tool("tar", "-cf", "fromdir.tar", "-C", "src", ".")
        self.assertEqual(p.returncode, 0)
        names = self.run_tool("tar", "-tf", "fromdir.tar").stdout.splitlines()
        self.assertIn("./a.txt", names)
        (self.tmp / "d3").mkdir()
        self.run_tool("tar", "-xf", "fromdir.tar", "-C", "d3")
        self.assertEqual((self.tmp / "d3/a.txt").read_text(), "alpha\n")

    def test_stdin_stdout_and_symlink(self):
        self.write("linktarget", "lt\n")
        os.symlink("linktarget", self.tmp / "src/link")
        p = self.run_tool("tar", "-cf", "arch.tar", "src")
        self.assertEqual(p.returncode, 0)
        p = self.run_tool("tar", "-cf", "-", "src", binary=True)
        self.assertEqual(p.returncode, 0)
        self.assertGreater(len(p.stdout), 1024)
        p2 = self.run_tool("tar", "-tf", "-", input=p.stdout, binary=True)
        self.assertEqual(p2.returncode, 0)
        self.assertIn(b"src/a.txt", p2.stdout)
        (self.tmp / "d4").mkdir()
        p3 = self.run_tool("tar", "-xf", "-", "-C", "d4", input=p.stdout, binary=True)
        self.assertEqual(p3.returncode, 0)
        self.assertEqual((self.tmp / "d4/src/a.txt").read_text(), "alpha\n")
        link = self.tmp / "d4/src/link"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), "linktarget")

    def test_unsafe_paths_rejected(self):
        with tarfile.open(self.tmp / "evil.tar", "w") as tf:
            for nm in ("../escape_tar_test.txt", "/abs_tar_test.txt", "good.txt"):
                data = b"evil\n" if nm != "good.txt" else b"ok\n"
                ti = tarfile.TarInfo(nm)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        (self.tmp / "esc").mkdir()
        p = self.run_tool("tar", "-xf", "evil.tar", "-C", "esc")
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.tmp / "escape_tar_test.txt").exists())
        self.assertFalse((self.tmp / "esc/abs_tar_test.txt").exists())
        self.assertEqual((self.tmp / "esc/good.txt").read_text(), "ok\n")

    def test_errors_and_invalid_archive(self):
        self.assertNotEqual(self.run_tool("tar", "src").returncode, 0)
        self.assertNotEqual(self.run_tool("tar", "-cf", "x.tar").returncode, 0)
        self.assertNotEqual(self.run_tool("tar", "-cf", "x.tar", "missing_src").returncode, 0)
        self.write("bad.tar", b"not a tar archive at all" * 30)
        p = self.run_tool("tar", "-tf", "bad.tar")
        self.assertNotEqual(p.returncode, 0)
        self.assertNotEqual(self.run_tool("tar", "-tf", "missing.tar").returncode, 0)


class GzipTest(Base):
    def test_compress_decompress_roundtrip(self):
        self.write("a.txt", "hello gzip\n" * 100)
        p = self.run_tool("gzip", "a.txt")
        self.assertEqual(p.returncode, 0)
        self.assertFalse((self.tmp / "a.txt").exists())
        self.assertTrue((self.tmp / "a.txt.gz").exists())
        self.assertEqual(pygzip.decompress((self.tmp / "a.txt.gz").read_bytes()), b"hello gzip\n" * 100)
        p = self.run_tool("gunzip", "a.txt.gz")
        self.assertEqual(p.returncode, 0)
        self.assertFalse((self.tmp / "a.txt.gz").exists())
        self.assertEqual((self.tmp / "a.txt").read_text(), "hello gzip\n" * 100)

    def test_keep_stdout_stdin(self):
        self.write("a.txt", "abc\n")
        self.run_tool("gzip", "-k", "a.txt")
        self.assertTrue((self.tmp / "a.txt").exists())
        self.assertTrue((self.tmp / "a.txt.gz").exists())
        p = self.run_tool("gunzip", "-c", "a.txt.gz")
        self.assertEqual(p.stdout, "abc\n")
        self.assertTrue((self.tmp / "a.txt.gz").exists())
        p = self.run_tool("gzip", "-c", "a.txt", binary=True)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(pygzip.decompress(p.stdout), b"abc\n")
        p = self.run_tool("gunzip", "-c", input=p.stdout, binary=True)
        self.assertEqual(p.stdout, b"abc\n")
        p = self.run_tool("gzip", input=b"stream\n", binary=True)
        self.assertEqual(pygzip.decompress(p.stdout), b"stream\n")
        p = self.run_tool("gzip", "-d", input=p.stdout, binary=True)
        self.assertEqual(p.stdout, b"stream\n")

    def test_force_existing_and_suffix(self):
        self.write("a.txt", "new\n")
        self.write("a.txt.gz", "existing")
        p = self.run_tool("gzip", "a.txt")
        self.assertNotEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "a.txt").exists())
        p = self.run_tool("gzip", "-f", "a.txt")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(pygzip.decompress((self.tmp / "a.txt.gz").read_bytes()), b"new\n")
        self.write("b.txt", "suffix\n")
        p = self.run_tool("gzip", "-S", ".z", "b.txt")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "b.txt.z").exists())
        p = self.run_tool("gunzip", "-S", ".z", "b.txt.z")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "b.txt").read_text(), "suffix\n")
        self.write("c.gz", "not gzip")
        p = self.run_tool("gzip", "c.gz")
        self.assertNotEqual(p.returncode, 0)
        self.write("d.txt", "original\n")
        self.write("d.txt.gz", pygzip.compress(b"replacement\n"))
        p = self.run_tool("gunzip", "d.txt.gz")
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "d.txt").read_text(), "original\n")
        p = self.run_tool("gunzip", "-k", "-f", "d.txt.gz")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "d.txt").read_text(), "replacement\n")
        self.assertTrue((self.tmp / "d.txt.gz").exists())

    def test_test_list_name_level(self):
        self.write("a.txt", "hello world " * 200)
        p = self.run_tool("gzip", "-n", "-9", "a.txt")
        self.assertEqual(p.returncode, 0)
        p = self.run_tool("gzip", "-t", "a.txt.gz")
        self.assertEqual(p.returncode, 0)
        p = self.run_tool("gzip", "-l", "a.txt.gz")
        self.assertEqual(p.returncode, 0)
        self.assertIn("a.txt", p.stdout)
        self.assertRegex(p.stdout, r"\d+\s+\d+")
        self.write("bad.gz", "nope")
        self.assertNotEqual(self.run_tool("gzip", "-t", "bad.gz").returncode, 0)
        self.write("x", "abc")
        self.run_tool("gzip", "-1", "x")
        self.assertEqual(pygzip.decompress((self.tmp / "x.gz").read_bytes()), b"abc")

    def test_multimember_and_recursive(self):
        self.write("a", "AAA\n")
        self.write("b", "BBB\n")
        self.run_tool("gzip", "-k", "a")
        self.run_tool("gzip", "-k", "b")
        self.write("multi.gz", (self.tmp / "a.gz").read_bytes() + (self.tmp / "b.gz").read_bytes())
        p = self.run_tool("gunzip", "-c", "multi.gz")
        self.assertEqual(p.stdout, "AAA\nBBB\n")
        d = self.tmp / "dir"
        (d / "sub").mkdir(parents=True)
        (d / "f1").write_text("one\n")
        (d / "sub/f2").write_text("two\n")
        p = self.run_tool("gzip", "-r", "dir")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((d / "f1.gz").exists())
        self.assertTrue((d / "sub/f2.gz").exists())
        p = self.run_tool("gunzip", "-r", "dir")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((d / "f1").read_text(), "one\n")
        self.assertEqual((d / "sub/f2").read_text(), "two\n")

    def test_unknown_suffix_errors(self):
        self.write("weird", (pygzip.compress(b"x")))
        p = self.run_tool("gunzip", "weird")
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("gunzip", "-c", "weird")
        self.assertEqual(p.stdout, "x")
        p = self.run_tool("gunzip", "missing.gz")
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("gzip", "-k", "missing")
        self.assertNotEqual(p.returncode, 0)


class ZipTest(Base):
    def setUp(self):
        super().setUp()
        self.write("src/a.txt", "alpha\n")
        self.write("src/sub/b.txt", "beta\n")
        self.write("src/sub/run.sh", "#!/bin/sh\n", mode=0o755)
        (self.tmp / "src/emptydir").mkdir()

    def test_create_verify_with_python(self):
        self.write("src/big.txt", "compressible data " * 100)
        p = self.run_tool("zip", "-q", "-r", "arch.zip", "src")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "")
        with zipfile.ZipFile(self.tmp / "arch.zip") as z:
            self.assertIsNone(z.testzip())
            names = z.namelist()
            self.assertIn("src/a.txt", names)
            self.assertIn("src/sub/b.txt", names)
            self.assertIn("src/sub/run.sh", names)
            self.assertEqual(z.read("src/a.txt"), b"alpha\n")
            self.assertEqual(z.read("src/sub/b.txt"), b"beta\n")
            self.assertEqual(z.read("src/big.txt"), b"compressible data " * 100)
            info = z.getinfo("src/big.txt")
            self.assertEqual(info.compress_type, zipfile.ZIP_DEFLATED)

    def test_store_junk_exclude_verbose(self):
        p = self.run_tool("zip", "-0", "stored.zip", "src/a.txt")
        self.assertEqual(p.returncode, 0)
        with zipfile.ZipFile(self.tmp / "stored.zip") as z:
            self.assertEqual(z.getinfo("src/a.txt").compress_type, zipfile.ZIP_STORED)
            self.assertEqual(z.read("src/a.txt"), b"alpha\n")
        p = self.run_tool("zip", "-j", "-q", "junk.zip", "src/sub/b.txt")
        self.assertEqual(p.returncode, 0)
        with zipfile.ZipFile(self.tmp / "junk.zip") as z:
            self.assertEqual(z.namelist(), ["b.txt"])
        p = self.run_tool("zip", "-q", "-r", "-x", "*.txt", "ex.zip", "src")
        self.assertEqual(p.returncode, 0)
        with zipfile.ZipFile(self.tmp / "ex.zip") as z:
            self.assertNotIn("src/a.txt", z.namelist())
            self.assertNotIn("src/sub/b.txt", z.namelist())
            self.assertIn("src/sub/run.sh", z.namelist())
        self.write("big.txt", "repeat me " * 100)
        p = self.run_tool("zip", "-v", "v.zip", "big.txt")
        self.assertEqual(p.returncode, 0)
        self.assertIn("deflate", p.stdout)
        p = self.run_tool("zip", "e.zip")
        self.assertNotEqual(p.returncode, 0)

    def test_errors_and_dir_without_r(self):
        p = self.run_tool("zip", "d.zip", "src")
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool("zip", "m.zip", "missing.txt")
        self.assertNotEqual(p.returncode, 0)


class UnzipTest(Base):
    def setUp(self):
        super().setUp()
        self.write("src/a.txt", "alpha\n")
        self.write("src/sub/b.txt", "beta\n")
        self.write("src/sub/run.sh", "#!/bin/sh\n", mode=0o755)
        (self.tmp / "src/emptydir").mkdir()
        self.run_tool("zip", "-q", "-r", "arch.zip", "src")

    def test_list_and_test(self):
        p = self.run_tool("unzip", "-l", "arch.zip")
        self.assertEqual(p.returncode, 0)
        self.assertIn("src/a.txt", p.stdout)
        self.assertIn("src/sub/b.txt", p.stdout)
        self.assertIn("Archive:  arch.zip", p.stdout)
        p = self.run_tool("unzip", "-v", "arch.zip")
        self.assertEqual(p.returncode, 0)
        self.assertIn("method=", p.stdout)
        p = self.run_tool("unzip", "-t", "arch.zip")
        self.assertEqual(p.returncode, 0)
        self.assertIn("No errors detected", p.stdout)
        self.assertEqual(self.run_tool("unzip", "-t", "-q", "arch.zip").stdout, "")

    def test_extract_and_options(self):
        p = self.run_tool("unzip", "-q", "arch.zip", "-d", "out")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "out/src/a.txt").read_text(), "alpha\n")
        self.assertEqual((self.tmp / "out/src/sub/b.txt").read_text(), "beta\n")
        self.assertTrue((self.tmp / "out/src/emptydir").is_dir())
        self.assertTrue(os.access(self.tmp / "out/src/sub/run.sh", os.X_OK))
        p = self.run_tool("unzip", "-q", "-j", "arch.zip", "-d", "flat")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "flat/a.txt").exists())
        self.assertTrue((self.tmp / "flat/b.txt").exists())
        p = self.run_tool("unzip", "-p", "arch.zip", "src/a.txt")
        self.assertEqual(p.stdout, "alpha\n")
        p = self.run_tool("unzip", "-q", "arch.zip", "src/sub/*", "-d", "sel")
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.tmp / "sel/src/sub/b.txt").exists())
        self.assertFalse((self.tmp / "sel/src/a.txt").exists())
        p = self.run_tool("unzip", "-q", "arch.zip", "-x", "*.txt", "-d", "ex")
        self.assertEqual(p.returncode, 0)
        self.assertFalse((self.tmp / "ex/src/a.txt").exists())
        self.assertTrue((self.tmp / "ex/src/sub/run.sh").exists())

    def test_overwrite_never(self):
        out = self.tmp / "ov"
        out.mkdir()
        (out / "src").mkdir()
        (out / "src/a.txt").write_text("old\n")
        p = self.run_tool("unzip", "-q", "-n", "arch.zip", "-d", "ov")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((out / "src/a.txt").read_text(), "old\n")
        p = self.run_tool("unzip", "-q", "-o", "arch.zip", "-d", "ov")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((out / "src/a.txt").read_text(), "alpha\n")

    def test_python_created_zip_and_comment(self):
        with zipfile.ZipFile(self.tmp / "py.zip", "w") as z:
            z.writestr("d1.txt", "deflate " * 50, compress_type=zipfile.ZIP_DEFLATED)
            z.writestr("d2.txt", "stored\n", compress_type=zipfile.ZIP_STORED)
            z.comment = b"archive comment"
        p = self.run_tool("unzip", "-t", "py.zip")
        self.assertEqual(p.returncode, 0)
        p = self.run_tool("unzip", "-q", "py.zip", "-d", "pyout")
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.tmp / "pyout/d1.txt").read_text(), "deflate " * 50)
        self.assertEqual((self.tmp / "pyout/d2.txt").read_text(), "stored\n")

    def test_corrupt_crc_and_unsupported_method(self):
        with zipfile.ZipFile(self.tmp / "s.zip", "w") as z:
            z.writestr("f.txt", "HELLO123", compress_type=zipfile.ZIP_STORED)
        raw = bytearray((self.tmp / "s.zip").read_bytes())
        idx = raw.find(b"HELLO123")
        self.assertGreater(idx, 0)
        raw[idx + 6] = ord("4")
        self.write("badcrc.zip", bytes(raw))
        p = self.run_tool("unzip", "-t", "badcrc.zip")
        self.assertNotEqual(p.returncode, 0)
        raw2 = bytearray((self.tmp / "s.zip").read_bytes())
        lh = raw2.find(b"PK\x03\x04")
        ch = raw2.find(b"PK\x01\x02")
        self.assertGreater(lh, -1)
        self.assertGreater(ch, -1)
        raw2[lh + 8] = 99; raw2[lh + 9] = 0
        raw2[ch + 10] = 99; raw2[ch + 11] = 0
        self.write("method.zip", bytes(raw2))
        p = self.run_tool("unzip", "-t", "method.zip")
        self.assertNotEqual(p.returncode, 0)

    def test_unsafe_paths_rejected(self):
        with zipfile.ZipFile(self.tmp / "evil.zip", "w") as z:
            z.writestr("../escape_ct_test.txt", "evil\n")
            z.writestr("/abs_ct_test.txt", "evil\n")
            z.writestr("good.txt", "ok\n")
        (self.tmp / "out").mkdir()
        p = self.run_tool("unzip", "-q", "evil.zip", "-d", "out")
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.tmp / "escape_ct_test.txt").exists())
        self.assertFalse((self.tmp / "abs_ct_test.txt").exists())
        self.assertFalse((self.tmp / "out/abs_ct_test.txt").exists())
        self.assertEqual((self.tmp / "out/good.txt").read_text(), "ok\n")

    def test_missing_and_bad_archive(self):
        self.assertNotEqual(self.run_tool("unzip", "missing.zip").returncode, 0)
        self.write("bad.zip", b"not a zip" * 10)
        self.assertNotEqual(self.run_tool("unzip", "bad.zip").returncode, 0)
        self.assertNotEqual(self.run_tool("unzip").returncode, 0)


class FreeTest(Base):
    def _mem_fields(self, out):
        for line in out.splitlines():
            if line.strip().startswith("Mem:"):
                parts = line.split()
                return parts[0], parts[1:]
        self.fail("no Mem line in %r" % out)

    def test_default_and_units(self):
        p = self.run_tool("free")
        self.assertEqual(p.returncode, 0)
        self.assertIn("total", p.stdout)
        self.assertIn("buff/cache", p.stdout)
        label, vals = self._mem_fields(p.stdout)
        self.assertEqual(label, "Mem:")
        self.assertEqual(vals, ["65536", "36864", "28672", "4096", "0", "28672"])
        self.assertIn("Swap:", p.stdout)
        self.assertNotIn("Total:", p.stdout)
        _, vals = self._mem_fields(self.run_tool("free", "-m").stdout)
        self.assertEqual(vals, ["64", "36", "28", "4", "0", "28"])
        _, vals = self._mem_fields(self.run_tool("free", "-b").stdout)
        self.assertEqual(vals[:4], ["67108864", "37748736", "29360128", "4194304"])
        _, vals = self._mem_fields(self.run_tool("free", "-h").stdout)
        self.assertEqual(vals[:4], ["64.0Mi", "36.0Mi", "28.0Mi", "4.0Mi"])
        self.assertEqual(vals[4], "0B")
        _, vals = self._mem_fields(self.run_tool("free", "--mega").stdout)
        self.assertEqual(vals[:4], ["67", "37", "29", "4"])

    def test_total_repeat_and_errors(self):
        p = self.run_tool("free", "-t")
        self.assertIn("Total:", p.stdout)
        total_line = [l for l in p.stdout.splitlines() if l.startswith("Total:")][0]
        self.assertEqual(total_line.split()[0:4], ["Total:", "65536", "36864", "28672"])
        p = self.run_tool("free", "-k", "-c", "2")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout.count("buff/cache"), 2)
        p = self.run_tool("free", "-Z")
        self.assertNotEqual(p.returncode, 0)


class UptimeTest(Base):
    def test_default_pretty_since(self):
        p = self.run_tool("uptime")
        self.assertEqual(p.returncode, 0)
        self.assertRegex(p.stdout, r"^\s*\d\d:\d\d:\d\d up 2 days,\s+3:04,\s+1 user,\s+load average: 0\.50, 0\.50, 0\.50\n$")
        p = self.run_tool("uptime", "-p")
        self.assertEqual(p.stdout, "up 2 days, 3 hours, 4 minutes\n")
        p = self.run_tool("uptime", "--pretty")
        self.assertEqual(p.stdout, "up 2 days, 3 hours, 4 minutes\n")
        p = self.run_tool("uptime", "-s")
        self.assertEqual(p.returncode, 0)
        self.assertRegex(p.stdout, r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\n$")
        p = self.run_tool("uptime", "-Z")
        self.assertNotEqual(p.returncode, 0)


class DfTest(Base):
    def test_default_and_filters(self):
        p = self.run_tool("df")
        self.assertEqual(p.returncode, 0)
        lines = p.stdout.splitlines()
        self.assertEqual(lines[0].split(), ["Filesystem", "Used", "iused", "Mounted", "on"])
        self.assertIn("sdfsd", p.stdout)
        self.assertIn("tmpfsd", p.stdout)
        self.assertRegex(p.stdout, r"sdfsd\s+1\s+5\s+/\n")
        self.assertRegex(p.stdout, r"tmpfsd\s+1\s+2\s+/tmp\n")
        p = self.run_tool("df", "-b")
        self.assertRegex(p.stdout, r"sdfsd\s+400\s+5\s+/\n")
        self.assertRegex(p.stdout, r"tmpfsd\s+1000\s+2\s+/tmp\n")
        p = self.run_tool("df", "-h")
        self.assertRegex(p.stdout, r"sdfsd\s+1K\s+5\s+/\n")
        p = self.run_tool("df", "-i")
        self.assertIn("iused", p.stdout.splitlines()[0])
        self.assertRegex(p.stdout, r"sdfsd\s+5\s+/\n")
        p = self.run_tool("df", "-T")
        self.assertIn("rootfs", p.stdout)
        self.assertIn("tmpfs", p.stdout)
        p = self.run_tool("df", "-t", "tmpfs")
        self.assertIn("tmpfsd", p.stdout)
        self.assertNotIn("sdfsd", p.stdout)
        p = self.run_tool("df", "-t", "rootfs")
        self.assertIn("sdfsd", p.stdout)
        self.assertNotIn("tmpfsd", p.stdout)

    def test_total_and_paths_and_errors(self):
        p = self.run_tool("df", "-b", "--total")
        lines = p.stdout.splitlines()
        self.assertRegex(lines[-1], r"^total\s+1400\s+7\s+-\n?$")
        p = self.run_tool("df", "/tmp")
        self.assertRegex(p.stdout, r"tmpfsd\s+1\s+2\s+/tmp\n")
        self.assertNotIn("sdfsd", p.stdout)
        sub = tempfile.mkdtemp(prefix="ctdf-", dir="/tmp")
        self.addCleanup(shutil.rmtree, sub, ignore_errors=True)
        p = self.run_tool("df", sub)
        self.assertIn("tmpfsd", p.stdout)
        p = self.run_tool("df", "/")
        self.assertIn("sdfsd", p.stdout)
        self.assertNotIn("tmpfsd", p.stdout)
        p = self.run_tool("df", "/no/such/path")
        self.assertNotEqual(p.returncode, 0)
        self.assertNotEqual(self.run_tool("df", "-Z").returncode, 0)


class MountTest(Base):
    def test_list_and_filter(self):
        p = self.run_tool("mount")
        self.assertEqual(p.returncode, 0)
        self.assertRegex(p.stdout, r"(?m)^/\s+100\s+sdfsd \(rootfs\)$")
        self.assertRegex(p.stdout, r"(?m)^/tmp\s+200\s+tmpfsd \(tmpfs\)$")
        p = self.run_tool("mount", "-t", "tmpfs")
        self.assertIn("/tmp", p.stdout)
        self.assertNotIn("sdfsd", p.stdout)
        p = self.run_tool("mount", "-t", "rootfs")
        self.assertIn("sdfsd", p.stdout)
        self.assertNotIn("tmpfsd", p.stdout)
        p = self.run_tool("mount", "-t", "nonexistent")
        self.assertEqual((p.returncode, p.stdout), (0, ""))
        p = self.run_tool("mount", "extra")
        self.assertNotEqual(p.returncode, 0)


class UmountTest(Base):
    def test_success_busy_missing(self):
        p = self.run_tool("umount", "/tmp")
        self.assertEqual(p.returncode, 0)
        self.assertIn("/tmp: unmounted", p.stdout)
        p = self.run_tool("umount", "/tmp/")
        self.assertEqual(p.returncode, 0)
        p = self.run_tool("umount", "-l", "/tmp")
        self.assertEqual(p.returncode, 0)
        p = self.run_tool("umount", "/")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("busy", p.stderr)
        p = self.run_tool("umount", "/nope")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not mounted", p.stderr)
        self.assertNotEqual(self.run_tool("umount").returncode, 0)
        self.assertNotEqual(self.run_tool("umount", "-Z", "/tmp").returncode, 0)


class WhoamiTest(Base):
    def test_whoami(self):
        p = self.run_tool("whoami")
        self.assertEqual(p.returncode, 0)
        import pwd
        try:
            expected = pwd.getpwuid(os.geteuid()).pw_name
        except KeyError:
            expected = os.environ.get("USER") or os.environ.get("LOGNAME")
        self.assertEqual(p.stdout.strip(), expected)
        self.assertNotEqual(self.run_tool("whoami", "extra").returncode, 0)
        self.assertEqual(self.run_tool("whoami", "--help").returncode, 0)


class UnameTest(Base):
    def test_options(self):
        p = self.run_tool("uname")
        self.assertEqual(p.returncode, 0)
        s = p.stdout.strip()
        self.assertTrue(s)
        self.assertEqual(self.run_tool("uname", "-s").stdout, p.stdout)
        self.assertEqual(self.run_tool("uname", "--kernel-name").stdout, p.stdout)
        for opt in ("-n", "-r", "-v", "-m"):
            q = self.run_tool("uname", opt)
            self.assertEqual(q.returncode, 0)
            self.assertTrue(q.stdout.strip())
        self.assertEqual(self.run_tool("uname", "-o").stdout, "EwokOS\n")
        q = self.run_tool("uname", "-a")
        self.assertEqual(q.returncode, 0)
        for opt in ("-s", "-n", "-r", "-v", "-m"):
            self.assertIn(self.run_tool("uname", opt).stdout.strip(), q.stdout)
        q = self.run_tool("uname", "-sn")
        self.assertEqual(q.stdout.strip(), self.run_tool("uname", "-s").stdout.strip() + " " + self.run_tool("uname", "-n").stdout.strip())
        self.assertNotEqual(self.run_tool("uname", "-Z").returncode, 0)
        self.assertNotEqual(self.run_tool("uname", "extra").returncode, 0)


class DateTest(Base):
    def env(self):
        e = os.environ.copy()
        e["TZ"] = "UTC"
        return e

    def test_epoch_default_and_formats(self):
        e = self.env()
        self.assertEqual(self.run_tool("date", "-u", "-d", "@0", env=e).stdout,
                         "Thu Jan  1 00:00:00 UTC 1970\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "@0", "+%Y-%m-%d", env=e).stdout, "1970-01-01\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "@0", "+%s", env=e).stdout, "0\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "@0", "+%F %T", env=e).stdout,
                         "1970-01-01 00:00:00\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "@0", "+%a|%A|%b|%B|%j|%u|%w|%p|%P|%y|%C|%e", env=e).stdout,
                         "Thu|Thursday|Jan|January|001|4|4|AM|am|70|19| 1\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "@0", "+%N %z %:z %Z", env=e).stdout,
                         "000000000 +0000 +00:00 UTC\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "@0", "+100%%", env=e).stdout, "100%\n")
        self.assertEqual(self.run_tool("date", "-u", "-R", "-d", "@0", env=e).stdout,
                         "Thu, 01 Jan 1970 00:00:00 +0000\n")

    def test_parse_forms(self):
        e = self.env()
        epoch = calendar.timegm((2020, 1, 2, 3, 4, 5, 0, 0, 0))
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "+%s", env=e).stdout,
                         "%d\n" % epoch)
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02T03:04:05Z", "+%s", env=e).stdout,
                         "%d\n" % epoch)
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02T03:04:05+02:00", "+%s", env=e).stdout,
                         "%d\n" % (epoch - 7200))
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02", "+%H:%M:%S", env=e).stdout,
                         "00:00:00\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "@1000000000", "+%Y-%m-%d", env=e).stdout,
                         "2001-09-09\n")

    def test_iso_rfc_reference_relative(self):
        e = self.env()
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "-Iseconds", env=e).stdout,
                         "2020-01-02T03:04:05+00:00\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "-I", env=e).stdout,
                         "2020-01-02\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "--iso-8601=minutes", env=e).stdout,
                         "2020-01-02T03:04+00:00\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "--iso-8601=hours", env=e).stdout,
                         "2020-01-02T03+00:00\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "--iso-8601=ns", env=e).stdout,
                         "2020-01-02T03:04:05.000000000+00:00\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "--rfc-3339=date", env=e).stdout,
                         "2020-01-02\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "--rfc-3339=seconds", env=e).stdout,
                         "2020-01-02 03:04:05+00:00\n")
        self.assertEqual(self.run_tool("date", "-u", "-d", "2020-01-02 03:04:05", "--rfc-3339=ns", env=e).stdout,
                         "2020-01-02 03:04:05.000000000+00:00\n")
        f = self.write("f", "x")
        os.utime(f, (1234567890, 1234567890))
        self.assertEqual(self.run_tool("date", "-u", "-r", "f", "+%s", env=e).stdout, "1234567890\n")
        now = int(time.time())
        p = self.run_tool("date", "-u", "-d", "yesterday", "+%s", env=e)
        self.assertLessEqual(abs(int(p.stdout.strip()) - (now - 86400)), 3)
        p = self.run_tool("date", "-u", "-d", "2 days ago", "+%s", env=e)
        self.assertLessEqual(abs(int(p.stdout.strip()) - (now - 2 * 86400)), 3)
        p = self.run_tool("date", "-u", "-d", "tomorrow", "+%s", env=e)
        self.assertLessEqual(abs(int(p.stdout.strip()) - (now + 86400)), 3)

    def test_errors(self):
        e = self.env()
        self.assertNotEqual(self.run_tool("date", "-d", "nonsense", env=e).returncode, 0)
        self.assertNotEqual(self.run_tool("date", "-s", "nonsense", env=e).returncode, 0)
        self.assertNotEqual(self.run_tool("date", "extra", env=e).returncode, 0)
        self.assertNotEqual(self.run_tool("date", "-d", env=e).returncode, 0)
        self.assertNotEqual(self.run_tool("date", "-Ibad", env=e).returncode, 0)
        self.assertNotEqual(self.run_tool("date", "--rfc-3339=bad", env=e).returncode, 0)



if __name__ == "__main__":
    compile_all()
    unittest.main(verbosity=2)
