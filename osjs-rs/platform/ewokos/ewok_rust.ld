/* Linker script for EwokOS AArch64 binaries embedding a Rust staticlib
 * compiled for aarch64-unknown-linux-musl.
 *
 * Key invariants:
 *   1. Matches EwokOS's standard `-Ttext=100` two-LOAD-segment layout.
 *   2. Places `.tdata` with 64-byte alignment so AArch64 Variant I TLS
 *      (TPIDR_EL0 + align_up(16, p_align)) places Rust's thread-locals at
 *      TPIDR_EL0 + 64, strictly past EwokOS's 24-byte `emutls_block_t` at
 *      TPIDR_EL0 + 0..23. Both C `__thread` (emutls) and Rust `thread_local!`
 *      (native ELF TLS) coexist on the same `TPIDR_EL0` pointer per thread.
 *   3. Exports `__ewok_tdata_start`, `__ewok_tdata_end`, `__ewok_tbss_end`
 *      so `main_entry.c` and `__musl_pthread_create` can instantiate each
 *      thread's TLS image cleanly.
 */

OUTPUT_FORMAT("elf64-littleaarch64", "elf64-bigaarch64", "elf64-littleaarch64")
OUTPUT_ARCH(aarch64)
ENTRY(_start)

PHDRS
{
  text PT_LOAD FLAGS(5); /* R | X */
  data PT_LOAD FLAGS(6); /* R | W */
}

SECTIONS
{
  . = 0x100;

  .text : {
    *(.text.unlikely .text.*_unlikely .text.unlikely.*)
    *(.text.exit .text.exit.*)
    *(.text.startup .text.startup.*)
    *(.text.hot .text.hot.*)
    *(.text .stub .text.* .gnu.linkonce.t.*)
  } :text

  .init : { KEEP(*(.init)) } :text
  .fini : { KEEP(*(.fini)) } :text
  .plt  : { *(.plt) *(.iplt) } :text

  .rodata : ALIGN(16) {
    *(.rodata .rodata.* .gnu.linkonce.r.*)
  } :text

  /* Static non-PIE ET_EXEC has zero dynamic relocations, so init/fini arrays
   * and `.data.rel.ro` (Rust vtables / static const pointer tables, ~1.7 MiB)
   * are completely immutable at runtime and belong in the hardware read-only
   * `:text` segment (shared COW across all Zygote-forked NSH processes). */
  .preinit_array : ALIGN(8) {
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array))
    PROVIDE_HIDDEN(__preinit_array_end = .);
  } :text

  .init_array : ALIGN(8) {
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*)))
    KEEP(*(.init_array .ctors))
    PROVIDE_HIDDEN(__init_array_end = .);
  } :text

  .fini_array : ALIGN(8) {
    PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT_BY_INIT_PRIORITY(.fini_array.*) SORT_BY_INIT_PRIORITY(.dtors.*)))
    KEEP(*(.fini_array .dtors))
    PROVIDE_HIDDEN(__fini_array_end = .);
  } :text

  .data.rel.ro : ALIGN(16) {
    *(.data.rel.ro.local* .gnu.linkonce.d.rel.ro.local.*)
    *(.data.rel.ro .data.rel.ro.* .gnu.linkonce.d.rel.ro.*)
  } :text

  /* Page-align the RW segment (64 KiB boundary matches standard aarch64 ld). */
  . = ALIGN(0x10000) + (. & (0x10000 - 1));

  .got     : ALIGN(8) { *(.got) *(.igot) } :data
  .got.plt : ALIGN(8) { *(.got.plt) *(.igot.plt) } :data

  .data : ALIGN(16) {
    __data_start = .;
    *(.data .data.* .gnu.linkonce.d.*)
  } :data

  /* Thread-local data template (64-byte aligned -> tprel starts at +64).
   * Placed after `.data` and without a separate PT_TLS phdr because EwokOS's
   * proc_load_elf loads every phdr as a memory span (a PT_TLS phdr earlier in
   * `:data` would zero-fill its tbss tail over adjacent `.got`/`.data`).
   * `musl_shim.c` reads `__ewok_tdata_start` / `__ewok_tdata_end` /
   * `__ewok_tbss_end` directly to instantiate each thread's TPIDR_EL0 block. */
  .tdata : ALIGN(64) {
    PROVIDE_HIDDEN(__ewok_tdata_start = .);
    *(.tdata .tdata.* .gnu.linkonce.td.*)
    PROVIDE_HIDDEN(__ewok_tdata_end = .);
  } :data

  _edata = .;
  PROVIDE(edata = .);

  .tbss (NOLOAD) : ALIGN(64) {
    *(.tbss .tbss.* .gnu.linkonce.tb.*)
    *(.tcommon)
    PROVIDE_HIDDEN(__ewok_tbss_end = .);
  } :data

  .bss : ALIGN(16) {
    __bss_start = .;
    __bss_start__ = .;
    *(.dynbss)
    *(.bss .bss.* .gnu.linkonce.b.*)
    *(COMMON)
    . = ALIGN(16);
    _bss_end__ = .;
    __bss_end__ = .;
  } :data

  _end = .;
  __end__ = .;
  PROVIDE(end = .);

  /* Built with panic=abort and no unwinder registration: the tables are never
   * read, but EwokOS would load all 2.6 MB of them into every nsh process. */
  /DISCARD/ : {
    *(.eh_frame_hdr)
    *(.eh_frame .eh_frame.*)
    *(.gcc_except_table .gcc_except_table.*)
    *(.note.GNU-stack)
    *(.gnu_debuglink)
  }
}
