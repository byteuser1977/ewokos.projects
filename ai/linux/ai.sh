# EwokOS AI shell integration (Linux bash / zsh command_not_found hook).
#
# Usage (add to the corresponding shell rc file and reopen the shell, or source manually):
#   bash (~/.bashrc):   source /path/to/projects/ai/linux/ai.sh
#   zsh  (~/.zshrc):    source /path/to/projects/ai/linux/ai.sh
#
# Environment variable switches:
#   EWOK_AI_SHELL=0       Disable the AI hook (command not found returns 127 directly without calling AI); enabled by default
#   EWOK_AI_BIN=<path>    Specify the ai executable path (defaults to looking up ai via PATH)
#   EWOK_AI_FORCE_TEST=1  Test bypass: allows non-interactive shells to invoke the hook manually and read confirmation input from non-tty stdin
#
# Note (bash history expansion `!` interception): interactive bash enables history expansion by default (`set -H`),
#   so input such as `!cmd` is intercepted by `!` history expansion before reaching command_not_found_handle. To let `!cmd`
#   reach the `!` branch of this script, run `set +H` to disable history expansion first, or enter `'!cmd'` with single quotes.
#
# Security: AI only proposes commands; a command runs in the current shell only after the user confirms with y/Y
#   on the controlling terminal (/dev/tty). It is never executed automatically. Non-interactive shells, script mode
#   (bash -i script / zsh -i script), and piped/non-tty stdin always exit 127 without calling AI or prompting.
#   bash officially runs command_not_found_handle in a separate subshell environment (inside the function BASHPID != $$, while $$ is
#   still the outer main shell PID); the zsh command_not_found_handler for external commands also runs in a forked subshell ($$ is still the main shell PID).
#   Therefore, when bash detects a subshell and for zsh handlers in all cases, this script does not eval directly, but atomically writes to
#   this shell's dedicated approved queue `$HOME/.ai/approved/queue-$$.cmd` (0600) and returns 0; the interactive main shell's PROMPT_COMMAND (bash) or
#   precmd_functions (zsh) then calls _ewok_ai_drain_approved to claim, validate, and execute it in the main shell immediately before returning to the prompt.

# All early-exit 127 paths in both bash and zsh branches print a native-style command not found message, avoiding a silent return to the prompt for interactive users
_ewok_ai_not_found_msg() {
    if { [ -n "${BASH_VERSION:-}" ] || [ -n "${ZSH_VERSION:-}" ]; } && [ -n "${1:-}" ]; then
        printf '%s: command not found\n' "$1" >&2
    fi
}

# Returns 0 if the string contains any C0 control character other than \t (including \r, \n, ESC) or DEL (0x7f), otherwise 1
_ewok_ai_has_bad_ctrl() {
    local LC_ALL=C
    case ${1-} in
        *[$'\x01'-$'\x08'$'\x0a'-$'\x1f'$'\x7f']*) return 0 ;;
        *) return 1 ;;
    esac
}

# Merge custom deny_commands entries from the same 4 policy/config sources as Config::load
# (/etc/ai/ai.json, /etc/ai/policy.json, $HOME/.ai/ai.json, $HOME/.ai/policy.json).
# Symlinked config files are skipped; output is newline-separated command names.
_ewok_ai_policy_deny_commands() {
    local f out part
    out=""
    for f in /etc/ai/ai.json /etc/ai/policy.json "${HOME:-}/.ai/ai.json" "${HOME:-}/.ai/policy.json"; do
        [ -n "$f" ] || continue
        [ -f "$f" ] && [ ! -L "$f" ] || continue
        part=$(LC_ALL=C awk '
            { text = text $0 "\n" }
            END {
                key = "\"deny_commands\""
                pos = 1
                L = length(text)
                while (pos <= L) {
                    k = index(substr(text, pos), key)
                    if (k == 0) break
                    pos = pos + k - 1 + length(key)
                    while (pos <= L && substr(text, pos, 1) ~ /[ \t\r\n:]/) pos++
                    if (substr(text, pos, 1) != "[") continue
                    pos++
                    while (pos <= L) {
                        c = substr(text, pos, 1)
                        if (c == "]") { pos++; break }
                        if (c == "\"") {
                            pos++
                            val = ""
                            while (pos <= L) {
                                c = substr(text, pos, 1)
                                pos++
                                if (c == "\\") {
                                    val = val substr(text, pos, 1)
                                    pos++
                                    continue
                                }
                                if (c == "\"") break
                                val = val c
                            }
                            if (val != "") print val
                            continue
                        }
                        pos++
                    }
                }
            }
        ' "$f" 2>/dev/null) || continue
        if [ -n "$part" ]; then
            if [ -n "$out" ]; then
                out="$out
$part"
            else
                out="$part"
            fi
        fi
    done
    printf '%s' "$out"
}

# Secondary guard aligned with ai-core tools/guards.rs and ai_bridge.c guard_proposal:
# rejects controls/&&/unquoted redirection, default+custom deny_commands, mkfs.*, rm -r + absolute path, dd of=; uses shell.c ';' rules.
# Returns 0 when allowed, non-zero when rejected (reason printed to stderr).
_ewok_ai_guard_cmd() {
    local _ewok_extra_deny
    _ewok_extra_deny=$(_ewok_ai_policy_deny_commands 2>/dev/null) || _ewok_extra_deny=""
    printf '%s\n' "${1-}" | EWOK_AI_EXTRA_DENY="$_ewok_extra_deny" LC_ALL=C awk '
    function reject(msg) {
        print "AI proposal rejected by shell guard: " msg "; proposal rejected" > "/dev/stderr"
        exit 1
    }
    function is_env_assignment(tok) {
        return tok ~ /^[A-Za-z_][A-Za-z0-9_]*=/
    }
    # Match EwokOS rm.c expand_long_option(): "recursive" is the only long option
    # starting with r, so any --r... unambiguous prefix enables recursion.
    function rm_long_is_recursive(t,    name, eq) {
        if (substr(t, 1, 2) != "--") return 0
        name = substr(t, 3)
        eq = index(name, "=")
        if (eq > 0) name = substr(name, 1, eq - 1)
        return (name != "" && index("recursive", name) == 1)
    }
    function rm_target_is_broad(t,    n, segs, k) {
        if (substr(t, 1, 1) == "/" || substr(t, 1, 1) == "~") return 1
        if (t == ".") return 1
        if (index(t, "*") > 0 || index(t, "?") > 0 || index(t, "[") > 0 || index(t, "]") > 0) return 1
        if (index(t, "$") > 0 || index(t, "`") > 0 || index(t, "(") > 0 || index(t, ")") > 0) return 1
        n = split(t, segs, "/")
        for (k = 1; k <= n; k++) if (segs[k] == "..") return 1
        return 0
    }
    function check_stage(stage,    n, pos, L, c, out, quoted, tok, i, j, head, p, recursive, broad, after_dd, t) {
        if (stage ~ /^[ \t\r\n]*$/) return
        n = 0
        pos = 1
        L = length(stage)
        while (n < 64) {
            while (pos <= L) {
                c = substr(stage, pos, 1)
                if (c != " " && c != "\t" && c != "\n") break
                pos++
            }
            if (pos > L) break
            out = ""
            quoted = 0
            while (pos <= L) {
                c = substr(stage, pos, 1)
                pos++
                if (!quoted && (c == " " || c == "\t" || c == "\n")) break
                if (c == "\"") { quoted = !quoted; continue }
                if (c == "\\" && pos <= L) { c = substr(stage, pos, 1); pos++ }
                out = out c
            }
            n++
            tok[n] = out
        }
        if (n == 0) reject("subcommand is empty; failing closed")
        i = 1
        while (i <= n && is_env_assignment(tok[i])) i++
        if (i > n) reject("subcommand contains only environment assignments; failing closed")
        head = tok[i]
        while ((p = index(head, "/")) > 0) head = substr(head, p + 1)
        if (head == "") reject("subcommand executable name is empty; failing closed")
        if ((head in deny) || head ~ /^mkfs\./) reject("deny_commands safeguard matched: " head)
        if (head == "cd") saw_cd = 1
        if (head == "rm") {
            recursive = 0
            broad = 0
            after_dd = 0
            for (j = i + 1; j <= n; j++) {
                t = tok[j]
                if (!after_dd && t == "--") { after_dd = 1; continue }
                if (!after_dd && substr(t, 1, 2) == "--") {
                    if (rm_long_is_recursive(t)) recursive = 1
                    continue
                }
                if (!after_dd && substr(t, 1, 1) == "-" && length(t) > 1) {
                    if (index(t, "r") > 0 || index(t, "R") > 0) recursive = 1
                    continue
                }
                if (rm_target_is_broad(t)) broad = 1
            }
            if (recursive) saw_recursive_rm = 1
            if (recursive && broad) reject("rm recursive flag combined with a broad target (absolute path, home, parent path, or wildcard)")
        }
        if (head == "dd") {
            for (j = i + 1; j <= n; j++) {
                if (substr(tok[j], 1, 3) == "of=") reject("dd of= write target is not allowed")
            }
        }
    }
    function check_segment(seg,    L, c, stage_start, inq, k) {
        # Match shell.c exec_segment and ai_bridge.c guard_exec_segment byte-for-byte:
        # trim leading space/tab only, skip empty or hash, strip one at-sign (no re-trim), strip one trailing ampersand.
        sub(/^[ \t]+/, "", seg)
        if (seg == "" || substr(seg, 1, 1) == "#") return
        if (substr(seg, 1, 1) == "@") seg = substr(seg, 2)
        L = length(seg)
        if (L > 0 && substr(seg, L, 1) == "&") {
            seg = substr(seg, 1, L - 1)
        }
        if (seg ~ /^[ \t\r\n]*$/) return
        stage_start = 1
        inq = 0
        for (k = 1; k <= L; k++) {
            c = substr(seg, k, 1)
            if (c == "\"") {
                inq = !inq
            } else if (!inq && c == "|") {
                check_stage(substr(seg, stage_start, k - stage_start))
                stage_start = k + 1
            }
        }
        check_stage(substr(seg, stage_start))
    }
    BEGIN {
        deny["reboot"] = 1; deny["halt"] = 1; deny["poweroff"] = 1; deny["shutdown"] = 1
        deny["mkfs"] = 1; deny["passwd"] = 1; deny["su"] = 1; deny["sudo"] = 1
        deny["mount"] = 1; deny["umount"] = 1
        n_extra = split(ENVIRON["EWOK_AI_EXTRA_DENY"], extra_list, "\n")
        for (i = 1; i <= n_extra; i++) {
            if (extra_list[i] != "") deny[extra_list[i]] = 1
        }
        saw_cd = 0; saw_recursive_rm = 0
    }
    { cmd = $0 }
    END {
        if (cmd ~ /^[ \t\r\n]*$/) reject("command is empty")
        if (length(cmd) > 1024) reject("command exceeds the 1024-byte limit")
        if (index(cmd, "&&") > 0) reject("command contains && (use ; to separate commands)")
        inq = 0
        for (i = 1; i <= length(cmd); i++) {
            c = substr(cmd, i, 1)
            if (c == "\"") {
                inq = !inq
            } else if (!inq && (c == ">" || c == "<")) {
                reject("command contains shell redirection (> or <)")
            }
        }
        cur = ""
        ind = 0
        # Match EwokOS shell.c find_unquoted_semicolon and Rust/C guards: only double quote toggles semicolon quoting.
        for (i = 1; i <= length(cmd); i++) {
            c = substr(cmd, i, 1)
            if (c == "\"") { ind = !ind; cur = cur c; continue }
            if (!ind && c == ";") { check_segment(cur); cur = ""; continue }
            cur = cur c
        }
        check_segment(cur)
        if (saw_cd && saw_recursive_rm) reject("recursive rm combined with cd in the same proposal")
    }
    '
}

# Validate and prepare the approved queue directory (0700, not a symlink, owned by the current EUID); print the directory path on success
_ewok_ai_approved_dir() {
    local dir euid meta

    euid=${EUID:-}
    if [ -z "$euid" ]; then
        euid=$(id -u 2>/dev/null) || return 1
    fi

    if [ -n "${HOME:-}" ]; then
        if [ -L "$HOME/.ai" ]; then
            return 1
        fi
        if [ -e "$HOME/.ai" ] && [ ! -d "$HOME/.ai" ]; then
            return 1
        fi
        dir="$HOME/.ai/approved"
    else
        dir="/tmp/.ewok-ai-approved-$euid"
    fi

    if [ -L "$dir" ]; then
        return 1
    fi
    if [ ! -e "$dir" ]; then
        (umask 077; mkdir -p "$dir") 2>/dev/null || return 1
    fi
    if [ ! -d "$dir" ] || [ -L "$dir" ]; then
        return 1
    fi

    if [ -n "${HOME:-}" ]; then
        if [ -L "$HOME/.ai" ] || [ ! -d "$HOME/.ai" ]; then
            return 1
        fi
        meta=$(stat -c '%u %a' "$HOME/.ai" 2>/dev/null) || return 1
        if [ "${meta%% *}" != "$euid" ]; then
            return 1
        fi
        chmod 700 "$HOME/.ai" 2>/dev/null || return 1
        meta=$(stat -c '%u %a' "$HOME/.ai" 2>/dev/null) || return 1
        if [ "$meta" != "$euid 700" ]; then
            return 1
        fi
    fi

    meta=$(stat -c '%u %a' "$dir" 2>/dev/null) || return 1
    if [ "${meta%% *}" != "$euid" ]; then
        return 1
    fi
    chmod 700 "$dir" 2>/dev/null || return 1
    meta=$(stat -c '%u %a' "$dir" 2>/dev/null) || return 1
    if [ "$meta" != "$euid 700" ]; then
        return 1
    fi

    printf '%s\n' "$dir"
}

# Atomically deliver the queue file inside a subshell after confirmation (both the filename and first line are bound to the main shell PID `$$`)
_ewok_ai_enqueue_approved() {
    local proposal=$1 dir qfile tmp old_umask rc

    dir=$(_ewok_ai_approved_dir) || return 1
    if [ -z "$dir" ]; then
        return 1
    fi
    qfile="$dir/queue-$$.cmd"

    old_umask=$(umask)
    umask 077
    tmp=$(mktemp "$dir/.queue-$$.XXXXXX" 2>/dev/null) || tmp=""
    umask "$old_umask"

    if [ -z "$tmp" ] || [ ! -f "$tmp" ] || [ -L "$tmp" ]; then
        if [ -n "$tmp" ]; then
            rm -f "$tmp" 2>/dev/null
        fi
        return 1
    fi

    rc=1
    if printf '%s\n%s\n' "$$" "$proposal" > "$tmp" 2>/dev/null && chmod 600 "$tmp" 2>/dev/null; then
        if mv -f "$tmp" "$qfile" 2>/dev/null; then
            rc=0
        fi
    fi
    if [ "$rc" -ne 0 ]; then
        rm -f "$tmp" 2>/dev/null
    fi
    return "$rc"
}

# PROMPT_COMMAND (bash) / precmd_functions (zsh) hook: claim and execute approved queue commands before the interactive main shell returns to the prompt
_ewok_ai_drain_approved() {
    local _ewok_drain_rc=$?
    local dir qfile claim meta euid cmd eval_rc
    local _qpid="" _qcmd="" _qextra="" _qok1=0 _qok2=0 _qok3=0
    local EWOK_AI_IN_HOOK

    # Guards: bash requires the main environment (BASHPID == $$), interactive, and not a bash -c execution string; zsh requires interactive (precmd runs in the main shell)
    if [ -n "${BASH_VERSION:-}" ]; then
        if [ "${BASHPID:-$$}" != "$$" ]; then
            return "$_ewok_drain_rc"
        fi
        case $- in
            *i*) ;;
            *) return "$_ewok_drain_rc" ;;
        esac
        if [ -n "${BASH_EXECUTION_STRING:-}" ]; then
            return "$_ewok_drain_rc"
        fi
    elif [ -n "${ZSH_VERSION:-}" ]; then
        if [[ ! -o interactive ]]; then
            return "$_ewok_drain_rc"
        fi
    else
        return "$_ewok_drain_rc"
    fi

    euid=${EUID:-}
    if [ -z "$euid" ]; then
        euid=$(id -u 2>/dev/null) || return "$_ewok_drain_rc"
    fi

    if [ -n "${HOME:-}" ]; then
        dir="$HOME/.ai/approved"
    else
        dir="/tmp/.ewok-ai-approved-$euid"
    fi

    # Do not follow directory-level symlinks, and do not read or write any files in external directories (preserve the original $?)
    if [ -n "${HOME:-}" ] && [ -L "$HOME/.ai" ]; then
        return "$_ewok_drain_rc"
    fi
    if [ -L "$dir" ]; then
        return "$_ewok_drain_rc"
    fi

    qfile="$dir/queue-$$.cmd"

    # Fast return with builtins only when there is no queue file, preserving the $? on entry for the original PROMPT_COMMAND / subsequent precmd
    # If the queue file is a symlink, remove the link itself (without following the target) and then return
    if [ -L "$qfile" ]; then
        rm -f "$qfile" 2>/dev/null
        return "$_ewok_drain_rc"
    fi
    if [ ! -f "$qfile" ]; then
        return "$_ewok_drain_rc"
    fi

    # Atomically mv to a temporary claim name in the same directory to avoid duplicate consumption or concurrent reads/writes
    claim="$dir/.claim-$$.$RANDOM"
    if [ -e "$claim" ] || [ -L "$claim" ]; then
        return "$_ewok_drain_rc"
    fi
    if ! mv "$qfile" "$claim" 2>/dev/null; then
        return "$_ewok_drain_rc"
    fi

    # Validate regular file, not a symlink, owner uid == EUID, and mode == 0600; discard without executing if validation fails
    if [ ! -f "$claim" ] || [ -L "$claim" ]; then
        rm -f "$claim" 2>/dev/null
        return "$_ewok_drain_rc"
    fi
    meta=$(stat -c '%u %a' "$claim" 2>/dev/null) || meta=""
    if [ "$meta" != "$euid 600" ]; then
        rm -f "$claim" 2>/dev/null
        return "$_ewok_drain_rc"
    fi

    # Reject queue files containing NUL bytes (read swallows NUL, concatenating nu\0ll into null)
    if [ "$(wc -c < "$claim" 2>/dev/null)" != "$(LC_ALL=C tr -d '\000' < "$claim" 2>/dev/null | wc -c)" ]; then
        rm -f "$claim" 2>/dev/null
        return "$_ewok_drain_rc"
    fi

    # Exact two-line format: <main shell PID>\n<proposal>\n; any extra lines (including a third line without a trailing newline) or a missing newline is invalid
    {
        IFS= read -r _qpid && _qok1=1
        IFS= read -r _qcmd && _qok2=1
        if IFS= read -r _qextra || [ -n "$_qextra" ]; then _qok3=0; else _qok3=1; fi
    } 2>/dev/null < "$claim"

    # Remove the claim file before eval to prevent duplicate execution if eval triggers a nested prompt
    rm -f "$claim" 2>/dev/null

    if [ "$_qok1" -ne 1 ] || [ "$_qok2" -ne 1 ] || [ "$_qok3" -ne 1 ]; then
        return "$_ewok_drain_rc"
    fi
    if [ "$_qpid" != "$$" ]; then
        return "$_ewok_drain_rc"
    fi

    cmd=$_qcmd
    if [ -z "$cmd" ] || _ewok_ai_has_bad_ctrl "$cmd"; then
        return "$_ewok_drain_rc"
    fi
    if ! _ewok_ai_guard_cmd "$cmd" 2>/dev/null; then
        return "$_ewok_drain_rc"
    fi

    printf 'Executing approved command: %s\n' "$cmd"
    EWOK_AI_IN_HOOK=1
    eval "$cmd"
    eval_rc=$?
    return "$eval_rc"
}

_ewok_ai_shell_common() {
    local cmd_name ai_bin prompt out ai_rc line proposal rest ans

    cmd_name=${1:-}

    # Switch disabled: treat as not found directly, never call AI
    if [ "${EWOK_AI_SHELL:-1}" = "0" ]; then
        _ewok_ai_not_found_msg "$cmd_name"
        return 127
    fi

    # drain does not run inside a bash -c execution string (including bash -i -c, where BASH_EXECUTION_STRING is non-empty):
    # always exit 127 early at entry (no confirmation prompt, no AI call, no enqueue); only the manual hook test bypass
    # with EWOK_AI_FORCE_TEST=1 in the main process (BASHPID == $$, direct eval without enqueue) is allowed
    if [ -n "${BASH_EXECUTION_STRING:-}" ]; then
        if [ "${EWOK_AI_FORCE_TEST:-0}" != "1" ] || [ "${BASHPID:-$$}" != "$$" ]; then
            _ewok_ai_not_found_msg "$cmd_name"
            return 127
        fi
    fi

    # zsh -c / -i -c executes in a command-argument context; never prompt, call AI, or enqueue there
    if [ -n "${ZSH_VERSION:-}" ]; then
        case ":${ZSH_EVAL_CONTEXT:-}:" in
            *:cmdarg:*)
                _ewok_ai_not_found_msg "$cmd_name"
                return 127
                ;;
        esac
    fi

    # Only effective in interactive shells with a terminal stdin; the test bypass requires explicitly setting EWOK_AI_FORCE_TEST=1
    if [ "${EWOK_AI_FORCE_TEST:-0}" != "1" ]; then
        case $- in
            *i*) ;;
            *)
                _ewok_ai_not_found_msg "$cmd_name"
                return 127
                ;;
        esac
        # Piped/redirected stdin (non-tty) is non-interactive: never call AI or accept confirmation from it
        if [ ! -t 0 ]; then
            _ewok_ai_not_found_msg "$cmd_name"
            return 127
        fi
        # Script mode forced interactive (`bash -i script`, `zsh -i script`): early-exit 127 like other non-interactive paths.
        # bash keeps $0 as the script path; zsh exposes ZSH_SCRIPT (inside zsh functions $0 is the function name).
        if [ -n "${BASH_VERSION:-}" ]; then
            case "${0##*/}" in
                bash|-bash|sh|-sh|dash|-dash|ksh|-ksh|ash|-ash) ;;
                *)
                    _ewok_ai_not_found_msg "$cmd_name"
                    return 127
                    ;;
            esac
        elif [ -n "${ZSH_VERSION:-}" ] && [ -n "${ZSH_SCRIPT:-}" ]; then
            _ewok_ai_not_found_msg "$cmd_name"
            return 127
        fi
    fi

    # Recursion guard: returning 127 directly if re-entered inside the hook (including during eval of the proposed command)
    if [ "${EWOK_AI_IN_HOOK:-0}" = "1" ]; then
        _ewok_ai_not_found_msg "$cmd_name"
        return 127
    fi
    local EWOK_AI_IN_HOOK=1

    if [ "$#" -eq 0 ] || [ -z "$cmd_name" ]; then
        _ewok_ai_not_found_msg "$cmd_name"
        return 127
    fi

    # `!` prefix forces the original command (strip ! and execute directly, without entering AI)
    case "$cmd_name" in
        '!')
            _ewok_ai_not_found_msg "$cmd_name"
            return 127
            ;;
        '!'*)
            local stripped
            stripped=${cmd_name#!}
            shift
            command "$stripped" "$@"
            return $?
            ;;
    esac

    # Builtin/reserved word defense (normally never reaches command_not_found)
    case "$cmd_name" in
        exit|cd|export|history|set_stdio|quit)
            _ewok_ai_not_found_msg "$cmd_name"
            return 127
            ;;
    esac

    # Locate the ai executable
    if [ -n "${EWOK_AI_BIN:-}" ]; then
        ai_bin=$EWOK_AI_BIN
    else
        ai_bin=$(command -v ai 2>/dev/null) || ai_bin=""
        if [ -z "$ai_bin" ]; then
            ai_bin=""
        fi
    fi
    if [ -z "$ai_bin" ]; then
        _ewok_ai_not_found_msg "$cmd_name"
        return 127
    fi
    case "$ai_bin" in
        */*)
            if [ ! -x "$ai_bin" ]; then
                _ewok_ai_not_found_msg "$cmd_name"
                return 127
            fi
            ;;
        *)
            if ! command -v "$ai_bin" >/dev/null 2>&1; then
                _ewok_ai_not_found_msg "$cmd_name"
                return 127
            fi
            ;;
    esac

    # Join all arguments into a natural-language prompt; always pass it to ai ask via stdin to avoid a prompt starting with '-' being misparsed as an option
    local IFS=' '
    prompt="$*"
    if [ -z "$prompt" ]; then
        _ewok_ai_not_found_msg "$cmd_name"
        return 127
    fi

    out=$(printf '%s' "$prompt" | EWOK_AI_IN_HOOK=1 "$ai_bin" ask --mode shell --session "linux-$$")
    ai_rc=$?

    proposal=""
    rest=""
    while IFS= read -r line; do
        line=${line%$'\r'}
        case "$line" in
            @@EWOK_AI_CMD@@*)
                proposal=${line#@@EWOK_AI_CMD@@}
                ;;
            *)
                if [ -n "$rest" ]; then
                    rest="$rest
$line"
                else
                    rest="$line"
                fi
                ;;
        esac
    done <<< "$out"

    # Fall back to the original command not found behavior when ai fails
    if [ "$ai_rc" -ne 0 ]; then
        _ewok_ai_not_found_msg "$cmd_name"
        return 127
    fi

    # Plain-text answer: display it as-is to the user and consider it handled
    if [ -z "$proposal" ]; then
        if [ -n "$rest" ]; then
            printf '%s\n' "$rest"
            return 0
        fi
        _ewok_ai_not_found_msg "$cmd_name"
        return 127
    fi

    # Reject C0/DEL controls (except tab) before display and confirmation/execution; fail closed if the input is not a single line.
    # This check comes before the rest display below, so rest text accompanying the same proposal cannot print ESC etc. raw to the terminal
    if _ewok_ai_has_bad_ctrl "$proposal"; then
        printf 'AI proposal contains control characters (\\r, ESC, etc.); execution refused\n' >&2
        return 1
    fi

    if [ -n "$rest" ]; then
        printf '%s\n' "$rest"
    fi

    if ! _ewok_ai_guard_cmd "$proposal"; then
        printf 'Execution cancelled: %s\n' "$proposal" >&2
        return 1
    fi

    printf 'AI proposes to run: %s\n' "$proposal"
    printf 'Execute? [y/N] '

    ans=""
    if [ "${EWOK_AI_FORCE_TEST:-0}" = "1" ] && [ ! -t 0 ]; then
        IFS= read -r ans || ans=""
    elif (exec 3< /dev/tty) 2>/dev/null; then
        # Read confirmation only from the controlling terminal; EOF or a read failure cancels without falling back to fd 0
        IFS= read -r ans 2>/dev/null < /dev/tty || ans=""
    else
        # No controlling terminal: fail closed and cancel (never read confirmation from a pipe/file on fd 0)
        ans=""
    fi

    # Trim surrounding whitespace, then accept only an exact y/Y (not yes/yxxx).
    ans="${ans#"${ans%%[![:space:]]*}"}"
    ans="${ans%"${ans##*[![:space:]]}"}"
    case "$ans" in
        y|Y) ;;
        *)
            printf 'Cancelled\n'
            return 1
            ;;
    esac

    # The zsh command_not_found_handler runs external commands in a forked subshell (independent of $ZSH_SUBSHELL detection):
    # always write to the one-shot approved queue and return 0, letting the main shell precmd drain execute it in the current zsh
    if [ -n "${ZSH_VERSION:-}" ]; then
        if _ewok_ai_enqueue_approved "$proposal"; then
            printf 'Approved; will run in the current shell before returning to the prompt\n'
            return 0
        fi
        printf 'Failed to write the approved queue; command not executed\n' >&2
        return 1
    fi

    # bash runs command_not_found_handle in a separate subshell (BASHPID != $$):
    # write to the one-shot approved queue and return 0; the main shell PROMPT_COMMAND executes it before the prompt
    if [ -n "${BASH_VERSION:-}" ] && [ "${BASHPID:-$$}" != "$$" ]; then
        if [ -n "${BASH_EXECUTION_STRING:-}" ]; then
            _ewok_ai_not_found_msg "$cmd_name"
            return 127
        fi
        if _ewok_ai_enqueue_approved "$proposal"; then
            printf 'Approved; will run in the current shell before returning to the prompt\n'
            return 0
        fi
        printf 'Failed to write the approved queue; command not executed\n' >&2
        return 1
    fi

    eval "$proposal"
    return $?
}

command_not_found_handle() {
    _ewok_ai_shell_common "$@"
}

command_not_found_handler() {
    _ewok_ai_shell_common "$@"
}

# Register the drain only in interactive shells: bash chains into PROMPT_COMMAND (preserving the original command and exit code semantics),
# zsh deduplicates its addition to precmd_functions (preserving user precmd functions and other hooks in the array)
if [ -n "${BASH_VERSION:-}" ]; then
    case $- in
        *i*)
            if [ "${_ewok_ai_prompt_hook_installed:-0}" != "1" ]; then
                _ewok_ai_prompt_hook_installed=1
                _ewok_ai_orig_prompt_command=${PROMPT_COMMAND:-}
                if [ -n "$_ewok_ai_orig_prompt_command" ]; then
                    PROMPT_COMMAND="_ewok_ai_drain_approved; $_ewok_ai_orig_prompt_command"
                else
                    PROMPT_COMMAND="_ewok_ai_drain_approved"
                fi
            fi
            # Remove any stale queue left for this shell PID by a previous source/session
            if [ -n "${HOME:-}" ] && [ ! -L "$HOME/.ai" ] && [ -d "$HOME/.ai/approved" ] && [ ! -L "$HOME/.ai/approved" ]; then
                _ewok_stale_q="$HOME/.ai/approved/queue-$$.cmd"
                if [ -f "$_ewok_stale_q" ] && [ ! -L "$_ewok_stale_q" ]; then
                    rm -f "$_ewok_stale_q" 2>/dev/null
                fi
                unset _ewok_stale_q
            fi
            ;;
    esac
elif [ -n "${ZSH_VERSION:-}" ]; then
    if [[ -o interactive ]]; then
        typeset -ga precmd_functions
        precmd_functions=(_ewok_ai_drain_approved ${precmd_functions:#_ewok_ai_drain_approved})
        # Remove any stale queue left for this shell PID by a previous source/session
        if [ -n "${HOME:-}" ] && [ ! -L "$HOME/.ai" ] && [ -d "$HOME/.ai/approved" ] && [ ! -L "$HOME/.ai/approved" ]; then
            _ewok_stale_q="$HOME/.ai/approved/queue-$$.cmd"
            if [ -f "$_ewok_stale_q" ] && [ ! -L "$_ewok_stale_q" ]; then
                rm -f "$_ewok_stale_q" 2>/dev/null
            fi
            unset _ewok_stale_q
        fi
    fi
fi
