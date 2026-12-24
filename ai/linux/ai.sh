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
# Security: AI only proposes commands; a command runs in the current shell only after the user enters y/Y as the first
#   character. It is never executed automatically.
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
    case "$cmd" in
        *'&&'*)
            return "$_ewok_drain_rc"
            ;;
    esac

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

    # Only effective in interactive shells; the test bypass requires explicitly setting EWOK_AI_FORCE_TEST=1
    if [ "${EWOK_AI_FORCE_TEST:-0}" != "1" ]; then
        case $- in
            *i*) ;;
            *)
                _ewok_ai_not_found_msg "$cmd_name"
                return 127
                ;;
        esac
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

    # Reject control characters (\r, ESC, etc., except \t) before display and confirmation/execution to prevent terminal spoofing and carriage-return truncation injection
    # This check comes before the rest display below, so rest text accompanying the same proposal cannot print ESC etc. raw to the terminal
    if _ewok_ai_has_bad_ctrl "$proposal"; then
        printf 'AI proposal contains control characters (\\r, ESC, etc.); execution refused\n' >&2
        return 1
    fi

    if [ -n "$rest" ]; then
        printf '%s\n' "$rest"
    fi

    case "$proposal" in
        *'&&'*)
            printf 'AI proposal contains && (use ; to separate commands); execution cancelled: %s\n' "$proposal" >&2
            return 1
            ;;
    esac

    printf 'AI proposes to run: %s\n' "$proposal"
    printf 'Execute? [y/N] '

    ans=""
    if [ "${EWOK_AI_FORCE_TEST:-0}" = "1" ] && [ ! -t 0 ]; then
        IFS= read -r ans || ans=""
    elif (exec 3< /dev/tty) 2>/dev/null; then
        # When /dev/tty can be opened, read only once: EOF or a read failure is treated as cancellation, without falling back to fd 0 and blocking twice
        IFS= read -r ans 2>/dev/null < /dev/tty || ans=""
    else
        IFS= read -r ans || ans=""
    fi

    case "$ans" in
        y*|Y*) ;;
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
            ;;
    esac
elif [ -n "${ZSH_VERSION:-}" ]; then
    if [[ -o interactive ]]; then
        typeset -ga precmd_functions
        precmd_functions=(_ewok_ai_drain_approved ${precmd_functions:#_ewok_ai_drain_approved})
    fi
fi
