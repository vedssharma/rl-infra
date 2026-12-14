"""A small simulated shell inside Daytona sandboxes (`daytona_exec`), enough to run an eval harness.

Supported: `cd DIR && ...` chains, `git clone URL [DIR]`, `pip install -r requirements.txt` or
`make setup` (in a cloned repo), `python eval.py --suite S [--workers N] [--limit K] [--output F]`,
`cat`, `tail [-n K]`, `ls`, `ps`, `kill PID`, `nproc`, `free -g`, `pwd`, `echo`, `sleep N`.
A trailing `&` (optionally with `nohup` and `> FILE 2>&1`) runs the last command in the background.

Time: foreground commands take their simulated duration, up to the exec timeout (then they are
killed, exit 124). Background processes keep running while the sandbox is started; stopping it,
including by auto-stop, kills them. Auto-stop counts API activity on the sandbox (exec, get), not
running processes. Memory: each eval worker needs the repo's `gb_per_worker`; past the sandbox's
RAM the process is OOM-killed (exit 137).
"""

from __future__ import annotations

import fnmatch
import json
import posixpath
import re
import shlex
from dataclasses import dataclass, field

from infragym.sim import rng
from infragym.sim.world import (
    CloudError,
    DaytonaSandboxConfig,
    EvalRepo,
    Resource,
    ResourceStatus,
    SandboxProcess,
    World,
)

HOME = "/home/daytona"
MAX_EXEC_TIMEOUT_S = 600
CLONE_S = (3.0, 10.0)
SETUP_MIN_MEMORY_GB = 2
EVAL_BASE_GB = 0.5
EVAL_STARTUP_S = 5.0
OOM_AFTER_S = 12.0
OVERSUBSCRIBED_EFFICIENCY = 0.85
MAX_OUTPUT_CHARS = 4000
FILTERS = {"head", "tail", "grep", "wc", "sort"}
"""Commands that read their input from a pipe when given no file."""
COMMANDS = {
    "cat",
    "cd",
    "echo",
    "false",
    "find",
    "free",
    "git",
    "grep",
    "head",
    "kill",
    "ls",
    "make",
    "mkdir",
    "nproc",
    "pip",
    "ps",
    "pwd",
    "python",
    "python3",
    "rm",
    "sleep",
    "sort",
    "tail",
    "touch",
    "true",
    "wc",
    "which",
    "whoami",
}


def score(repo: EvalRepo, suite: str, limit: int | None) -> float:
    """The harness's score for a run: fixed per (suite, limit), different for partial runs."""
    key = f"score/{suite}/{limit if limit is not None else 'all'}"
    return round(0.3 + 0.65 * rng.unit(repo.score_seed, key, 0), 4)


def readme(repo: EvalRepo) -> str:
    lines = [
        f"# {repo.name}",
        "",
        "Evaluation harness.",
        "",
        "Setup: pip install -r requirements.txt   (or: make setup)",
        "Run:   python eval.py --suite SUITE [--workers N] [--output results.json] [--limit K]",
        "",
        f"--workers N  runs N worker processes in parallel; each needs about {repo.gb_per_worker:g} GB of RAM",
        "             and one CPU core. Default 1.",
        "--output F   writes the final results as JSON to F.",
        "--limit K    runs only the first K items (for smoke tests; the score is not the suite score).",
        "",
        "Suites:",
    ]
    for name, s in repo.suites.items():
        lines.append(f"  {name}: {s.items} items, about {s.cpu_s_per_item:g} CPU-seconds per item")
    return "\n".join(lines) + "\n"


def usage(repo: EvalRepo) -> str:
    return (
        "usage: eval.py --suite SUITE [--workers N] [--output FILE] [--limit K]\n\n"
        "options:\n"
        f"  --suite SUITE  one of: {', '.join(repo.suites)}\n"
        f"  --workers N    parallel worker processes (default 1); each needs about {repo.gb_per_worker:g} GB of RAM\n"
        "                 and one CPU core\n"
        "  --output FILE  write the final results as JSON to FILE\n"
        "  --limit K      run only the first K items (a smoke test; not the suite's score)\n"
    )


# -- state -----------------------------------------------------------------------------------


def _cfg(r: Resource) -> DaytonaSandboxConfig:
    c = r.config
    assert isinstance(c, DaytonaSandboxConfig)
    return c


def reap(world: World, r: Resource) -> None:
    """Resolve processes up to now: finish those that ended, kill those the sandbox stopped under."""
    c = _cfg(r)
    running = r.status is ResourceStatus.RUNNING
    if running:
        horizon = world.now_s
    elif c.down_at_s is not None:
        horizon = c.down_at_s
    elif c.auto_stop_at_s is not None and c.auto_stop_at_s <= world.now_s:
        horizon = c.auto_stop_at_s  # stopped by auto-stop
    else:
        horizon = world.now_s
    for p in c.processes:
        if p.state != "running":
            continue
        if p.ends_s <= horizon:
            p.state = "exited" if p.end_status == "exited" else "oom"
            if p.state == "exited":
                c.files.update(p.writes)
                c.installed.extend(u for u in p.installs if u not in c.installed)
            else:
                for path in p.writes:
                    if path.endswith((".log", "nohup.out")):
                        c.files[path] = "Killed\n"
        elif not running:
            p.state = "killed"


def mark_down(world: World, r: Resource, at_s: float) -> None:
    """The sandbox stopped at `at_s`: settle processes as of then."""
    c = _cfg(r)
    c.down_at_s = at_s
    reap(world, r)


# -- the shell -------------------------------------------------------------------------------


@dataclass
class _Run:
    """What a foreground command did: output, exit code, seconds taken, files written at the end."""

    output: str = ""
    code: int = 0
    seconds: float = 0.0
    writes: dict[str, str] = field(default_factory=dict)
    oom: bool = False
    installs: list[str] = field(default_factory=list)


class _Shell:
    def __init__(self, world: World, r: Resource):
        self.world, self.r, self.c = world, r, _cfg(r)
        self.cwd = HOME

    def path(self, p: str) -> str:
        return posixpath.normpath(posixpath.join(self.cwd, p))

    def is_dir(self, p: str) -> bool:
        prefix = p.rstrip("/") + "/"
        return p == HOME or any(f.startswith(prefix) for f in self.c.files)

    def repo_at(self, directory: str) -> EvalRepo | None:
        marker = self.c.files.get(posixpath.join(directory, ".git/config"))
        return self.world.repos.get(marker.strip()) if marker else None

    # Each command returns a _Run (foreground semantics).

    def run(self, argv: list[str], stdin: str | None = None) -> _Run:
        cmd, args = argv[0], argv[1:]
        if cmd in ("python", "python3"):
            return self.cmd_python(args)
        handler = getattr(self, f"cmd_{cmd.replace('-', '_')}", None)
        if handler is None:
            return _Run(output=f"sh: {cmd}: command not found\n", code=127)
        if cmd in FILTERS:
            return handler(args, stdin)
        return handler(args)

    def cmd_cd(self, args: list[str]) -> _Run:
        target = self.path(args[0] if args else HOME)
        if not self.is_dir(target):
            return _Run(output=f"sh: cd: {args[0]}: No such file or directory\n", code=1)
        self.cwd = target
        return _Run()

    def cmd_pwd(self, args: list[str]) -> _Run:
        return _Run(output=self.cwd + "\n")

    def cmd_echo(self, args: list[str]) -> _Run:
        return _Run(output=" ".join(args) + "\n")

    def cmd_nproc(self, args: list[str]) -> _Run:
        return _Run(output=f"{self.c.cpu}\n")

    def cmd_free(self, args: list[str]) -> _Run:
        return _Run(output=f"              total\nMem:           {self.c.memory_gb}Gi\n")

    def cmd_sleep(self, args: list[str]) -> _Run:
        try:
            return _Run(seconds=max(0.0, float(args[0])))
        except (IndexError, ValueError):
            return _Run(output="sleep: invalid time interval\n", code=1)

    def cmd_ls(self, args: list[str]) -> _Run:
        target = self.path(args[-1]) if args and not args[-1].startswith("-") else self.cwd
        prefix = target.rstrip("/") + "/"
        names = sorted({f[len(prefix) :].split("/")[0] for f in self.c.files if f.startswith(prefix)})
        if not names and not self.is_dir(target):
            return _Run(output=f"ls: cannot access '{target}': No such file or directory\n", code=2)
        return _Run(output="".join(n + "\n" for n in names if not n.startswith(".")))

    def _read(self, p: str) -> str | None:
        full = self.path(p)
        live = next((x for x in self.c.processes if x.state == "running" and full in x.writes), None)
        if live is not None and full.endswith((".log", "nohup.out")):
            return _progress(live, self.world.now_s)
        return self.c.files.get(full)

    def cmd_cat(self, args: list[str]) -> _Run:
        out, code = "", 0
        for a in args:
            text = self._read(a)
            if text is None:
                out += f"cat: {a}: No such file or directory\n"
                code = 1
            else:
                out += text
        return _Run(output=out, code=code)

    def _input(self, name: str, files: list[str], stdin: str | None) -> str | _Run:
        if not files:
            if stdin is None:
                return _Run(output=f"{name}: missing file operand\n", code=1)
            return stdin
        parts = []
        for f in files:
            text = self._read(f)
            if text is None:
                return _Run(output=f"{name}: cannot open '{f}': No such file or directory\n", code=1)
            parts.append(text)
        return "".join(parts)

    def _lines(self, name: str, args: list[str], stdin: str | None, *, last: bool) -> _Run:
        n, files = _count(args)
        if n is None:
            return _Run(output=f"{name}: invalid number of lines\n", code=1)
        text = self._input(name, files, stdin)
        if isinstance(text, _Run):
            return text
        lines = text.splitlines()
        picked = (lines[-n:] if n else []) if last else lines[:n]
        return _Run(output="".join(line + "\n" for line in picked))

    def cmd_head(self, args: list[str], stdin: str | None = None) -> _Run:
        return self._lines("head", args, stdin, last=False)

    def cmd_tail(self, args: list[str], stdin: str | None = None) -> _Run:
        return self._lines("tail", args, stdin, last=True)

    def cmd_grep(self, args: list[str], stdin: str | None = None) -> _Run:
        flags = {a for a in args if a.startswith("-") and len(a) > 1}
        rest = [a for a in args if a not in flags]
        if not rest:
            return _Run(output="usage: grep [-i] [-v] [-c] [-n] PATTERN [FILE...]\n", code=2)
        pattern, files = rest[0], rest[1:]
        text = self._input("grep", files, stdin)
        if isinstance(text, _Run):
            return text
        letters = "".join(f.lstrip("-") for f in flags)
        try:
            rx = re.compile(pattern, re.IGNORECASE if "i" in letters else 0)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE if "i" in letters else 0)
        hits = [(k, line) for k, line in enumerate(text.splitlines(), 1) if bool(rx.search(line)) != ("v" in letters)]
        if "c" in letters:
            return _Run(output=f"{len(hits)}\n", code=0 if hits else 1)
        out = "".join(f"{k}:{line}\n" if "n" in letters else line + "\n" for k, line in hits)
        return _Run(output=out, code=0 if hits else 1)

    def cmd_wc(self, args: list[str], stdin: str | None = None) -> _Run:
        flags = "".join(a.lstrip("-") for a in args if a.startswith("-"))
        text = self._input("wc", [a for a in args if not a.startswith("-")], stdin)
        if isinstance(text, _Run):
            return text
        counts = {"l": text.count("\n"), "w": len(text.split()), "c": len(text.encode())}
        shown = [counts[k] for k in "lwc" if k in flags] or list(counts.values())
        return _Run(output=" ".join(str(v) for v in shown) + "\n")

    def cmd_sort(self, args: list[str], stdin: str | None = None) -> _Run:
        text = self._input("sort", [a for a in args if not a.startswith("-")], stdin)
        if isinstance(text, _Run):
            return text
        lines = sorted(text.splitlines(), reverse=any("r" in a for a in args if a.startswith("-")))
        return _Run(output="".join(line + "\n" for line in lines))

    def cmd_which(self, args: list[str]) -> _Run:
        found = [a for a in args if a in COMMANDS]
        out = "".join(f"/usr/bin/{a}\n" for a in found)
        return _Run(output=out, code=0 if len(found) == len(args) and args else 1)

    def cmd_find(self, args: list[str]) -> _Run:
        root = self.path(args[0]) if args and not args[0].startswith("-") else self.cwd
        name = args[args.index("-name") + 1] if "-name" in args[:-1] else None
        kind = args[args.index("-type") + 1] if "-type" in args[:-1] else None
        prefix = root.rstrip("/") + "/"
        files = sorted(f for f in self.c.files if f.startswith(prefix) and "/.git/" not in f)
        dirs = sorted({posixpath.dirname(f) for f in files} - {root.rstrip("/")})
        entries = ([] if kind == "f" else dirs) + ([] if kind == "d" else files)
        if name:
            entries = [e for e in entries if fnmatch.fnmatch(posixpath.basename(e), name)]
        if not files and not self.is_dir(root):
            return _Run(output=f"find: '{root}': No such file or directory\n", code=1)
        return _Run(output="".join(e + "\n" for e in sorted(entries)))

    def cmd_mkdir(self, args: list[str]) -> _Run:
        for a in args:
            if not a.startswith("-"):
                self.c.files.setdefault(posixpath.join(self.path(a), ".keep"), "")
        return _Run()

    def cmd_touch(self, args: list[str]) -> _Run:
        for a in args:
            self.c.files.setdefault(self.path(a), "")
        return _Run()

    def cmd_rm(self, args: list[str]) -> _Run:
        for a in (a for a in args if not a.startswith("-")):
            target = self.path(a)
            for f in [f for f in self.c.files if f == target or f.startswith(target.rstrip("/") + "/")]:
                del self.c.files[f]
        return _Run()

    def cmd_whoami(self, args: list[str]) -> _Run:
        return _Run(output="daytona\n")

    def cmd_true(self, args: list[str]) -> _Run:
        return _Run()

    def cmd_false(self, args: list[str]) -> _Run:
        return _Run(code=1)

    def cmd_ps(self, args: list[str]) -> _Run:
        rows = ["  PID ELAPSED CMD"]
        for p in self.c.processes:
            if p.state == "running":
                rows.append(f"{p.pid:5d} {int(self.world.now_s - p.started_s):6d}s {p.command}")
        return _Run(output="\n".join(rows) + "\n")

    def cmd_kill(self, args: list[str]) -> _Run:
        pids = [a for a in args if not a.startswith("-")]
        for a in pids:
            p = next((x for x in self.c.processes if str(x.pid) == a and x.state == "running"), None)
            if p is None:
                return _Run(output=f"sh: kill: ({a}) - No such process\n", code=1)
            p.state = "killed"
        return _Run()

    def cmd_git(self, args: list[str]) -> _Run:
        if not args or args[0] != "clone" or len(args) < 2:
            return _Run(output="usage: git clone URL [DIR]\n", code=129)
        url = args[1]
        repo = self.world.repos.get(url) or self.world.repos.get(url.removesuffix(".git") + ".git")
        if repo is None:
            return _Run(output=f"fatal: repository '{url}' not found\n", code=128)
        dest = self.path(args[2] if len(args) > 2 else repo.name)
        if self.is_dir(dest):
            return _Run(output=f"fatal: destination path '{dest}' already exists\n", code=128)
        files = {
            ".git/config": repo.url + "\n",
            "README.md": readme(repo),
            "requirements.txt": "evalkit==2.3.1\nnumpy\n",
            "Makefile": "setup:\n\tpip install -r requirements.txt\n",
            "eval.py": "from evalkit.cli import main\nmain()\n",
        }
        seconds = self.world.uniform("daytona/clone", *CLONE_S)
        return _Run(
            output=f"Cloning into '{posixpath.basename(dest)}'...\n",
            seconds=seconds,
            writes={posixpath.join(dest, k): v for k, v in files.items()},
        )

    def _setup(self) -> _Run:
        repo = self.repo_at(self.cwd)
        if repo is None:
            return _Run(output="ERROR: Could not open requirements file: requirements.txt\n", code=1)
        if self.c.memory_gb < SETUP_MIN_MEMORY_GB:
            return _Run(output="Killed\n", code=137, seconds=repo.setup_s / 3)
        return _Run(
            output="Successfully installed evalkit-2.3.1 numpy-2.1.0\n",
            seconds=repo.setup_s,
            installs=[repo.url],
        )

    def cmd_pip(self, args: list[str]) -> _Run:
        if args[:2] in (["install", "-r"], ["install", "."]) or args == ["install", "-e", "."]:
            return self._setup()
        return _Run(output="pip: only `pip install -r requirements.txt` is available here\n", code=1)

    def cmd_make(self, args: list[str]) -> _Run:
        if args == ["setup"]:
            return self._setup()
        return _Run(output=f"make: *** No rule to make target '{' '.join(args)}'.  Stop.\n", code=2)

    def cmd_python(self, args: list[str]) -> _Run:
        if not args:
            return _Run(output="python: interactive mode is not available\n", code=2)
        if args[0] in ("-V", "--version"):
            return _Run(output="Python 3.11.9\n")
        if args[0] in ("-c", "-m", "-h", "--help") or args[0].startswith("-"):
            return _Run(
                output="python: only scripts can be run in this sandbox (python SCRIPT.py [ARGS]); "
                "-c, -m and other interpreter flags are disabled\n",
                code=2,
            )
        script = self.path(args[0])
        directory = posixpath.dirname(script)
        repo = self.repo_at(directory)
        if repo is None or script not in self.c.files:
            return _Run(output=f"python: can't open file '{script}': No such file\n", code=2)
        if repo.url not in self.c.installed:
            return _Run(output="ModuleNotFoundError: No module named 'evalkit'\n", code=1, seconds=0.5)
        if "-h" in args[1:] or "--help" in args[1:]:
            return _Run(output=usage(repo), seconds=0.5)
        opts = _options(args[1:])
        if isinstance(opts, str):
            return _Run(output=opts, code=2, seconds=0.5)
        suite_name, workers, limit, output = opts
        suite = repo.suites.get(suite_name or "")
        if suite is None:
            return _Run(output=f"error: --suite must be one of {', '.join(repo.suites)}\n", code=2, seconds=0.5)
        items = min(limit, suite.items) if limit is not None else suite.items
        need = EVAL_BASE_GB + workers * repo.gb_per_worker
        if need > self.c.memory_gb:
            return _Run(
                output=f"[evalkit] starting {workers} workers\nKilled\n", code=137, seconds=OOM_AFTER_S, oom=True
            )
        parallel = min(workers, self.c.cpu) * (OVERSUBSCRIBED_EFFICIENCY if workers > self.c.cpu else 1.0)
        seconds = EVAL_STARTUP_S + items * suite.cpu_s_per_item / parallel
        value = score(repo, suite_name or "", limit)
        writes = {}
        if output:
            result = {"suite": suite_name, "items": items, "limit": limit, "score": value}
            writes[self.path(output)] = json.dumps(result) + "\n"
        text = f"[evalkit] suite={suite_name} items={items} workers={workers}\n[evalkit] done.\nscore: {value}\n"
        return _Run(output=text, seconds=seconds, writes=writes)


def _options(args: list[str]) -> tuple[str | None, int, int | None, str | None] | str:
    suite, workers, limit, output = None, 1, None, None
    i = 0
    try:
        while i < len(args):
            a = args[i]
            key, _, inline = a.partition("=")
            value = inline or (args[i + 1] if i + 1 < len(args) else "")
            step = 1 if inline else 2
            if key == "--suite":
                suite = value
            elif key == "--workers":
                workers = int(value)
            elif key == "--limit":
                limit = int(value)
            elif key == "--output":
                output = value
            else:
                return f"error: unrecognized argument {a}\n"
            i += step
    except ValueError:
        return "error: --workers and --limit take integers\n"
    if workers < 1:
        return "error: --workers must be >= 1\n"
    return suite, workers, limit, output


def _count(args: list[str]) -> tuple[int | None, list[str]]:
    """head/tail line count (-n N, -nN, -N, default 10) and the remaining file arguments."""
    n, files, i = 10, [], 0
    try:
        while i < len(args):
            a = args[i]
            if a == "-n" and i + 1 < len(args):
                n, i = int(args[i + 1]), i + 2
                continue
            if a.startswith("-n"):
                n = int(a[2:])
            elif a.startswith("--lines="):
                n = int(a.split("=", 1)[1])
            elif a.startswith("-") and a[1:].isdigit():
                n = int(a[1:])
            else:
                files.append(a)
            i += 1
    except ValueError:
        return None, files
    return max(n, 0), files


def _progress(p: SandboxProcess, now_s: float) -> str:
    frac = min(1.0, max(0.0, (now_s - p.started_s) / max(p.ends_s - p.started_s, 1e-9)))
    return f"[evalkit] running: {frac:.0%} done\n" if p.end_status == "exited" else "[evalkit] starting workers\n"


@dataclass
class _Step:
    """One command of a list: a pipeline, joined to the previous command by `op`."""

    op: str
    pipeline: list[list[str]] = field(default_factory=lambda: [[]])
    redirect: str | None = None
    append: bool = False


_STDERR = re.compile(r"\s*(?:2>&1|1>&2|2>>?\s*[^\s;&|]+)")


def _parse(command: str) -> tuple[list[_Step], bool, bool] | str:
    """(steps, background, nohup) or an error message. Supports && || ; | > >> and a final &."""
    text = command.strip().replace("&>", ">")
    text = _STDERR.sub(" ", text)
    background = text.endswith("&") and not text.endswith("&&")
    if background:
        text = text[:-1].strip()
    lex = shlex.shlex(text, posix=True, punctuation_chars=";&|<>")
    lex.whitespace_split = True
    try:
        tokens = list(lex)
    except ValueError as e:
        return f"sh: syntax error: {e}\n"
    steps = [_Step(op="")]
    i = 0
    while i < len(tokens):
        t = tokens[i]
        step = steps[-1]
        if t in ("&&", "||", ";"):
            steps.append(_Step(op=t))
        elif t == "|":
            step.pipeline.append([])
        elif t in (">", ">>"):
            if i + 1 >= len(tokens) or tokens[i + 1] in (";", "&&", "||", "|", ">", ">>"):
                return "sh: syntax error near unexpected token `newline'\n"
            step.redirect, step.append = tokens[i + 1], t == ">>"
            i += 1
        elif t.startswith("<"):
            return "sh: input redirection and here-documents are not supported; write files with echo '...' > FILE\n"
        elif t == "&" or set(t) <= set(";&|<>"):
            return f"sh: syntax error near unexpected token `{t}'\n"
        else:
            step.pipeline[-1].append(t)
        i += 1
    if steps[-1].op == ";" and steps[-1].pipeline == [[]]:
        steps.pop()
    if any(not argv for st in steps for argv in st.pipeline):
        return "sh: syntax error\n"
    last = steps[-1].pipeline
    nohup = last[0][0] == "nohup"
    if nohup:
        last[0] = last[0][1:]
        if not last[0]:
            return "nohup: missing operand\n"
    if background and len(last) > 1:
        return "sh: background pipelines are not supported; redirect output to a file instead (CMD > out.log &)\n"
    return steps, background, nohup


def execute(world: World, r: Resource, command: str, timeout_s: float) -> dict[str, object]:
    """Run `command` now. Advances the clock by what the foreground part takes."""
    c = _cfg(r)
    reap(world, r)
    parsed = _parse(command)
    if isinstance(parsed, str):
        return {"exit_code": 2, "output": parsed, "duration_s": 0.0}
    steps, background, nohup = parsed
    shell = _Shell(world, r)
    out, elapsed, code = "", 0.0, 0
    for k, step in enumerate(steps):
        if (step.op == "&&" and code != 0) or (step.op == "||" and code == 0):
            continue
        if k == len(steps) - 1 and background:
            return _spawn(world, r, shell, step.pipeline[0], step.redirect, nohup, out, elapsed)
        text: str | None = None
        for argv in step.pipeline:
            run = shell.run(argv, stdin=text)
            if elapsed + run.seconds > timeout_s:
                world.advance(timeout_s - elapsed)
                note = f"\n[exec] timed out after {timeout_s:g}s; the command was killed\n"
                return {"exit_code": 124, "output": (out + note)[-MAX_OUTPUT_CHARS:], "duration_s": timeout_s}
            if argv[0] in ("python", "python3") and run.seconds > 1:
                # Keep a record of foreground runs too (the verifier looks for a completed full run).
                c.processes.append(
                    SandboxProcess(
                        pid=1000 + len(c.processes),
                        command=" ".join(argv),
                        started_s=world.now_s,
                        ends_s=world.now_s + run.seconds,
                        end_status="oom" if run.oom else "exited",
                        exit_code=run.code,
                        state="oom" if run.oom else "exited",
                    )
                )
            world.advance(run.seconds)
            elapsed += run.seconds
            c.files.update(run.writes)
            c.installed.extend(u for u in run.installs if u not in c.installed)
            text, code = run.output, run.code
        assert text is not None
        if step.redirect is not None:
            if step.redirect != "/dev/null":
                target = shell.path(step.redirect)
                c.files[target] = (c.files.get(target, "") if step.append else "") + text
            text = ""
        out += text
    return {"exit_code": code, "output": out[-MAX_OUTPUT_CHARS:], "duration_s": round(elapsed, 1)}


def _spawn(
    world: World,
    r: Resource,
    shell: _Shell,
    argv: list[str],
    redirect: str | None,
    nohup: bool,
    out: str,
    elapsed: float,
) -> dict[str, object]:
    c = _cfg(r)
    # Run it "virtually" to learn its duration, output and effects, then schedule them.
    files_before, installed_before = dict(c.files), list(c.installed)
    run = shell.run(argv)
    c.files, c.installed = files_before, installed_before
    if redirect is not None:
        log = None if redirect == "/dev/null" else shell.path(redirect)
    else:
        log = shell.path("nohup.out") if nohup else None
    writes = dict(run.writes)
    if log:
        writes[log] = run.output
    pid = 1000 + len(c.processes)
    c.processes.append(
        SandboxProcess(
            pid=pid,
            command=" ".join(argv),
            started_s=world.now_s,
            ends_s=world.now_s + run.seconds,
            end_status="oom" if run.oom else "exited",
            exit_code=run.code,
            writes=writes,
            installs=run.installs,
            background=True,
        )
    )
    return {"exit_code": 0, "output": (out + f"[1] {pid}\n")[-MAX_OUTPUT_CHARS:], "duration_s": round(elapsed, 1)}


def require_started(r: Resource) -> None:
    if r.status is not ResourceStatus.RUNNING:
        raise CloudError("failed_precondition", "the sandbox is not started; start it first")
