"""Run Module 4's CriticAgent on one Module 3 result: JSON on stdin -> JSON on stdout.

Started by `orchestrator.bridges` with the interpreter that has Module 4's packages:

    <MODULE4_PYTHON> -I module4_review_entry.py <MODULE4_SRC_DIR>

Only the standard library is used here; Module 4 is imported from the given folder
(the one containing `critic/`). Anything Module 4 prints goes to stderr, so stdout
carries only the result. Exit code 0 = a result was written (whatever its outcome).
"""

import contextlib
import json
import sys


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: module4_review_entry.py <MODULE4_SRC_DIR>", file=sys.stderr)
        return 2
    sys.path.insert(0, args[0])
    from critic.critic_agent import CriticAgent  # Module 4, imported from the given folder

    data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    with contextlib.redirect_stdout(sys.stderr):
        result = CriticAgent().review(data)
    sys.stdout.buffer.write(json.dumps(result).encode("utf-8"))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
