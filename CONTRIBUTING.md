<!-- SPDX-License-Identifier: Apache-2.0 -->
# Contributing

Issues and pull requests are welcome.

## How a pull request lands

This public repository is a **mirror**: development happens upstream, and each
release is exported here. So a pull request is not merged with the button:

1. A maintainer reviews it here.
2. If accepted, it is applied upstream by hand, keeping your authorship credit as
   a `Co-authored-by:` trailer.
3. It appears here with the next release, and the pull request is closed with a
   link to it. A closed pull request is therefore not a rejected one.

Add the `Co-authored-by` name and e-mail you want to be credited with to the pull
request description; GitHub's `...@users.noreply.github.com` address is fine.

## Before you open one

```bash
uv sync
make check     # ruff + mypy --strict + pytest; all must pass
```

- Tests never touch real docker, a real data directory or the network
  (`tests/conftest.py` has the harness).
- Every source file starts with `SPDX-License-Identifier: Apache-2.0`.
- Comments say *why*. `# noqa` carries a reason.
- A change in behaviour changes [`docs/requirements.md`](docs/requirements.md) in
  the same pull request.
- New defaults must be safe on an exposed machine.
- Never put real tokens, hostnames, addresses or prompts in code, tests or
  issues.

Non-goals: running arbitrary containers or shell strings on the GPU box, and
being in the data path of serving (the optional proxy excepted).

## Licence

Contributions are accepted under [Apache-2.0](LICENSE), as its section 5 says.
Only send work you have the right to license that way.
