# Ralph (agent loop)

Some pull requests in this repo are opened by Ralph, an agent loop the maintainer runs. It works issues labelled `ready-for-agent` that the maintainer wrote, builds each in an isolated sandbox with Claude Code, and opens one PR per issue, stacked on the PRs it depends on. It never merges anything; every PR is reviewed by the maintainer.

- An issue being worked carries the `agent:in-progress` label. Assigning yourself or removing that label takes it over.
- If the loop gives up on an issue it swaps `ready-for-agent` for `ready-for-human` and comments why.
- Its project config is `.ralph/config.sh` (the checks it must pass: the unittest suite and `python -m scripts.check_spawns`) and `.ralph/prompt.md` (extra rules for the agent). `.ralph/state/` is local and ignored.
