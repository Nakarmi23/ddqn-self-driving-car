# Ralph loop config (see ~/Projects/self/ralph/README.md). Sourced by the loop;
# ralph_check runs inside the Worker's sandbox, from the repo root.
#
# ralph-py:v1 is the shared Python template: uv plus CPython 3.9-3.13, no
# project packages. Python 3.9 matches the local .venv, so code that needs a
# newer Python fails here first. The requirements (torch is the big one) are
# installed into the clone's .venv on the first check of each Ticket.
RALPH_TEMPLATE=ralph-py:v1
RALPH_HOSTS="pypi.org:443,files.pythonhosted.org:443"

ralph_check() {
  [ -x .venv/bin/python ] || uv venv --quiet --python 3.9 .venv || return 1
  VIRTUAL_ENV="$PWD/.venv" uv pip install --quiet -r requirements.txt || return 1
  export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
  .venv/bin/python -m unittest discover -s tests -t . &&
    .venv/bin/python -m scripts.check_spawns
}
