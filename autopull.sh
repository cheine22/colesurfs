#!/bin/bash
# Production autopull: fast-forwards this checkout to origin/main.
# Run by launchd (com.colesurfs.autopull) every 90 s on the production Mac;
# the plist and the rest of the deployment notes live in the private hosting.md.
#
# It never restarts anything: since v3.0.2 the server watches its own checkout
# and re-execs onto a new commit after a preflight (app.py § Self-restart).
# Logs only pulls and problems. Never merges, never resets on its own.

REPO="$(cd "$(dirname "$0")" && pwd)"
GIT=/usr/bin/git
# A half-dead SSH session would otherwise hang this single-instance job for good
# (launchd never starts a second copy while one is still running).
export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3'
log() { echo "$(date '+%F %T') $*"; }

cd "$REPO" || { log "FAIL: cannot cd to $REPO"; exit 1; }

if ! out=$($GIT fetch -q origin main 2>&1); then
  log "FAIL fetch: $out"
  exit 1
fi

ahead=$($GIT rev-list --count origin/main..HEAD)
behind=$($GIT rev-list --count HEAD..origin/main)

# Local AHEAD of origin: an unpushed commit made here, or a force-push on
# origin. A plain `git pull` would merge (or say "up to date") and serve the
# wrong thing; say so and stop.
if [ "$ahead" -gt 0 ]; then
  log "DIVERGED: local is $ahead commit(s) ahead of origin/main (behind $behind). Not pulling."
  log "          Your own unpushed commit(s)?  git -C $REPO pull --rebase origin main && git -C $REPO push origin main"
  log "          Origin force-pushed?            git -C $REPO reset --hard origin/main"
  exit 1
fi

[ "$behind" -eq 0 ] && exit 0   # nothing new: stay quiet

# Local edits are left alone: git refuses the fast-forward only when an
# incoming commit touches a file that is modified or untracked here.
if ! out=$($GIT merge --ff-only origin/main 2>&1); then
  case "$out" in
    *"would be overwritten"*)
      files=$(echo "$out" | grep -E '^[[:space:]]' | tr -s '[:space:]' ' ')
      log "SKIP: local edits block this pull —${files}— commit them (then: git pull --rebase origin main && git push) or discard them."
      exit 0 ;;
    *)
      log "FAIL merge: $out"
      exit 1 ;;
  esac
fi
log "pulled $behind commit(s) → $($GIT rev-parse --short HEAD) (the server restarts itself onto it after its preflight)"
