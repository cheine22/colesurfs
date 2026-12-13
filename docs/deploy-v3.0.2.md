# Prompt for Claude Code on the Mac mini — deploy v3.0.2

Paste everything below the line into Claude Code, started in the colesurfs
production checkout on the mini. To read this file there before anything is
merged: `git fetch origin && git show origin/v3.0.x-design:docs/deploy-v3.0.2.md`.
It is a one-time hand-off, not a reference doc: step 6 deletes it.

---

Deploy colesurfs v3.0.2 to production on this Mac, turn on the server's
self-restart, verify it, and finish the parts that could only be done here.
You are in the production checkout: launchd's `com.colesurfs.server` serves
it on :5151 and `com.colesurfs.autopull` pulls `main` into it every 90 s.

## What you are walking into

- All of v3.0.2 is on `origin/v3.0.x-design` (tip `47e0575` or later). It was
  built on a laptop against a local preview and has never run on this
  machine. `origin/main` is `7c693bd`, which is what the server is running.
  The branch is a straight fast-forward of `main`.
- The running server has no self-restart. That is why nothing could be
  deployed while I was away: autopull pulls, but nothing restarts the
  process. The branch adds the self-restart (`app.py` § Self-restart, and
  `CLAUDE.md` § Launchd jobs). So this deploy needs one manual kickstart, and
  every push to `main` after it restarts itself in about 2–4 minutes.
- No new Python dependencies. `regions.yaml`, `config.py` and
  `requirements.txt` are unchanged, and `bathy.STYLE` is still `v6`, so the
  existing tiles stay valid.
- The `CLAUDE.md` you loaded at startup is `main`'s old one. Before anything
  else run `git fetch origin`, then read the new one and the changelog:
  `git show origin/v3.0.x-design:CLAUDE.md` and the `### v3.0.2` section of
  `git show origin/v3.0.x-design:README.md`. The new `CLAUDE.md` names the
  env interpreter to use for every Python command
  (`/opt/homebrew/Caskroom/miniconda/base/envs/colesurfs/bin/python`).

## Ground rules

- This prompt authorises exactly these writes to `main`: fast-forwarding it
  to the branch and pushing it (step 5), and one follow-up commit of docs and
  the interface guide (step 6). Nothing else goes to `main` without asking me.
- Restart the server only with
  `launchctl kickstart -k gui/$(id -u)/com.colesurfs.server`. Never kill it.
- Do not delete or clear `.cache/`, `.csc2_data/`, `.csc2_models/` or
  `.csc_data/`, and do not `POST /api/refresh`.
- Ask me before any rollback, and before anything else destructive.
- Tell me what you actually saw. If a check fails or you skipped one, say so.

## Steps

1. **Look first.** `git status` (if tracked files are modified, stop and show
   me), confirm `HEAD` is `7c693bd` and equals `origin/main`,
   `launchctl list | grep colesurfs`, and
   `curl -s 'localhost:5151/api/status?model=EURO' | jq .build` (expect
   `null`: the old code has no build stamp). Note the server's PID.

2. **Preflight the branch off to the side**, without touching the live tree:
   `git worktree add /tmp/colesurfs-v302 origin/v3.0.x-design`, and in that
   directory run the env interpreter on
   `-c "import app; print(app._preflight())"`. It must print `None`.
   Anything else is the failure text: stop and show me. Then
   `git worktree remove --force /tmp/colesurfs-v302`.

3. **Deploy.** In the production checkout:
   `git merge --ff-only origin/v3.0.x-design`, then the kickstart straight
   away. Between the two the old process is running over new templates, so
   keep that gap to seconds. Nothing is pushed yet; autopull's next pull is a
   no-op because local `main` is ahead.

4. **Verify before publishing.**
   - `/tmp/colesurfs.log`: the banner, a line
     `[autorestart] serving <hash>; checking HEAD every 30s`, the wind-field
     and weather-field updaters starting, no tracebacks.
   - `/api/status?model=EURO` → `.build.commit` is the new short hash and
     `.build.autorestart` is `"on"`.
   - Every page in `app._PREFLIGHT_PAGES` returns 200 on `localhost:5151`.
   - `/api/wind_field/meta` and `/api/weather_field/meta`, for `model=EURO`
     and `model=GFS`, return 200 and carry a `wide` key. The runs stored by
     the old code have no wide grid; the updaters backfill it, so give it one
     or two of their 10-minute cycles before calling it missing. GFS carries
     the wide grid on its 3-hourly steps only, by design.
   - `/weather` shows the table, not "loading weather…".
   - `/tiles/bathy/v6/light/4/4/5.png` returns 200 (zoom 4 is new). The
     basemap prewarm now also renders the wide-area tiles in the background;
     that took about 11 minutes on the laptop and the site serves meanwhile.
   - The golden tests in `development-assets/tests`, with the env interpreter.
   - In a browser on this Mac, at `http://localhost:5151`: both modes load;
     clicking WEATHER and SURF switches in place (the address changes, nothing
     reloads) and keeps the model, the time and the map's view; the map zooms
     out to zoom 4 with wind drawn to its edges; hovering MORE opens the menu
     beside the button; a click on the map's legend opens the legend; the
     weather map shows the buoys with their swell arrows; the console has no
     errors. Then the same at a phone-sized window (375 px wide): the bottom
     bar, MORE as a bottom sheet, and the map the same size in both modes.
   - `launchctl list | grep -E 'colesurfs|cole\.'`: every job still loaded
     with exit status 0.

   If something is broken and you cannot fix it quickly and safely, stop and
   tell me. Rolling back, with my OK only, is `git reset --hard 7c693bd` and a
   kickstart; nothing has been pushed at this point.

5. **Publish.** `git push origin main`. Then from outside:
   `curl -s 'https://surfreport.coleheine.com/api/status?model=EURO' | jq .build`
   shows the same commit. Check that
   `curl -sI 'https://surfreport.coleheine.com/weather?embed=1'` carries no
   `X-Frame-Options` and no CSP `frame-ancestors`: the instant mode switch
   loads the other mode in a same-origin frame, and it has only ever run
   without Cloudflare in front of it. Confirm in a browser that the switch
   is in place on the public URL too.

6. **The finishing commit, which is also the self-restart's end-to-end test.**
   - Regenerate `interface-guide.png`. The procedure is in
     `docs/repository-map.md` (`node development-assets/docs/guide_capture.mjs`,
     then `make_interface_guide.py` with the base miniconda `python3`). Both
     scripts predate v3.0.2, so update their badges and notes first: the
     two-mode SURF / WEATHER switch is at the far left of the controls bar,
     HOURLY / 3-HOUR comes before BUOY SPECTRA and History, CONDITIONS
     REVIEWER is at the far right, the footer holds the signature with the
     version, the run stamps and MORE (no Refresh button), and the map's
     legend is tappable. Look at the PNG before you commit it.
   - Docs. The branch's docs say in many places that v3.0.2 was "not yet run
     on the production Mac mini" or was checked "in the local preview only"
     (grep `CLAUDE.md`, `README.md` and `docs/` for
     `not yet run|local preview only|production Mac mini`). Replace each with
     what you verified here, dated. Leave the "not on a real iPhone, not in
     Safari" parts standing: only I can check those. In README's v3.0.2
     changelog, update the "Not yet run on a device or in production" bullet
     and remove the "`interface-guide.png` was not regenerated" bullet. Check
     that `CLAUDE.md` § Dev servers still matches this machine's
     `.claude/launch.json`. Update the private `hosting.md` (gitignored) with
     the self-restart, the one-time kickstart, and the deploy check.
   - Delete `docs/deploy-v3.0.2.md` (this prompt) in the same commit: it has
     done its job once you are here.
   - Run `app._preflight()` again (`None`), commit to `main`, push, and do
     NOT kickstart. Watch it deploy itself: `[autorestart]` lines in the log,
     then within about 2–4 minutes `/api/status` shows the new commit with a
     `started` time after the push, and the PID is the one from after step 3.
     If `autorestart` reads `rejected:<hash>`, or nothing has happened after
     6 minutes, find out why from the log and tell me; do not kickstart to
     hide it.

7. **Report.** The two commits deployed, the result of every check above,
   anything skipped or still open, and how long the self-restart took. Then
   give me this list to try on my phone at the public URL, since none of it
   has run on a real iPhone:
   - the mode switch is instant, and the map is the same size and in the
     same place in both modes;
   - the page does not scroll with MORE open (the header stays put);
   - the bottom of the table is clear of the time slider;
   - a tap on the map's legend opens the legend;
   - "The longest drought…" in a region's recap row is the right text size;
   - a swipe down closes MORE and the weather day sheet;
   - the installed web app looks as it did.

   Finally ask me whether to delete the remote branch `v3.0.x-design`. Do not
   delete it unasked.
