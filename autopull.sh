#!/bin/bash
# Production autopull for this site, run by launchd (com.colesurfs.autopull) every 90 s.
# The work is one script for every site, kept outside the repos so that a push
# can't break the thing that pulls the next push. What it does: its own header.
exec /bin/bash "$HOME/Documents/.config/autopull/autopull.sh" colesurfs
