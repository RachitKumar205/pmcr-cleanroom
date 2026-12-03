#!/bin/bash
# usage: render.sh deck.pptx  -> deck.pdf next to it (uses the running PowerPoint)
IN="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; OUT="${IN%.pptx}.pdf"; rm -f "$OUT"
osascript <<OSA
with timeout of 150 seconds
tell application "Microsoft PowerPoint"
  open POSIX file "$IN"
  set theDoc to active presentation
  save theDoc in (POSIX file "$OUT") as save as PDF
  close theDoc saving no
end tell
end timeout
OSA
ls -la "$OUT"
