#!/bin/sh
# Double-click this file on a Mac to play against the bot. It must stay in the project folder.

page=http://127.0.0.1:8000

stop() {
    echo
    echo "$1"
    echo "Press Return to finish."
    read -r _
    exit 1
}

cd "$(dirname "$0")" || exit 1
[ -f pokerbot/play.py ] || stop "This file only works inside the DynamicPokerBot folder. Move it \
back there. To start from somewhere else, make an alias of it: right-click it and choose Make Alias."
[ -x .venv/bin/python ] || stop "The bot is not set up yet. Follow the steps for a Mac in README.md first."

# Two bots at once would mix up the saved hands, so go back to the one that is running.
if curl --silent --noproxy "*" --max-time 5 "$page" | grep -q "<title>Play the bot</title>"; then
    echo "The bot is already running, so this only opens its page. You can close this window."
    open "$page"
    exit
fi

# An update can bring new or changed parts in C, which have to be built on this computer.
if ! .venv/bin/python -c "from pokerbot import flop, solver; solver.check_library(); flop.check_library()" 2>/dev/null; then
    echo "Finishing an update. This takes about a minute..."
    .venv/bin/python -m pip install --quiet -e . || stop "The update did not finish. The lines above say why."
    .venv/bin/python -c "from pokerbot import flop, solver; solver.check_library(); flop.check_library()" 2>/dev/null ||
        stop "The bot needs Apple's free compiler to work out its play. Open Terminal, run \
xcode-select --install, wait until that is done, and double-click this file again."
fi

echo "Keep this window open while you play. To stop the bot, close it."
.venv/bin/python -m pokerbot.play || stop "The bot has stopped. The lines above say why."
