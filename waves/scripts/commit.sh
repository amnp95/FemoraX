#!/bin/bash
# scripts/commit.sh "message": one commit of everything, as the owner
cd "$(dirname "$0")/.." && git add -A && git -c user.name="Amin Pakzad" -c user.email="$(git config user.email)" commit -q -m "$1

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" && git log -1 --format='%h %s'
