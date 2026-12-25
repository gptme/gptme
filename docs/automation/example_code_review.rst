.. rubric:: Example: Review a Pull Request from Your Terminal

This script reviews a pull request and posts the review as a comment. To run it for
every pull request, use the GitHub Actions workflow above.

.. code-block:: bash

   #!/bin/bash
   # Usage: ./review_pr.sh <repo> <pr_number>
   set -eo pipefail

   repo=$1
   pr_number=$2

   # Fetch it first: gptme only waits a second for input
   diff=$(gh pr diff "$pr_number" --repo "$repo")

   # No tools: the diff is text from somebody else
   review=$(printf '%s\n' "$diff" |
       gptme -n -t none --stop-on-answer --output-format json \
           "Review this pull request diff and provide constructive feedback:
           1. Identify potential bugs or issues.
           2. Suggest improvements for code quality and readability.
           3. Highlight any security concerns.

           Format your review as a markdown list with clear, concise points." |
       jq -Rrn '[inputs | fromjson? | select(.role? == "assistant") | .content |
           sub("(?s)^(\\s*<think[^>]*>.*?</think[^>]*>)+\\s*"; "")] | last // empty')
   [ -n "$review" ] || { echo "gptme gave no answer" >&2; exit 1; }

   gh pr comment "$pr_number" --repo "$repo" --body "## Automated Code Review

   $review

   *This review was generated automatically by gptme.*"

Change the prompt to match your project's coding standards.
