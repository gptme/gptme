:audience: developer

PR lifecycle
============

This page describes what usually happens after you open a pull request against
``gptme``.

It is intentionally written as a snapshot of **observed repo behavior**, not a
promise. Numbers below were measured from the last 50 merged PRs as of
2026-07-25, and repo policy details were checked on 2026-12-09.

Quick expectations
------------------

- Automated feedback usually lands first. Across the last 50 merged PRs, the
  median first non-author response was **0.04 hours** (about **2.4 minutes**),
  mostly from bots and CI.

- Merges are currently fast when a PR is small and green. Across the same 50
  merged PRs, the median time from open to merge was **2.29 hours**.

- Human maintainer follow-up is less uniform than bot feedback. Only 11 of those
  50 merged PRs had on-thread maintainer follow-up, but when that
  happened the median first maintainer response was **1.32 hours**.

- ``master`` is protected by a GitHub ruleset. Every change needs a pull
  request, passing required status checks and the merge queue. History stays
  linear, and force-pushes and branch deletion are blocked. Check the current
  rules with ``gh api repos/gptme/gptme/rules/branches/master``.

- Some PRs are opened and merged by Bob, an autonomous agent, through a scripted
  gate (green CI, an independent review of the exact head, and the merge
  queue). What it may merge on its own and what stays human-only is described
  in `Bob's merge policy <https://timetobuildbob.com/merge-policy/>`_.

What happens after you open a PR
--------------------------------

1. GitHub Actions runs the project checks. Expect CI signal quickly.

2. Automated reviewers may comment early. In practice this often includes
   Greptile and Codecov before a human replies.

3. Maintainers look for a narrow scope, clear rationale, and whether the change
   is actually ready to merge rather than still in the "design in the PR
   thread" phase.

4. If the change is small, tested, and easy to verify, it may merge without a
   long discussion.

What maintainers look for
-------------------------

These are the current merge criteria in practice:

- **Green CI**. Required status checks must pass on the PR and again in the
  merge queue before anything reaches ``master``.

- **Clear scope**. Small, surgical PRs move faster than mixed refactor +
  feature bundles.

- **A problem someone can run into**. A bug fix should name the command, config
  value, file, server response or model output that sets the problem off. We
  close fixes for values that an earlier check already refuses, or that only
  our own tests pass in.

- **Enough verification**. Add or update tests when the change affects behavior.

- **Context**. Link the issue when there is one, and explain the user-facing or
  architectural reason for the change in the PR body.

- **Resolvable review feedback**. If Greptile, Codecov, or a maintainer flags a
  real issue, address it or explain why it is a false positive.

How to make your PR easy to merge
---------------------------------

- Keep the diff focused on one problem. Several small fixes of the same kind,
  such as the same missing check in different places, count as one: put them in
  one pull request, because each pull request needs its own review and CI run.

- For a bug, show how to set it off from outside: the command or input, what
  happened, and what happens now.

- Run the relevant tests locally before you push.

- Include screenshots or terminal output when the change affects UX.

- Say what you verified, not just what you changed.

- If the work is non-trivial, open or link an issue first so the PR is not the
  first place design context appears.

What slows review down
----------------------

- Red CI or missing verification

- A PR that mixes unrelated fixes

- No explanation of why the change exists, or of how anyone would hit the bug

- Large diffs that require reconstructing design intent from code alone

- Repeated force-pushes that invalidate earlier review context

Current contributor reality
---------------------------

The repo is moving quickly right now. That is good for throughput, but it means
the safest assumption is:

- automation will respond first,

- maintainers will optimize for clear, mergeable slices,

- and the fastest path is a small PR with obvious verification.

If you want a concrete starting point before coding, use the issue labels in
:doc:`contributing` and comment on the issue so other contributors know you are
on it.
