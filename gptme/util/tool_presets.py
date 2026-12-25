"""Tool-name presets shared by light CLI modules and the tool allowlist.

Kept free of imports so ``gptme-util review --help`` does not pull in the
``gptme.tools`` package just to read a constant.
"""

READ_ONLY_TOOL_PRESET = ("read",)
