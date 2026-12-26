; Remove the bash that gptme downloaded for itself (gptme/util/win_bash.py).
; An update runs this uninstaller too, and must keep it.
!macro NSIS_HOOK_POSTUNINSTALL
  ${If} $UpdateMode <> 1
    RMDir /r "$LOCALAPPDATA\gptme\gptme\git-bash"
    ; Without /r these go only when they are empty: conversations stay.
    RMDir "$LOCALAPPDATA\gptme\gptme"
    RMDir "$LOCALAPPDATA\gptme"
  ${EndIf}
!macroend
