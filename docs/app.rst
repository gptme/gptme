:audience: user

App
===

The gptme app packages the :ref:`web UI <server:gptme-webui>` as a native app for
macOS, Windows, Linux, and Android. It is built with
`Tauri <https://tauri.app/>`__, so every platform shares the same interface.

Install
-------

Download the build for your platform from the
`latest release <https://github.com/gptme/gptme/releases/latest>`__:

- **macOS, Windows, and Linux** (AppImage, ``.deb`` and ``.rpm``): once installed,
  the app checks the releases for updates and updates itself. Make the AppImage
  executable before you start it: ``chmod +x gptme_*.AppImage``.
  Nothing else has to be installed first. gptme runs commands in Bash, which an
  ordinary Windows computer does not have: the first command asks whether to
  download it (70 MB, from the Git for Windows project). An installed Git for
  Windows is used instead. Uninstalling the app removes the download when it was
  installed with the ``.exe`` installer; the ``.msi`` leaves it in
  ``%LOCALAPPDATA%\gptme\gptme\git-bash`` for you to delete.
- **Android**: install the APK from the release. It doesn't update itself; install
  newer releases the same way.

How it connects
---------------

- **Desktop:** on launch, the app starts its bundled ``gptme-server`` on
  localhost, or reuses a ``gptme-server`` that is already running, and opens the
  web UI in a native window. You don't need Python installed. The server is
  protected by a bearer token shared only with the app window.
  A new chat works in a new, empty folder. To let it work with files you have,
  click **New folder** below the message and then **Choose a folder…**.
- **Android:** the app can't run a local ``gptme-server``. In its setup wizard,
  sign in to :doc:`gptme.ai <cloud>`, or connect to your own ``gptme-server`` by
  entering its URL and auth token. The server needs an ``https`` address with a
  certificate the phone trusts (the app refuses plain ``http``, also on a local
  network), for example through the :ref:`reverse proxy <server-https>` setup, and
  must allow the app's origin::

      gptme-server --cors-origin 'http://tauri.localhost'

Window title and activity tracking
----------------------------------

**Settings → Content → Window title** controls what the window title (the native
window on desktop, the tab title in a browser) shows about the open session:

- **App name only:** ``gptme``.
- **Session title** (default): ``gptme - <title>``.
- **Session ID only:** ``gptme [gptme-session:v1 harness=gptme id=<id> server=<server>]``.
- **Session ID and title:** the marker, then the title.

Activity trackers such as `ActivityWatch <https://activitywatch.net/>`__ record
window titles, so a session ID lets them attribute focused time to a session
without depending on the title, which can be renamed or reused. Choose a mode
without the title if the title is private.

The marker format is versioned (``gptme-session:v1``). It holds space-separated
``key=value`` fields: ``harness``, the full session ``id``, and ``server``, the
local ID of the connected server. Values are percent-encoded, so they never
contain spaces, ``=``, brackets or control characters. The marker comes before
the title, so truncating a long title never cuts it off. Parse fields by key.
Only the viewed session is marked: in split view, the focused pane. Task,
agent and other non-session views carry no marker.

An external session (Claude Code, Codex and other harnesses), viewed in the
chat layout or selected on the External sessions page, is marked with its
*source* identity: the harness that produced it
and its full source session ID, with ``server`` naming the server it was loaded
from. The viewer's own catalog ID is never used, so the same session gets the
same marker whichever client shows it. Until the transcript loads, or if it
lacks a harness or session ID, the title carries no marker.

Since it's the same web UI, see :doc:`webui` for what it can do, :doc:`server` for
running one yourself, and :doc:`providers` for setting up model access.

To build the app yourself, see
`tauri/README.md <https://github.com/gptme/gptme/blob/master/tauri/README.md>`__.
