Libraries in this program under the GNU Lesser General Public License, version 3
================================================================================

gptme reads HEIC photos with two libraries, which it uses unchanged:

- libheif:  https://github.com/strukturag/libheif
- libde265: https://github.com/strukturag/libde265

They come from the pi-heif package (https://pypi.org/project/pi-heif/) and are
separate library files, so you may replace them with versions of your own: the
source of gptme and the instructions to build this program with them are at
https://github.com/gptme/gptme (scripts/pyinstaller/gptme-server.spec).

The licence text, with the GNU General Public License it refers to, is in
libheif-libde265-LGPLv3.txt.
