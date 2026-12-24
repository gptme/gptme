:audience: power-user

Save
====

Save normally stages a complete replacement beside the destination and then
publishes it with a rename, so a failed write or close leaves the original intact.
Existing permission bits and symlink targets are preserved, and the parent directory
must be writable. Hard-linked destinations are refused rather than silently
splitting aliases, except where the file is rewritten in place (see below), which
updates all linked names.

Without a staging file, an existing file is rewritten in place and a new one is
created directly. gptme does this where a staged replacement is not safe:

- In a directory that group or others can write to, or that belongs to another
  user, somebody else could swap the staging file. Ubuntu's default umask makes
  every new directory group-writable.
- When a new inode would lose metadata: extended attributes (POSIX ACLs, and the
  SELinux label every file has on Fedora), another owner, or a default ACL on the
  parent directory.
- On Windows and macOS, for every existing file. Python's permission-bit APIs
  cannot preserve a Windows security descriptor, and macOS ACLs are not reliably
  visible through ``listxattr()``.

Writing in place keeps the owner, ACLs, labels and extended attributes. It needs
read and write access, because the original bytes are read first. The content is
encoded before the file is opened, so an encoding error cannot truncate it; if
writing fails partway (for example on a full disk), the original bytes are written
back before the error is reported. That restore is best effort: a failure that also
prevents it can leave the file damaged.

A Linux filesystem without extended attributes is treated as having none; other
errors while inspecting them still refuse the write. This is not a power-loss
durability or concurrent-writer guarantee. Append retains its separate in-place
behavior.

.. automodule:: gptme.tools.save
    :members:
    :noindex:
