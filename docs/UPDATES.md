# How the app updates itself

Settings > Updates checks Stratagem's own GitHub releases
(`useofscript/Project-Stratagem`) for a newer version of the Windows app.

- It looks when the app opens (you can switch that off on the same page) or
  when you press **Check for updates**. Checking sends nothing about you or
  your PC: it only reads the public list of releases.
- It always asks before it downloads, and again before it installs.
- A download is kept only if its SHA-256 matches `SHA256SUMS.txt` from the
  same release. Anything else is thrown away.
- Installing swaps `Project-Stratagem.exe` for the new one and opens it again.
  Chats, settings and models live in `%LOCALAPPDATA%\ProjectStratagem` and
  `%USERPROFILE%\StratagemTraining`, so they stay as they are.
- If the app sits in a folder Windows protects (like Program Files), it can't
  replace itself there. Keep it in a folder you own, such as Documents.

## Making a new release

Builds of `main` are only kept as Actions artifacts, which need a GitHub
sign-in to download, so the app can't use them. It only sees releases.

1. Raise `version` in `Cargo.toml` (for example `0.5.0` to `0.5.1`) and merge.
2. Push a tag with the same number: `git tag 0.5.1 && git push origin 0.5.1`.
3. "Build Project Stratagem Windows App" builds it and publishes a release
   with `Project-Stratagem.exe`, the zip, `README.txt` and `SHA256SUMS.txt`.
   It stops if the tag and `Cargo.toml` don't match.

Releases are public, like the repository.
