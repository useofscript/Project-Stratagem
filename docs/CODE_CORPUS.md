# Code training data

Stratagem's corpus can include code, so the model sees Luau, Roblox projects
and the owner's own Guts & Bolts code alongside the public-domain books.

Run **Actions > Stratagem add code data > Run workflow**. On the training PC it:

1. saves the book corpus as `books.txt` (the first time only);
2. downloads each repository below as a zip from GitHub and writes the usable
   files to `code.txt`, with `code.txt.sources.json` recording every
   repository, its license, how many files were used and what was left out;
3. joins `books.txt` and `code.txt` into `corpus.txt`.

The next training session sees that the corpus changed. It keeps the old run
in its own folder (`checkpoints\stratagem-base-<old corpus hash>`) and starts
the new run in `checkpoints\stratagem-base` from the old run's weights, so
nothing the model learned is lost.

## License rules

- Before any code is used, the downloader asks GitHub which license the
  repository declares. Only these are accepted: 0BSD, Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, ISC, MIT, MIT-0, Unlicense, Zlib.
  A repository with any other license, or none, is skipped and listed as
  left out.
- Guts & Bolts (`guts-bolts/guts-bolts`) is the owner's own project and is
  included with the owner's permission.
- Each source and its license is recorded next to the corpus.

## What is left out

Files over 200 KB, files that aren't UTF-8 text, minified or generated files,
vendored folders (`node_modules`, `Packages`, `_Index`, `vendor`, `third_party`
and similar), exact duplicates, and any file that looks like it holds a secret
(private keys, live or test payment keys, access tokens, long hard-coded
passwords or tokens).

## Sources

| Repository | License | Files used |
| --- | --- | --- |
| luau-lang/luau | checked at download time | .lua, .luau |
| Roblox/roact | checked at download time | .lua, .luau |
| Roblox/rodux | checked at download time | .lua, .luau |
| Roblox/roact-rodux | checked at download time | .lua, .luau |
| Roblox/react-lua | checked at download time | .lua, .luau |
| Roblox/testez | checked at download time | .lua, .luau |
| evaera/roblox-lua-promise | checked at download time | .lua, .luau |
| Sleitnick/Knit | checked at download time | .lua, .luau |
| Sleitnick/RbxUtil | checked at download time | .lua, .luau |
| Quenty/NevermoreEngine | checked at download time | .lua, .luau |
| dphfox/Fusion | checked at download time | .lua, .luau |
| osyrisrblx/t | checked at download time | .lua, .luau |
| matter-ecs/matter | checked at download time | .lua, .luau |
| Ukendio/jecs | checked at download time | .lua, .luau |
| centau/vide | checked at download time | .lua, .luau |
| littensy/charm | checked at download time | .lua, .luau |
| howmanysmall/Janitor | checked at download time | .lua, .luau |
| 1ForeverHD/ZonePlus | checked at download time | .lua, .luau |
| 1ForeverHD/TopbarPlus | checked at download time | .lua, .luau |
| guts-bolts/guts-bolts | owner's own project | .lua, .luau, .cpp, .hpp, .h, .c, .js, .mjs, .ts, .py, .sql, .java, .md |

The model is still small, so this teaches it what Luau and these codebases
look like. Writing whole games needs a much larger model and far more code.
