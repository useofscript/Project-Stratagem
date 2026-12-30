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

## 3D modelling and animation

`code_corpus.py fetch --set 3d` builds a second file, `3d.txt`, from these
repositories. The **Stratagem add more books** workflow downloads it once and
mixes it in. Each license is checked at download time, like the rest.

| Repository | License when added | Files used | What it teaches |
| --- | --- | --- | --- |
| KhronosGroup/glTF-Blender-IO | Apache-2.0 | .py, .md | Blender glTF import and export: meshes, rigs, animation |
| EpicGames/BlenderTools | MIT | .py, .md | Blender add-ons for game rigs and animation export |
| njanakiev/blender-scripting | MIT | .py, .md | Blender Python scripting examples |
| mikedh/trimesh | MIT | .py, .md | mesh loading, editing and processing |
| fogleman/sdf | MIT | .py, .md | building meshes from signed distance functions |
| Reselim/Flipper | MIT | .lua, .luau, .md | Roblox motion and animation |
| fraktality/spr | MIT | .lua, .luau, .md | Roblox spring animation |
| ffrostfall/crunchyroll | MIT | .lua, .luau, .md | Roblox custom animation solver |
| isoopod/Quaternion-RBLX | MIT | .lua, .luau, .md | Roblox rotations with quaternions and CFrames |
| MrChickenRocket/sdf-procedural-toolkit | MIT | .lua, .luau, .md | Roblox procedural meshes |

Left out on purpose: Blender itself and most Blender add-ons (GPL), the glTF
tutorials (CC BY 4.0, which asks for credit the model can't give), and mesh
model files, whose licenses vary model by model.

## Whole games

`code_corpus.py fetch --set games` builds `games.txt` from openly licensed code
of whole small games and game frameworks, so the model sees how a game fits
together: rounds, scoring, enemies, levels, menus. The **Stratagem add code
data** workflow downloads it once (if it isn't there yet) and every corpus
build mixes it in. Each license was read from the repository's LICENSE file
when added, and is checked again at download time.

| Repository | License when added | Files used | What it teaches |
| --- | --- | --- | --- |
| PacktPublishing/Coding-Roblox-Games-Made-Easy | MIT | .lua, .luau, .md | a book's Roblox games, step by step (obby, battle royale and more) |
| Sleitnick/AeroGameFramework | MIT | .lua, .luau, .md | a Roblox game framework: services, controllers, modules |
| nidorx/ecs-lua | MIT | .lua, .luau, .md | entity component system for Lua and Roblox games |
| noooway/love2d_arkanoid_tutorial | MIT | .lua, .luau, .md | a breakout game built up in small steps, with the reasoning written down |
| whyboris/Gravity-Wars | MIT | .lua, .luau, .md | a small artillery game in LOVE |
| a327ex/SNKRX | MIT (code) | .lua, .luau, .md | a whole arcade game in LOVE: enemies, waves, shop, menus |

About 3 MB of code. LOVE games use a different engine from Guts & Bolts, but
the way a game is split up (states, update loops, collisions, scoring) is the
same. Left out on purpose: libraries whose licence is only in the README (not
found by GitHub's licence check), a newer edition of the Packt book (90 MB,
mostly pictures, the same code), new repositories that look machine-written,
and anything that cheats in other people's games.

Code, 3D and game files are a few percent of the corpus, so the corpus includes each
of them 4 times (`STRATAGEM_CODE_REPEAT`). Training picks random windows, so
this makes the model see them 4 times as often without downloading more.
