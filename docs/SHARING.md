# Letting other apps use Stratagem

Roleplay front ends (like SillyTavern) and sites that ask for a custom
OpenAI-compatible URL or a "proxy" can use Stratagem as their model. They talk
to the same model as the chat window, on your own PC.

## Turn it on

1. Open **Settings > Share with apps** in the Stratagem app.
2. Tick **Let other apps use Stratagem**. A key is made for you.
3. Press **Save and restart the model**.
4. The top of the page turns green: **Other apps can use Stratagem now**.

It is off until you turn it on. It only listens on this PC (`127.0.0.1`)
unless you also tick **Also allow other devices on my home network**. Every
request needs the key, and there is no way to turn the key off.

## What to type into the other app

| The app asks for | Type |
| --- | --- |
| API type / source | OpenAI-compatible, "Custom (OpenAI-compatible)", or "Reverse proxy" |
| API address, base URL or proxy URL | `http://127.0.0.1:11437/v1` |
| Full chat address (only if it asks for one) | `http://127.0.0.1:11437/v1/chat/completions` |
| API key / proxy password | The key from Settings > Share with apps |
| Model | `stratagem-native` (any name works) |

The Settings page has **Copy** buttons for each of these. If you changed the
port, use your port in place of `11437`.

### Settings the other app can send

Temperature, `top_p`, `top_k`, repetition penalty (`repetition_penalty`,
`rep_pen` or `repeat_penalty`), frequency and presence penalties, max tokens
(up to 2048) and stop words are all used. Streaming works. Character cards and
system prompts arrive as system messages; a speaker's `name` is put in front of
their line (for example `Sam: Where are we?`), and empty messages are skipped.
See `model/NATIVE_INFERENCE.md` for the ranges.

### SillyTavern

1. **API Connections** (the plug icon) > **API**: *Chat Completion*.
2. **Chat Completion Source**: *Custom (OpenAI-compatible)*.
3. **Custom Endpoint (Base URL)**: `http://127.0.0.1:11437/v1`.
4. **Custom API Key**: the key. **Model**: `stratagem-native`.
5. Press **Connect**.

### Sites in your browser

Some sites send requests from your own browser. Those can reach
`127.0.0.1` on your PC: Stratagem answers the browser's permission checks
(CORS, and Chrome's check for addresses on your own PC). By default any site
that has the key may connect. To allow only certain sites, list them in
**Browser sites allowed to connect**, for example
`https://site-one.com, https://site-two.com`.

Other sites send requests from their own servers. Those can't reach
`127.0.0.1`, which only means "this PC". For those, see the next part.

## Reaching it from the internet (your choice)

The app never does this for you. If you want a site's servers, or your phone
away from home, to reach Stratagem, you need a public address that leads to
your PC. Think about it first:

- Anyone with the address and the key can use your PC's graphics card.
- The site you paste the key into can see it. Use **Make a new key** if you
  stop using a site, so its copy stops working.
- Your chats with the site go through your PC; the site still sees what you
  send it.

Two common ways, from easiest:

1. **A Cloudflare quick tunnel** (no account needed). With `cloudflared`
   installed, run this in PowerShell while Stratagem is sharing:

   ```powershell
   cloudflared tunnel --url http://127.0.0.1:11437
   ```

   It prints an address like `https://something-random.trycloudflare.com`.
   Give the site that address plus `/v1`, and the key. The address changes
   every time you run the command, and stops working when you close the
   window.
2. **Port forwarding on your router.** Tick *Also allow other devices on my
   home network*, then forward a port on your router to your PC's port 11437.
   This exposes your PC directly, without HTTPS, so the tunnel is the safer
   choice.

To stop sharing, untick **Let other apps use Stratagem** and press **Save and
restart the model**, and close any tunnel window.

## For scripts

Start the server by hand with sharing on:

```powershell
$env:STRATAGEM_SHARE_KEY = "a-long-random-key-of-16-or-more-characters"
python -m stratagem_model.serve --checkpoint <folder> --share-port 11437
```

`--share-host` (default `127.0.0.1`) and `--cors-origins` (default `*`) can be
set too, or `STRATAGEM_SHARE_HOST` / `STRATAGEM_CORS_ORIGINS`. The app's own
address (port 11436) is unchanged and stays on this PC.
