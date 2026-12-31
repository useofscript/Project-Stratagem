# Running Stratagem on the R740

This guide puts Stratagem's chat server on your Dell PowerEdge R740 so it
answers there, on the server's processors, while training keeps going on
your PC's RTX 5070 exactly as before. You do every step yourself; nothing
here changes your PC except the app's chat address in step 7.

What you end up with:

- A background service called `stratagem` on the server that starts by
  itself when the server boots and restarts itself if it crashes.
- It only listens on the server itself (`127.0.0.1`). Your PC reaches it
  through an SSH tunnel, which is encrypted and needs your server login.
  Nothing on your network, and nothing on the internet, can reach it
  otherwise.
- "Share with apps" (the OpenAI-style address for other programs) is off.
  Step 10 shows how to turn it on for your home network only, if you want.
- No telemetry, no cloud, no accounts. The installer downloads PyTorch once
  (the CPU version, about 200 MB) and nothing else.

Every command in a grey box is meant to be copied as it is. Replace
`you` with your user name on the server and `192.168.1.50` with the
server's address.

## 1. Linux on the server

Any Linux that uses systemd works: Ubuntu Server, Debian, Fedora, Rocky,
AlmaLinux, openSUSE or Arch. If you haven't picked one yet, **Ubuntu Server
24.04 LTS** is the easiest: it has the longest support and the most help
online. While installing it, tick **Install OpenSSH server**.

The R740 doesn't need a graphics card for this. Stratagem answers on the
Xeon processors.

Find the server's address. On the server, type:

```
ip -4 addr
```

Look for a line like `inet 192.168.1.50/24` under your network card (not
`127.0.0.1`). It's also in your router's list of devices. Tip: in your
router, give the server a fixed ("reserved") address so it doesn't change.

## 2. Connect to the server from your PC

Open PowerShell on your PC and type:

```powershell
ssh you@192.168.1.50
```

The first time it asks "Are you sure you want to continue connecting?":
type `yes`. Then type your server password (nothing shows while you type;
that's normal). You're now typing on the server. Steps 3, 4, 6, 8 and 9
are typed here.

## 3. Download Stratagem onto the server

Install git if it isn't there (one of these, for your Linux):

```
sudo apt install git          # Ubuntu, Debian
sudo dnf install git          # Fedora, Rocky, AlmaLinux
```

Then download Stratagem and go into its folder:

```
git clone https://github.com/useofscript/Project-Stratagem.git
cd Project-Stratagem
```

## 4. Install the service

```
sudo deploy/linux/install.sh
```

It checks for Python 3.10 or newer (and tells you the command to install it
if it's missing), makes a user called `stratagem` that the service runs as,
sets up its own copy of Python with PyTorch in `/opt/stratagem`, and
installs the service. It doesn't switch it on yet, because the model isn't
there.

## 5. Copy the model from your PC

The model is a folder with three files: `model.pt`, `config.json` and
`tokenizer.json`. In the Stratagem app on your PC, **Settings > Model & chat >
Trained checkpoint directory** shows which folder the app uses; usually it's
`StratagemTraining\checkpoints\stratagem-chat`.

Open a **second** PowerShell window on your PC (not the SSH one) and type:

```powershell
$model = "$env:USERPROFILE\StratagemTraining\checkpoints\stratagem-chat"
ssh you@192.168.1.50 "mkdir -p ~/stratagem-model"
scp "$model\model.pt" "$model\config.json" "$model\tokenizer.json" you@192.168.1.50:~/stratagem-model/
```

If the app showed another folder, put that folder in the first line
instead. Copy between training sessions if you can: a session saves the
model when it ends, and a copy made at that moment can come out broken
(just copy again if the server says it can't load it).

Back in the SSH window, move it to where the service reads it:

```
sudo install -d -o stratagem -g stratagem -m 0750 /var/lib/stratagem/checkpoints/stratagem-chat
sudo install -o stratagem -g stratagem -m 0640 ~/stratagem-model/* /var/lib/stratagem/checkpoints/stratagem-chat/
rm -r ~/stratagem-model
```

## 6. Switch it on

```
sudo systemctl enable --now stratagem
journalctl -u stratagem -f
```

The second command shows its messages as they come. Wait for
`Stratagem native inference ready at http://127.0.0.1:11436`, then press
**Ctrl+C** (that only stops watching; the service keeps running). The first
start takes a little longer because it times a few thread counts (see
step 8).

Check it answers:

```
curl http://127.0.0.1:11436/health
```

You should see `"status": "ok"`.

From now on it starts by itself every time the server boots.

## 7. Use it from your PC

In a PowerShell window on your PC, open the tunnel and **leave this window
open** while you chat:

```powershell
ssh -N -L 11446:127.0.0.1:11436 you@192.168.1.50
```

After your password it shows nothing; that means it's working. It makes
`127.0.0.1:11446` on your PC lead to Stratagem on the server.

Then in the Stratagem app: **Settings > Model & chat > Chat server
address**, type `http://127.0.0.1:11446` and save. New answers now come from
the server. Other apps on your PC (like SillyTavern) can use the same
address, with `/v1` on the end.

To go back to the model on your PC, empty that box and save.

Tip: you can untick **Start the model when the app opens** (Settings >
Model & chat) so the PC doesn't load a second copy you aren't using.

## 8. How fast it answers

Each time it starts, the service tries a few thread counts (1, 2, 4, 8, 16
and up to 32) and keeps the fastest. Big servers often answer *faster* with
fewer threads than they have, because each word is a few small sums and
dozens of threads mostly wait for each other. It also checks whether the
8-bit copy of the model is accurate enough and quicker, and uses it if so.

See what it picked:

```
journalctl -u stratagem | grep -E "Threads|8-bit"
```

For the full table (words per second for each thread count, normal and
8-bit copies):

```
cd /tmp && sudo -u stratagem /opt/stratagem/venv/bin/python -m stratagem_model.cpu_threads --checkpoint /var/lib/stratagem/checkpoints/stratagem-chat
```

It takes a minute or two. These are the first real R740 numbers, so they're
worth sharing. The numbers in GitHub's checks come from GitHub's small cloud
machines, not from your server.

To set the threads by hand, change `STRATAGEM_THREADS=auto` to a number in
the settings file (step 9).

**Two processors?** Run `lscpu | grep NUMA`. If it says `NUMA node(s): 2`,
your R740 has two processors, each with its own memory. Answers can be a bit
quicker if Stratagem stays on one of them. Copy the list after `NUMA node0
CPU(s):` (for example `0-19,40-59`), then:

```
sudo systemctl edit stratagem
```

and type these two lines in the space it shows, with your list:

```
[Service]
CPUAffinity=0-19,40-59
```

Save, close, and run `sudo systemctl restart stratagem`. To undo it, run
`sudo systemctl revert stratagem` and restart. This is optional; only keep
it if the table in this step shows it helps.

## 9. Change settings, update, swap the model

Settings live in one file:

```
sudo nano /etc/stratagem/stratagem.env
```

Save with **Ctrl+O**, Enter, and close with **Ctrl+X**. Then:

```
sudo systemctl restart stratagem
```

**Update Stratagem** (new code from GitHub):

```
cd ~/Project-Stratagem
git pull
sudo deploy/linux/install.sh
```

It keeps your settings and restarts the service if it's running.

**Newer model from the PC:** do step 5 again, then
`sudo systemctl restart stratagem`.

## 10. Share with apps on your home network (optional)

Only do this if a program on *another* device at home (a laptop, a phone)
needs to use Stratagem directly. Your PC doesn't need it: the tunnel in
step 7 is safer.

1. Make a key: `openssl rand -hex 24` and copy what it prints.
2. Open the settings file (step 9) and change:
   - `STRATAGEM_SHARE_PORT=0` to `STRATAGEM_SHARE_PORT=11437`
   - `STRATAGEM_SHARE_KEY=` to `STRATAGEM_SHARE_KEY=` followed by your key
3. Leave `STRATAGEM_SHARE_LAN_ONLY=1`: Stratagem then refuses anything that
   isn't a home-network address (`192.168.x.x`, `10.x.x.x`,
   `172.16-31.x.x`), even if it somehow got through.
4. `sudo systemctl restart stratagem`.
5. If the server has a firewall switched on, let home devices in:
   - Ubuntu (ufw): `sudo ufw allow from 192.168.0.0/16 to any port 11437 proto tcp`
   - Fedora, Rocky, AlmaLinux (firewalld):
     `sudo firewall-cmd --permanent --add-rich-rule='rule family=ipv4 source address=192.168.0.0/16 port port=11437 protocol=tcp accept'`
     then `sudo firewall-cmd --reload`

In the other program use `http://192.168.1.50:11437/v1` and the key, as in
[SHARING.md](SHARING.md). **Never** forward port 11437 (or 11436) in your
router: anyone with the address and key could use your server.

To turn it off again, set `STRATAGEM_SHARE_PORT=0` and restart.

## 11. Server stats and iDRAC

The app's **Settings > Server > iDRAC** already works from your PC: type the
R740's iDRAC address there (see [SERVER.md](SERVER.md)) to see its
temperatures, fans, power and disks. The rest of the Server page (CPU,
memory, services) shows the computer the app runs on, which is your PC, not
the R740, for now.

## 12. Undo it

Pick how far to go (all typed on the server, in the `Project-Stratagem`
folder):

- **Just switch it off:** `sudo systemctl disable --now stratagem`.
  Switch it back on with `sudo systemctl enable --now stratagem`.
- **Remove the program and service, keep the model copy and settings:**
  `sudo deploy/linux/uninstall.sh`
- **Remove everything the installer made** (program, service, model copy,
  settings, the `stratagem` user): `sudo deploy/linux/uninstall.sh --remove-data`

None of these touch your PC or its model. On the PC, empty the app's **Chat
server address** box, close the tunnel window, and re-tick **Start the model
when the app opens** if you unticked it. If you followed step 10's firewall
part, remove that rule too (`sudo ufw delete allow from 192.168.0.0/16 to
any port 11437 proto tcp`, or the same `firewall-cmd` line with
`--remove-rich-rule`). The downloaded `Project-Stratagem` folder can go with
`rm -rf ~/Project-Stratagem`.

## When something goes wrong

| What you see | What to do |
| --- | --- |
| `journalctl -u stratagem` says it can't find `model.pt` | Step 5 again; check the folder in `STRATAGEM_CHECKPOINT` in the settings file. |
| It says the model can't be loaded or the file is cut short | The copy was made while training was saving; copy again (step 5). |
| The tunnel says `bind: Address already in use` | Another tunnel is still open. Close it, or use another number than `11446` (in both the tunnel and the app). |
| The app says it can't reach the chat server | Is the tunnel window still open? Is the service on (`systemctl status stratagem`)? |
| Answers are slow | Step 8: check the threads it picked and share the table. |
| `install.sh` stops and names a missing package | Install what it names, then run it again. It's safe to run as often as you like. |

## What's been tested

GitHub's checks run `install.sh` for real on an Ubuntu cloud machine (which
uses systemd like your server): install, start with a tiny practice model,
ask it something, check it listens only on `127.0.0.1`, try "Share with
apps" in home-network mode, run the installer again, then both kinds of
uninstall. It hasn't run on the R740 itself yet, and its speed numbers come
from GitHub's machines, not yours.
