# Server stats: Stratagem watches the computer it runs on

Made for running Stratagem on a home server (a Dell PowerEdge R740), but it
works on any Windows or Linux computer. To run Stratagem's chat server on
the R740 itself, follow [R740_SETUP.md](R740_SETUP.md).

## What it reads

**Settings > Server** shows this computer's stats and looks again every 10
seconds while the page is open. Stratagem can read the same stats in the chat
with the `server_stats` tool (found with `find_tools`, like the calculator).

| Part | Linux | Windows |
| --- | --- | --- |
| CPU (busy %, load, threads, model) | `/proc/stat`, `/proc/loadavg`, `/proc/cpuinfo` | CIM `Win32_Processor` |
| Memory | `/proc/meminfo` | CIM `Win32_OperatingSystem` |
| Disks | `df -P -k -l` (real disks only) | CIM `Win32_LogicalDisk` |
| Software RAID | `/proc/mdstat` | - |
| Temperatures, fans | `/sys/class/hwmon` (CPU cores summed up per chip) | not shown to normal programs |
| Network (since start) | `/proc/net/dev` | `Get-NetAdapterStatistics` |
| Services (running, failed) | `systemctl list-units` | `Get-Service`, auto-start services that stopped with an error |
| Busiest programs (CPU %, memory) | `/proc/<pid>/stat`, sampled twice 0.5 s apart | CIM `Win32_PerfFormattedData_PerfProc_Process` |
| Uptime | `/proc/uptime` | last boot time |

`server_stats(part)` answers one part (`cpu`, `memory`, `disks`, `raid`,
`temps`, `fans`, `power`, `network`, `services`, `uptime`, `processes`,
`balancer`) or,
for anything else, a short summary that ends with what needs a look: a temp
of 80 C or more, a disk or memory 90% full, a failed service, a degraded
RAID set, or any part the hardware calls unhealthy.

CPU % for a program is like `top`: 100% is one whole core, so a busy program
on a 64-thread server can show several hundred percent.

## iDRAC (Dell PowerEdge hardware)

A PowerEdge's iDRAC knows what the operating system can't see well. Set it up
in **Settings > Server > iDRAC**: type its address, a user name and password,
press **Save**, then **Check certificate**, compare the fingerprint with the
one iDRAC's own web page shows (iDRAC Settings > Services > Web Server > SSL
certificate) and press **Trust this certificate**.

Then the stats also have, from iDRAC's Redfish API (HTTPS):

| Part | Redfish path |
| --- | --- |
| Model, power state, overall health | `/redfish/v1/Systems/System.Embedded.1` |
| Temperatures, fans | `/redfish/v1/Chassis/System.Embedded.1/Thermal` |
| Watts in use, power supplies | `/redfish/v1/Chassis/System.Embedded.1/Power` |
| PERC RAID controller and its drives | `/redfish/v1/Systems/System.Embedded.1/Storage` and each controller |

iDRAC's sensors replace the operating system's ones (they're more complete).
It works from any computer on the same network, so the app can stay on your
PC and still read the server's hardware.

How the login is kept safe:

- **Pinned certificate.** iDRAC uses its own self-signed certificate, so
  normal HTTPS checks fail. Instead of switching checks off, the app accepts
  only the certificate you trusted. Any other one is refused during the
  handshake, before the user name and password are sent. "Check
  certificate" sends nothing but the handshake.
- **Password kept apart.** Not in `settings.json`: on Windows it's encrypted
  for your Windows account (DPAPI, like the bridge token), on Linux it's in
  `idrac.secret`, which only your user can read. It's never written to the
  log, the chat or the repository. **Forget iDRAC** removes it.
- **Reading only.** An iDRAC user with only the Read-only role is enough.

## Safety

The stats only read. It runs without asking, changes nothing and sends nothing
anywhere. Turn it off with **Let Stratagem read these stats in the chat** on
the Server page (or in Settings > Model & chat).

## Server jobs (they always ask)

With **Let Stratagem ask to do server jobs** on (Settings > Server),
Stratagem can find and call `server_job(job, name)`:

| Job | How it's done |
| --- | --- |
| `restart_service`, `start_service`, `stop_service` (with `name`) | `systemctl <verb> <name>.service` on Linux, `Restart-Service` and friends on Windows |
| `reboot` | iDRAC's graceful restart when iDRAC is set up, otherwise `systemctl reboot` / `shutdown /r /t 60` |
| `shut_down` | iDRAC's graceful shutdown, otherwise `systemctl poweroff` / `shutdown /s /t 60` |
| `power_on` | iDRAC only (the server is off, so nothing on it can switch it on) |

Every job shows a card in the chat that says what will happen, with **Allow
once** and **Don't allow**. There is no "Always allow" for server jobs, and
no setting skips the card. Restarting or shutting down the whole server also
needs the tick "Yes, restart the whole server now" before **Allow once**
works. A service name may only hold letters, digits and `@ . _ -`, and
commands run directly, never through a shell, so a call can't sneak in
another command.

Restarting a service or the server needs admin rights on that computer. If
the app doesn't have them, the job fails and Stratagem says so. iDRAC power
jobs need an iDRAC user with the Operator or Administrator role.

Left out on purpose, because one wrong call could lose data or damage the
hardware: deleting files or disks, changing RAID, firmware updates, fan
speeds, killing programs and forced (not graceful) power-offs.

## Load balancer (off until you switch it on)

**Settings > Server > Load balancer** puts the programs that matter first
when the server is busy, like the Guts & Bolts game server. It's plain rules
in the app (`src/balancer.rs`), not the model, so it behaves the same
whatever Stratagem says. Stratagem reads what it did with
`server_stats(part="balancer")` and explains it.

Every 10 seconds while it's on, it looks at the CPU and the running programs:

- When the CPU has been at or above **Busy at** for two looks and a program
  from **Put first** is running, it lowers the priority of the programs in
  **May wait** (`renice -n 10` on Linux, Below normal on Windows).
- When the CPU has been at or below **Calm at** for three looks (or nothing
  from **Put first** runs), it puts them back to normal.
- If you name the game's **Game container**, it gives that Docker container
  more CPUs as games start (`docker update --cpus`): your minimum, plus one
  CPU per **games per CPU**, never above your maximum, at most once a
  minute.

Players: the Guts & Bolts game server runs each game as its own process
(`GutsAndBoltsGameServer --game <id>`) and doesn't publish how many players
are on, so the balancer counts running games. A real player count would need
the game server to share it (for example, by writing it to a file); that is
a change in the Guts & Bolts repository.

It never stops, starts, kills or restarts anything, and never touches a
program you didn't list. Every change (and every change that failed) goes in
`logs/balancer.log` in the app's data folder and on the Server page. Putting
a program back to normal priority needs admin rights on Linux; without them
it stays lower until it restarts, and the log says so.

## Keeping the app and the training data in step

The exact words `server_stats` answers with are pinned in
`model/tests/fixtures/server_stats_golden.json`. `cargo test` checks the app
against it. After changing the wording on purpose, regenerate it with
`STRATAGEM_WRITE_GOLDEN=1 cargo test golden`.

## Not tested on the real server yet

Everything is tested with sample files and on Linux and Windows CI machines,
not on the R740 itself. The iDRAC part is tested with sample Redfish answers
in iDRAC 9's shape, and the certificate pinning against a real TLS server
with a self-signed certificate (`real_tls_server_is_pinned`); it hasn't
talked to a real iDRAC yet. Sensor names may need small fixes once it does.
