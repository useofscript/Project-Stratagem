# Server stats: Stratagem watches the computer it runs on

Made for running Stratagem on a home server (a Dell PowerEdge R740), but it
works on any Windows or Linux computer.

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
`temps`, `fans`, `power`, `network`, `services`, `uptime`, `processes`) or,
for anything else, a short summary that ends with what needs a look: a temp
of 80 C or more, a disk or memory 90% full, a failed service, a degraded
RAID set, or any part the hardware calls unhealthy.

CPU % for a program is like `top`: 100% is one whole core, so a busy program
on a 64-thread server can show several hundred percent.

## Safety

It only reads. It runs without asking, changes nothing and sends nothing
anywhere. Turn it off with **Let Stratagem read these stats in the chat** on
the Server page (or in Settings > Model & chat).

## Keeping the app and the training data in step

The exact words `server_stats` answers with are pinned in
`model/tests/fixtures/server_stats_golden.json`. `cargo test` checks the app
against it. After changing the wording on purpose, regenerate it with
`STRATAGEM_WRITE_GOLDEN=1 cargo test golden`.

## Not tested on the real server yet

Everything is tested with sample files and on Linux and Windows CI machines,
not on the R740 itself. Hardware sensors on a PowerEdge mostly come through
its iDRAC, which is the next step.
