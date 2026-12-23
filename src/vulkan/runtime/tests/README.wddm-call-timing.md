<!-- Copyright (c) 2026 D-Ogi -->
<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# D3DKMT call timing host test (BD-226)

When the timing is on, every entry of the WDDM2 dispatch table is a timed
thunk on Windows. The switch is the environment variable
AMDGPU_WDDM_CALL_TIMING, read once when the table is built: "0" turns the
timing off, "1" turns it on; without it the lab flavour times and the release
flavour does not. When it is off, the table holds the kernel functions
themselves, so a call costs nothing extra. When it is on, the log gets one
line "wddm-call: timing on (<why>)", and a call that takes 10 ms or more
writes one log line:

    amdgpu_wddm_radv wddm-call: qpc=<start> tid=<thread> class=<class> call=D3DKMT<name> ms=<ms> status=0x<ntstatus>[ suppressed=<n>]

At most 20 lines are written in one second. The next admitted line counts the
lines that were left out.

Run:

    python -I run_wddm_call_timing.py --compiler <clang.exe> --python-path <dir with mako> --out <dir>

The test checks the threshold, the line format, the limit and the switch. It
also renders the dispatch table generator, checks that every entry has a class
and a thunk that forwards all arguments and that goes into the table only under
the switch, and compiles the generated C. No kernel call is
made.
