# D3DKMT call timing host test (BD-226)

Every entry of the WDDM2 dispatch table is a timed thunk on Windows. A call
that takes 10 ms or more writes one release-log line:

    amdgpu_wddm_radv wddm-call: qpc=<start> tid=<thread> class=<class> call=D3DKMT<name> ms=<ms> status=0x<ntstatus>[ suppressed=<n>]

At most 20 lines are written in one second. The next admitted line counts the
lines that were left out.

Run:

    python -I run_wddm_call_timing.py --compiler <clang.exe> --python-path <dir with mako> --out <dir>

The test checks the threshold, the line format and the limit. It also renders
the dispatch table generator, checks that every entry has a class and a thunk
that forwards all arguments, and compiles the generated C. No kernel call is
made.
