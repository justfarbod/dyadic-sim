"""Same as `dyadic-sim compare-therapists`."""
import runpy

runpy.run_module("dyadic_sim.cli.compare_therapists", run_name="__main__", alter_sys=True)
