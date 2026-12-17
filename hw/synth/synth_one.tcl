# vivado -mode batch -source synth_one.tcl -tclargs TOP PERIOD_NS "GENERICS" TAG
# Out-of-context synthesis + place + route on KU115, then utilisation and timing.
lassign $argv top period generics tag
set_param general.maxThreads 2
set part xcku115-flvb2104-2-e
read_verilog -sv [list rtl/lbmx_enc.sv rtl/lbmx_dec.sv rtl/fp16s_codec.sv rtl/mxc_codec.sv synth/wrappers.sv]
# clock constraint known from synthesis on
file mkdir out
set xdc out/${tag}_clk.xdc
set fx [open $xdc w]; puts $fx "create_clock -name clk -period $period \[get_ports clk\]"; close $fx
read_xdc -mode out_of_context $xdc
set gen {}
foreach kv $generics { lappend gen -generic $kv }
synth_design -include_dirs rtl -top $top -part $part -mode out_of_context -flatten_hierarchy rebuilt {*}$gen
opt_design
place_design
phys_opt_design
route_design
file mkdir out
report_utilization -file out/${tag}_util.rpt
report_timing_summary -file out/${tag}_timing.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set u [report_utilization -return_string]
proc grab {s pat} { if {[regexp "\\|\\s*$pat\\s*\\|\\s*(\\d+)" $s -> v]} { return $v } ; return 0 }
set lut [grab $u "CLB LUTs\\*?"]
set ff  [grab $u "CLB Registers"]
set dsp [grab $u "DSPs"]
set fmax [expr {1000.0 / ($period - $wns)}]
set fh [open out/summary.csv a]
puts $fh "$tag,$top,$generics,$period,$wns,[format %.1f $fmax],$lut,$ff,$dsp"
close $fh
